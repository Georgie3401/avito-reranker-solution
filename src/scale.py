"""Paired size comparison on the exact same top-20 lists, using only cached scores."""
import argparse

import numpy as np
import pandas as pd

from src.checkpoint import WORK
from src.agreement import agreement
from src.evaluate import bootstrap
from src.metrics import SearchMetric
from src.models import standardize
from src.neural_blend import cluster_interval
from src.features import KEYS
from src.shortlist import rerank, selection, validation, validation_frame


def cached(name):
    paths = sorted((WORK/"shortlist"/f"{name}_nf4").glob("*.parquet"))
    if not paths:
        raise ValueError(f"No {name} shortlist scores")
    values = pd.concat([pd.read_parquet(p) for p in paths]).set_index("pair").value
    if not values.index.is_unique:
        raise ValueError("Duplicate pair in cache")
    return values


def disagreement(sel):
    bge = pd.read_parquet(WORK/"train_bge.parquet", columns=KEYS+["bge"])
    aligned = sel.merge(bge, on=KEYS, sort=False, validate="1:1")
    if not aligned[KEYS].equals(sel[KEYS]):
        raise ValueError("Missing or reordered BGE predictions")
    return agreement(aligned).groupby(sel.search_id, sort=False).first().gt(.2)


def top_gains(metric, scores):
    """Split per-search NDCG into first place, places 2–10, and top-ten hit rate."""
    order = np.lexsort((-np.asarray(scores), metric.group))
    ranked = metric.y[order]
    first = ranked[metric.starts]/metric.ideal
    hit = np.maximum.reduceat(ranked*(metric.positions < 10), metric.starts) > 0
    return first, hit.astype(float)


def pure_order(frame, mask, signal):
    """Rank the selected set entirely by text, breaking ties by item ID."""
    order = -frame.base.groupby(frame.search_id, sort=False).rank(method="first", ascending=False)
    selected = frame.loc[mask]
    signal = pd.Series(np.asarray(signal), index=selected.index)
    if not np.isfinite(signal).all():
        raise ValueError("Nonfinite shortlist logit")
    order.loc[mask] = -signal.groupby(selected.search_id, sort=False).rank(method="first", ascending=False)
    return order


def compare(models, limit, exclude=0):
    if exclude and limit and exclude >= limit:
        raise ValueError("No searches left after exclusion")
    lookups = {name: cached(name) for name in models}
    rows = []
    gates = []
    queries = pd.read_parquet(WORK/"pairs.parquet", columns=["query", "pair"]).set_index("pair")["query"]
    details = []
    pure = []
    for day in ("2", "3"):
        frame, mask, sel = validation(day, limit)
        if exclude:
            original = validation_frame(day, exclude)
            ids = original.search_id.unique()
            if not np.isin(ids, frame.search_id.unique()).all():
                raise ValueError("Original sample is not nested in expanded sample")
            frame = frame[~frame.search_id.isin(ids)].reset_index(drop=True)
            sel = sel[~sel.search_id.isin(ids)].reset_index(drop=True)
            mask = selection(frame, frame.base)
            if not frame.loc[mask, KEYS].reset_index(drop=True).equals(sel[KEYS]):
                raise ValueError("Misaligned shortlist")
        m = SearchMetric(frame)
        gate = disagreement(sel)
        if not np.array_equal(gate.index, frame.search_id.iloc[m.starts[m.active]]):
            raise ValueError("Mismatched search IDs")
        gates.extend(gate)
        stats = {"base": m.per_search(frame.base)}
        text_only = {"bf16": m.per_search(pure_order(frame, mask, sel.qwen))}
        first, hit = top_gains(m, frame.base)
        layer = {"query": sel.drop_duplicates("search_id").pair.map(queries).to_numpy()}
        for name, lookup in lookups.items():
            raw = sel.pair.map(lookup)
            if not np.isfinite(raw).all():
                raise ValueError(f"Missing {raw.isna().sum()} {name} scores")
            text_only[name] = m.per_search(pure_order(frame, mask, raw))
            # Match the original direct-weight pilot.
            stats[name] = m.per_search(rerank(frame, frame.base, mask, raw, .1))
            stats[name+"_quarter"] = m.per_search(rerank(frame, frame.base, mask, raw, .25))
            # The base already contains Qwen 0.6B BF16. Isolate a change of opinion.
            change = standardize(sel, raw) - standardize(sel, sel.qwen)
            corrected = rerank(frame, frame.base, mask, change, .1)
            stats[name+"_change"] = m.per_search(corrected)
            stats[name+"_agree"] = np.where(gate, stats["base"], stats[name+"_change"])
            protected = rerank(frame, frame.base, mask, change, .1, protect_first=True)
            stats[name+"_protected"] = m.per_search(protected)
            corrected_first, corrected_hit = top_gains(m, corrected)
            layer[name+"_first"] = corrected_first-first
            layer[name+"_hit"] = corrected_hit-hit
        details.append(pd.DataFrame(layer))
        pure.append(pd.DataFrame(text_only))
        report = pd.DataFrame(stats)
        print(day, report.mean().round(7).to_dict())
        rows.append(report)
    pooled = pd.concat(rows, ignore_index=True)
    only = pd.concat(pure, ignore_index=True)
    print("Text-only order in top 20", only.mean().round(7).to_dict())
    for lo, hi in zip(models, models[1:]):
        print("Text-only", hi, "vs", lo, bootstrap(only[hi]-only[lo]))
    diag = pd.concat(details, ignore_index=True)
    diag["query"] = diag["query"].str.lower().str.replace("ё", "е")
    for name in pooled.columns[1:]:
        delta = pooled[name]-pooled.base
        print(name, f"{pooled[name].mean():.7f}", f"{delta.mean():+.7f}",
              bootstrap(delta), "wins/losses", (delta>0).sum(), (delta<0).sum())
    for model in models:
        first = diag[model+"_first"].mean()
        delta = pooled[model+"_change"]-pooled.base
        print(model, "change by rank", round(first, 7), round(delta.mean()-first, 7),
              "net hits", int(diag[model+"_hit"].sum()), "query-clustered CI",
              cluster_interval(diag.assign(delta=delta)))
    for lo, hi in zip(models, models[1:]):
        delta = pooled[hi]-pooled[lo]
        print(hi, "vs", lo, f"{delta.mean():+.7f}", bootstrap(delta))
        change = pooled[hi+"_change"]-pooled[lo+"_change"]
        print(hi, "vs", lo, "change", f"{change.mean():+.7f}", bootstrap(change))
    for different, group in pooled.groupby(np.asarray(gates)):
        for name in models:
            delta = group[name+"_change"]-group.base
            print("disagreement", different, len(group), name, f"{delta.mean():+.7f}", bootstrap(delta))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("models", nargs="+", choices=["qwen", "qwen4", "qwen8"])
    p.add_argument("--limit", type=int, default=320)
    p.add_argument("--exclude", type=int, default=0)
    args = p.parse_args()
    compare(args.models, args.limit, args.exclude)
