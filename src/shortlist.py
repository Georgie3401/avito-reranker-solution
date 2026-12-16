"""Reorder only the locked blend's first 20 candidates, preserving full-search IDCG."""
import argparse
import time

import numpy as np
import pandas as pd

from src.checkpoint import WORK, check_space, save_frame
from src.evaluate import bootstrap
from src.features import KEYS
from src.finalist import validation_blend
from src.metrics import SearchMetric
from src.models import standardize
from src.neural_blend import combine, load_neural
from src.rerank import reference


def selection(frame, baseline, k=20):
    ranks = pd.Series(np.asarray(baseline), index=frame.index).groupby(
        frame.search_id, sort=False).rank(method="first", ascending=False)
    return ranks <= k


def rerank(frame, baseline, mask, signal, weight, protect_first=False):
    # Reassign only the first K positions within each search.
    # Convert ranks to scores after mixing so no new ties arise from rounding.
    selected = frame.loc[mask]
    old = pd.Series(np.asarray(baseline), index=frame.index)
    extra = pd.Series(np.asarray(signal), index=selected.index)
    if not np.isfinite(extra).all():
        raise ValueError("Missing signal for selected candidates")
    mix = standardize(selected, old.loc[mask])+weight*standardize(selected, extra)
    ranks = old.groupby(frame.search_id, sort=False).rank(method="first", ascending=False)
    if protect_first:
        mix = mix.mask(ranks.loc[mask].eq(1), np.inf)
    ranks.loc[mask] = mix.groupby(selected.search_id, sort=False).rank(method="first", ascending=False)
    return -ranks


def validation_frame(fold, limit, variant="listnet", root=WORK):
    frame = reference(fold)
    members = (WORK/"qwen_bge_blend"/"members.txt").read_text().splitlines()
    base = validation_blend(members, fold, frame)
    net = load_neural(variant, fold, root)
    frame["base"] = combine(frame, base, net)
    if variant != "listnet":
        frame["control"] = combine(frame, base, load_neural("listnet", fold, root))
    else:
        frame["control"] = frame.base
    if limit:
        ids = frame.search_id.drop_duplicates().sample(n=limit, random_state=42)
        frame = frame[frame.search_id.isin(ids)].reset_index(drop=True)
    return frame


def validation(fold, limit):
    frame = validation_frame(fold, limit)
    mask = selection(frame, frame.base)
    mapping = pd.read_parquet(WORK/"train_map.parquet")
    small = pd.read_parquet(WORK/"train_qwen.parquet", columns=KEYS+["qwen"])
    if not mapping[KEYS].equals(small[KEYS]):
        raise ValueError("Frozen score order mismatch")
    selected = frame.loc[mask, KEYS].merge(mapping.assign(qwen=small.qwen), on=KEYS, validate="1:1")
    if not selected[KEYS].equals(frame.loc[mask, KEYS].reset_index(drop=True)):
        raise ValueError("Incomplete shortlist")
    return frame, mask, selected


def score(name, ids, batch):
    texts = pd.read_parquet(WORK/"pairs.parquet").set_index("pair")
    folder = WORK/"shortlist"/(name+"_nf4")
    # Cache by pair ID so that pilot outputs are reusable across full folds.
    check_space()
    folder.mkdir(parents=True, exist_ok=True)
    files = sorted(folder.glob("*.parquet"))
    parts = [pd.read_parquet(p) for p in files]
    done = pd.concat(parts).pair if parts else []
    remaining = ids[~np.isin(ids, done)]
    print(name, "requested", len(ids), "remaining", len(remaining))
    if len(remaining):
        import torch
        from src.gpu import check_gpu
        from src.neural import Qwen

        check_gpu()
        model = Qwen(name, quantized=True)
        if name == "qwen8":
            probes = model.encode([("детский велосипед", "Детский велосипед 16 дюймов"),
                                   ("детский велосипед", "Телевизор 50 дюймов")])
            cached = model.forward(probes)
            direct = model.forward(probes, cached=False)
            print("8B cached/direct logits", cached, direct)
            if not (cached[0] > cached[1] and direct[0] > direct[1]):
                raise ValueError("8B relevance sanity check failed")
        started = time.monotonic()
        block = 1000 if name == "qwen8" else 5000
        for start in range(0, len(remaining), block):
            check_space()
            part = texts.loc[remaining[start:start+block]]
            values = model.score(zip(part["query"], part.title), batch)
            out = pd.DataFrame({"pair": part.index, "value": values})
            path = folder/f"{len(parts):06}.parquet"
            if path.exists():
                raise FileExistsError(path)
            save_frame(out, path)
            parts.append(out)
            elapsed = time.monotonic()-started
            print(start+len(part), "pairs", round((start+len(part))/elapsed, 1),
                  "pairs/s", round(torch.cuda.max_memory_allocated()/2**30, 2), "GiB")
    result = pd.concat(parts).set_index("pair").value
    if not result.index.is_unique:
        raise ValueError("Overlapping shortlist checkpoints")
    return result


def run(name, folds, limit, batch):
    if len(set(folds)) != len(folds):
        raise ValueError("Duplicate fold")
    data = [validation(fold, limit) for fold in folds]
    ids = pd.concat([sel.pair for _, _, sel in data], ignore_index=True).unique()
    scored = score(name, ids, batch)
    results = []
    for fold, (frame, mask, selected) in zip(folds, data):
        values = selected.pair.map(scored)
        print("correlation with 0.6B", selected.qwen.corr(values),
              "mean abs difference", (selected.qwen-values).abs().mean())
        metric = SearchMetric(frame)
        stats = {"base": metric.per_search(frame.base)}
        for label, signal in [("small", selected.qwen), (name+"_nf4", values)]:
            for weight in (.1, .25):
                scores = rerank(frame, frame.base, mask, signal, weight)
                stats[f"{label}_{weight}"] = metric.per_search(scores)
        stats = pd.DataFrame(stats)
        print(fold, stats.mean().round(7).to_dict())
        results.append(stats)
    all_stats = pd.concat(results, ignore_index=True)
    for col in all_stats.columns[1:]:
        delta = all_stats[col]-all_stats.base
        print(col, delta.mean(), bootstrap(delta))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("name", choices=["qwen", "qwen4", "qwen8"])
    p.add_argument("folds", nargs="+", choices=["2", "3", "4"])
    p.add_argument("--limit", type=int, default=0, help="sample complete searches per fold")
    p.add_argument("--batch", type=int)
    args = p.parse_args()
    run(args.name, args.folds, args.limit, args.batch or {"qwen":96,"qwen4":48,"qwen8":16}[args.name])
