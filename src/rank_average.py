"""Average ranks on a fixed top 20 and compare true contact-only NDCG."""
import argparse

import numpy as np
import pandas as pd

from src.agreement import correct, inputs
from src.checkpoint import WORK
from src.evaluate import bootstrap
from src.features import KEYS
from src.finalist import validation_blend
from src.metrics import SearchMetric
from src.neural_blend import load_neural
from src.scale import cached
from src.shortlist import rerank, selection, validation_frame


def average(frame, base, mask, second):
    if not np.isfinite(second).all():
        raise ValueError("Incomplete ranker")
    ids = frame.search_id
    ranks = pd.Series(np.asarray(base), index=ids.index).groupby(ids, sort=False).rank(
        method="first", ascending=False)
    sub = ids[mask]
    other = pd.Series(np.asarray(second), index=sub.index)
    other_rank = other.groupby(sub, sort=False).rank(ascending=False, method="average")
    # Both component ranks are within [1,K], so no outside item can move up.
    ranks.loc[mask] = (ranks.loc[mask]+other_rank)/2
    return -ranks


def contact_metric(frame):
    return SearchMetric(frame.assign(target=frame.target.eq(3).astype(int)))


def evaluate(days, baseline):
    parts = {"official": [], "contacts": []}
    models = {n: cached(n) for n in ("qwen4", "qwen8")} if baseline == "blend" else {}
    for day in days:
        frame = validation_frame(day, 0)
        if baseline == "tree":
            frame["base"] = validation_blend(["lexical_market-raw-42", "lexical_market-raw-123"], day, frame)
        if baseline == "hybrid":
            members = (WORK/"qwen_bge_blend"/"members.txt").read_text().splitlines()
            frame["base"] = validation_blend(members, day, frame)
        mask = selection(frame, frame.base)
        selected = inputs(frame, mask, "train")
        scores = {"base": frame.base}
        extra = {"qwen": selected.qwen, "bge": selected.bge}
        if baseline == "blend":
            mapping = pd.read_parquet(WORK/"train_map.parquet")
            matched = selected.merge(mapping, on=KEYS, sort=False, validate="1:1")
            if not selected[KEYS].equals(matched[KEYS]):
                raise ValueError("Unaligned model scores")
            for name, logits in models.items():
                extra[name] = matched.pair.map(logits)
                scores[name+"_direct"] = rerank(frame, frame.base, mask, extra[name], .1)
            combined = validation_frame(day, 0, "pairnet")
            if not combined[KEYS].equals(frame[KEYS]):
                raise ValueError("Mismatched ensemble")
            keep = selection(combined, combined.base)
            scores["pairnet"] = correct(combined, keep, inputs(combined, keep, "train"), "confident")
        else:
            net = load_neural("listnet", day)
            if not net[KEYS].equals(frame[KEYS]):
                raise ValueError("Unaligned network")
            extra["listnet"] = net.loc[mask, "score"]
        for name, signal in extra.items():
            scores[name+"_rank"] = average(frame, frame.base, mask, signal)
        for label, metric in [("official", SearchMetric(frame)), ("contacts", contact_metric(frame))]:
            stats = pd.DataFrame({name:metric.per_search(value) for name, value in scores.items()})
            print(day, label, len(stats), stats.mean().round(7).to_dict())
            if day != "gap":
                parts[label].append(stats)
    for label, blocks in parts.items():
        if not blocks:
            continue
        data = pd.concat(blocks, ignore_index=True)
        for name in data.columns[1:]:
            delta = data[name]-data.base
            print(baseline, label, name, len(data), f"base={data.base.mean():.7f}",
                  f"{data[name].mean():.7f}", f"{delta.mean():+.7f}", bootstrap(delta))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("baseline", choices=["tree", "hybrid", "blend"])
    p.add_argument("days", nargs="+", choices=["2", "3", "4", "gap"])
    args = p.parse_args()
    if len(set(args.days)) != len(args.days):
        p.error("Duplicate validation fold")
    evaluate(args.days, args.baseline)
