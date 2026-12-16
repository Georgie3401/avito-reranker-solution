"""Assess two-seed trees as standalone models and additions to the fixed listnet blend."""
import argparse

import numpy as np
import pandas as pd

from src.checkpoint import WORK
from src.features import CACHE
from src.evaluate import bootstrap
from src.finalist import validation_blend
from src.metrics import SearchMetric
from src.models import standardize
from src.neural_blend import combine
from src.rerank import reference


def history_ablation(folds):
    history = pd.read_parquet(CACHE/"train.parquet", columns=["search_id", "user_history_present"])
    flag = history.groupby("search_id", sort=False).user_history_present.max().eq(1)
    stats = []
    for day in folds:
        frame = reference(day)
        m = SearchMetric(frame)
        full = scores("lexical_market_qwen_bge", "gpu", day, frame)
        reduced = scores("lexical_market_qwen_bge_nohistory", "gpu", day, frame)
        net = pd.read_parquet(WORK/"listnet"/f"{day}.parquet")
        drop = pd.read_parquet(WORK/"nohistory"/f"{day}.parquet")
        table = pd.DataFrame({
            "history": frame.search_id.iloc[m.starts].map(flag).to_numpy(),
            "trees": m.per_search(full), "reduced_trees": m.per_search(reduced),
            "all": m.per_search(combine(frame, full, net)),
            "neural_only_history": m.per_search(combine(frame, reduced, net)),
            "trees_only_history": m.per_search(combine(frame, full, drop)),
            "neither": m.per_search(combine(frame, reduced, drop)),
        })
        print(day, table.mean().round(7).to_dict())
        if day != "gap":
            stats.append(table)
    if stats:
        pooled = pd.concat(stats, ignore_index=True)
        for key, group in [("all", pooled), *pooled.groupby("history")]:
            delta = group["all"]-group.neither
            print(key, len(group), group.mean().round(7).to_dict(), delta.mean(), bootstrap(delta))


def scores(tag, objective, day, frame):
    members = [f"{tag}-{objective}-{seed}" for seed in [42, 123]]
    return validation_blend(members, day, frame)


def evaluate(tag, objectives, folds):
    previous = (WORK/"qwen_bge_blend"/"members.txt").read_text().splitlines()
    results = []
    for day in folds:
        frame = reference(day)
        metric = SearchMetric(frame)
        orig = validation_blend(previous, day, frame)
        net = pd.read_parquet(WORK/"listnet"/f"{day}.parquet")
        base = combine(frame, orig, net)
        report = {"base": metric.per_search(base)}
        for objective in objectives:
            tree = scores(tag, objective, day, frame)
            if tag != "lexical_market_qwen_bge" and objective == "gpu":
                control = scores("lexical_market_qwen_bge", objective, day, frame)
                report["gpu_control"] = metric.per_search(control)
            report[objective] = metric.per_search(tree)
            added = .75*base+.25*standardize(frame, tree)
            report[objective+"_add"] = metric.per_search(added)
            report[objective+"_replace"] = metric.per_search(combine(frame, tree, net))
        stats = pd.DataFrame(report)
        print(day, stats.mean().round(7).to_dict())
        if day != "gap":
            results.append(stats)
    if results:
        pooled = pd.concat(results, ignore_index=True)
        if "gpu_control" in pooled:
            change = pooled.gpu-pooled.gpu_control
            print("Matched GPU trees", f"{change.mean():+.7f}", bootstrap(change))
        for key in pooled.columns[1:]:
            delta = pooled[key]-pooled.base
            print(key, f"{pooled[key].mean():.7f}", f"{delta.mean():+.7f}", bootstrap(delta))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("objectives", nargs="+")
    p.add_argument("--tag", default="lexical_market_qwen_bge")
    p.add_argument("--folds", nargs="+", choices=["2", "3", "4", "gap"], default=["2", "3"])
    args = p.parse_args()
    if len(set(args.folds)) != len(args.folds):
        p.error("Duplicate validation fold")
    evaluate(args.tag, args.objectives, args.folds)
