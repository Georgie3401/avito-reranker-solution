"""Confirm and export the fixed 75% CatBoost / 25% neural blend."""
import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

from src.checkpoint import WORK, check_space
from src.evaluate import bootstrap
from src.features import KEYS
from src.finalist import validation_blend
from src.metrics import SearchMetric
from src.models import standardize
from src.rerank import reference
from src.submission import export
from src.verify import verify


def combine(frame, base, neural):
    if not frame[KEYS].equals(neural[KEYS]):
        raise ValueError("Mismatched neural candidate order")
    return .75*standardize(frame, base)+.25*standardize(frame, neural.score)


def load_neural(variant, fold, root=WORK):
    if variant != "pairnet":
        if isinstance(root, tuple):
            nets = [load_neural(variant, fold, path) for path in root]
            if not all(net[KEYS].equals(nets[0][KEYS]) for net in nets[1:]):
                raise ValueError("Mismatched neural seed groups")
            return nets[0][KEYS].assign(score=np.mean([net.score for net in nets], axis=0))
        return pd.read_parquet(root/variant/f"{fold}.parquet")
    onehot = load_neural("onehot", fold, root)
    piecewise = load_neural("piecewise", fold, root)
    if not onehot[KEYS].equals(piecewise[KEYS]):
        raise ValueError("Mismatched neural ensemble candidates")
    avg = .5*(standardize(onehot, onehot.score)+standardize(piecewise, piecewise.score))
    return onehot[KEYS].assign(score=avg)


def cluster_interval(stats):
    # Resample whole normalized queries, retaining the original per-search weighting.
    groups = stats.groupby("query", sort=False).delta.agg(["sum", "size"])
    sums = groups["sum"].to_numpy()
    counts = groups["size"].to_numpy()
    rng = np.random.default_rng(42)
    means = []
    for _ in range(20):
        idx = rng.integers(len(groups), size=(100, len(groups)))
        means.extend(sums[idx].sum(1)/counts[idx].sum(1))
    return np.quantile(means, [.025, .975])


def confirm(folds):
    members = (WORK/"qwen_bge_blend"/"members.txt").read_text().splitlines()
    mapping = pd.read_parquet(WORK/"train_map.parquet", columns=["search_id", "pair"])
    queries = pd.read_parquet(WORK/"pairs.parquet", columns=["pair", "query"]).set_index("pair")
    query = mapping.drop_duplicates("search_id").set_index("search_id").pair.map(queries["query"])
    query = query.str.lower().str.replace("ё", "е")
    results = []
    for fold in folds:
        frame = reference(fold)
        base = validation_blend(members, fold, frame)
        neural = pd.read_parquet(WORK/"listnet"/f"{fold}.parquet")
        candidate = combine(frame, base, neural)
        metric = SearchMetric(frame)
        stats = pd.DataFrame({"base": metric.per_search(base),
                              "candidate": metric.per_search(candidate)})
        stats["delta"] = stats.candidate-stats.base
        stats["query"] = frame.search_id.iloc[metric.starts].map(query).to_numpy()
        if stats["query"].isna().any():
            raise ValueError("Missing query")
        stats["contact"] = np.maximum.reduceat(metric.y, metric.starts) == 3
        stats["old_hit"] = stats.base > 0
        stats["hit"] = stats.candidate > 0
        print(fold, stats.mean(numeric_only=True).round(7).to_dict(), bootstrap(stats.delta))
        if fold != "gap":
            results.append(stats)
    if results:
        pooled = pd.concat(results, ignore_index=True)
        print("Pooled", pooled.mean(numeric_only=True).round(7).to_dict(), bootstrap(pooled.delta))
        print("Queries", pooled["query"].nunique(), "cluster interval", cluster_interval(pooled))
        print(pooled.groupby("contact").delta.agg(["size", "mean"]))
        print(pd.crosstab(pooled.old_hit, pooled.hit))


def submit(dest):
    if dest.exists():
        raise FileExistsError(dest)
    check_space(200*1024**2)
    neural = pd.read_parquet(WORK/"listnet"/"test.parquet")
    base = pd.read_csv(WORK/"qwen_bge_blend"/"submission.csv", dtype={k:"string" for k in KEYS})
    base = base.sort_values(KEYS, ignore_index=True)
    scores = combine(base, base.score, neural)
    with TemporaryDirectory(dir=dest.parent) as tmp:
        staged = Path(tmp)/"candidate"
        export(base[KEYS], scores, staged)
        verify(staged)
        staged.rename(dest)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--folds", nargs="+", choices=["2", "3", "4", "gap"],
                        default=["2", "3", "4", "gap"])
    parser.add_argument("--submit", type=Path)
    args = parser.parse_args()
    if len(set(args.folds)) != len(args.folds):
        parser.error("Duplicate validation fold")
    confirm(args.folds)
    if args.submit:
        submit(args.submit)
