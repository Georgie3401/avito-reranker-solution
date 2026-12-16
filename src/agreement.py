"""Use the two frozen models' rank agreement to gate a shortlist correction."""
import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

from src.checkpoint import WORK, check_space
from src.evaluate import bootstrap
from src.features import KEYS
from src.metrics import SearchMetric
from src.neural_blend import cluster_interval, combine, load_neural
from src.shortlist import rerank, selection, validation_frame
from src.submission import export
from src.verify import verify


def agreement(frame):
    ranks = frame.groupby("search_id", sort=False)[["qwen", "bge"]].rank(pct=True)
    return (ranks.qwen-ranks.bge).abs().groupby(frame.search_id, sort=False).transform("mean")


def inputs(frame, mask, split):
    selected = frame.loc[mask, KEYS].reset_index(drop=True)
    result = selected
    for name in ["qwen", "bge"]:
        scores = pd.read_parquet(WORK/f"{split}_{name}.parquet", columns=KEYS+[name])
        result = result.merge(scores, on=KEYS, sort=False, validate="1:1")
    if not result[KEYS].equals(selected):
        raise ValueError("Mismatched text predictions")
    return result


def correct(frame, mask, selected, mode):
    if not frame.loc[mask, KEYS].reset_index(drop=True).equals(selected[KEYS]):
        raise ValueError("Unaligned agreement features")
    diff = agreement(selected)
    if mode in ("confident", "protect"):
        w = .1*(diff <= .2)
    elif mode == "signed":
        w = np.where(diff <= .2, .1, -.1)
    else:
        raise ValueError(mode)
    return rerank(frame, frame.base, mask, selected.bge, pd.Series(np.asarray(w), index=frame.index[mask]),
                  protect_first=mode == "protect")


def evaluate(folds, modes, variant="listnet", root=WORK):
    results = []
    pairs = pd.read_parquet(WORK/"pairs.parquet", columns=["query", "pair"]).set_index("pair")
    mapping = pd.read_parquet(WORK/"train_map.parquet", columns=["search_id", "pair"])
    query = mapping.drop_duplicates("search_id").set_index("search_id").pair.map(pairs["query"])
    query = query.str.lower().str.replace("ё", "е")
    for fold in folds:
        frame = validation_frame(fold, 0, variant, root)
        mask = selection(frame, frame.base)
        selected = inputs(frame, mask, "train")
        metric = SearchMetric(frame)
        stats = pd.DataFrame({"base": metric.per_search(frame.control)})
        for mode in modes:
            stats[mode] = metric.per_search(correct(frame, mask, selected, mode))
        print(fold, stats.mean().round(7).to_dict())
        for mode in modes:
            print(mode, "paired interval", bootstrap(stats[mode]-stats.base))
        if fold != "gap":
            stats["query"] = frame.search_id.iloc[metric.starts].map(query).to_numpy()
            if stats["query"].isna().any():
                raise ValueError("Missing query")
            stats["contact"] = np.maximum.reduceat(metric.y, metric.starts) == 3
            results.append(stats)
    if results:
        pooled = pd.concat(results, ignore_index=True)
        for mode in modes:
            delta = pooled[mode]-pooled.base
            print(mode, pooled[mode].mean(), delta.mean(), bootstrap(delta),
                  "wins/losses", (delta>0).sum(), (delta<0).sum())
            print("Query clusters", pooled["query"].nunique(), cluster_interval(pooled.assign(delta=delta)),
                  "net hits", int((pooled[mode]>0).sum()-(pooled.base>0).sum()))
            print("By contact", delta.groupby(pooled.contact).agg(["size", "mean"]))


def submit(mode, dest, variant="listnet"):
    if dest.exists():
        raise FileExistsError(dest)
    check_space(200*1024**2)
    frame = pd.read_csv(WORK/"qwen_bge_blend"/"submission.csv", dtype={k:"string" for k in KEYS})
    frame = frame.sort_values(KEYS, ignore_index=True)
    frame["base"] = combine(frame, frame.score, load_neural(variant, "test"))
    mask = selection(frame, frame.base)
    scores = correct(frame, mask, inputs(frame, mask, "test"), mode)
    with TemporaryDirectory(dir=dest.parent) as tmp:
        staged = Path(tmp)/"candidate"
        export(frame[KEYS], scores, staged)
        verify(staged)
        staged.rename(dest)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("folds", nargs="+", choices=["2", "3", "4", "gap"])
    p.add_argument("--modes", nargs="+", choices=["confident", "signed", "protect"], default=["confident"])
    p.add_argument("--submit", type=Path)
    p.add_argument("--variant", choices=["listnet", "onehot", "pairnet"], default="listnet")
    args = p.parse_args()
    if args.submit and len(args.modes) != 1:
        p.error("Select one rule to export")
    if len(set(args.folds)) != len(args.folds):
        p.error("Duplicate validation fold")
    evaluate(args.folds, args.modes, args.variant)
    if args.submit:
        submit(args.modes[0], args.submit, args.variant)
