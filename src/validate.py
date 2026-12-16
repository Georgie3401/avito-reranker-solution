"""Chronological model comparison; save out-of-fold predictions for paired analysis."""
import argparse

import pandas as pd

from src.features import KEYS
from src.metrics import SearchMetric
from src.models import EXPERIMENTS, ROOT, predict, train_data


def validate(fold, data, names):
    day = 4 if fold == "gap" else int(fold)
    train = data[data.day < (1 if fold == "gap" else day)]
    valid = data[data.day == day].reset_index(drop=True)
    metric = SearchMetric(valid)
    output = valid[KEYS+["category", "size", "target", "pctr"]].copy()
    path = ROOT/"predictions"/f"day_{fold}.parquet"
    path.parent.mkdir(parents=True, exist_ok=True)
    print(f"fold {fold}: {len(train):,} training rows, {metric.active.sum():,} searches")
    print(f"pctr: {metric(output.pctr):.8f}")
    for name in names:
        output[name] = predict(name, train, valid)
        print(f"{name}: {metric(output[name]):.8f}")
        output.to_parquet(path, index=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--folds", nargs="+", default=["2", "3", "4", "gap"])
    parser.add_argument("--models", nargs="+", choices=EXPERIMENTS, default=EXPERIMENTS)
    args = parser.parse_args()
    data = train_data()
    for fold in args.folds:
        validate(fold, data, args.models)
