"""Fit the chosen model(s), align to the template, and pack the full submission."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from pack_submission import align_predictions, pack_submission
from src.evaluate import BLENDS, blend
from src.features import CACHE, KEYS
from src.models import EXPERIMENTS, ROOT, predict, train_data
from src.tune import contextual


def export(test, scores, directory):
    template = pd.read_csv("sample_submission.csv", usecols=KEYS, dtype="string",
                           keep_default_na=False)
    candidates = pd.read_csv("dataset/test.csv", usecols=KEYS, dtype="string",
                             keep_default_na=False)
    result = align_predictions(template, test[KEYS].assign(score=scores))
    packed = pack_submission(align_predictions(candidates, result))
    directory.mkdir(exist_ok=True, parents=True)
    csv = directory/"submission.csv"
    txt = directory/"submission-top10.txt"
    if csv.exists() or txt.exists():
        raise FileExistsError("Choose a fresh --output directory")
    result.to_csv(csv, index=False, mode="x")
    with txt.open("x", encoding="ascii") as output:
        output.write(packed)
    print(f"{csv}: {len(result):,} pairs, {result.search_id.nunique():,} searches")
    print(f"{txt}: {len(packed):,} bytes")


def submit(choice, seeds, directory, rounds=None, context=False):
    train = train_data()
    test = pd.read_parquet(CACHE/"test.parquet")
    if context:
        train = contextual(train)
        test = contextual(test, split="test")
    predictions = test[KEYS+["pctr"]].copy()
    if choice in EXPERIMENTS:
        members, method = [choice], None
    else:
        name, method = choice.rsplit("_", 1)
        members = BLENDS[name]
    for member in members:
        if member == "pctr":
            continue
        scores = []
        for seed in seeds:
            print("Fitting", member, seed)
            scores.append(predict(member, train, test, seed=seed, save=True, rounds=rounds))
        predictions[member] = np.mean(scores, axis=0)
    path = ROOT/"predictions"
    path.mkdir(parents=True, exist_ok=True)
    predictions.to_parquet(path/"test.parquet", index=False)
    final = blend(predictions, members, method) if method else predictions[choice]
    export(test, final, directory)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    choices = list(EXPERIMENTS)+[f"{b}_{m}" for b in BLENDS for m in ("score", "rank")]
    parser.add_argument("choice", choices=choices)
    parser.add_argument("--seeds", nargs="+", type=int, default=[42])
    parser.add_argument("--rounds", type=int)
    parser.add_argument("--context", action="store_true")
    parser.add_argument("--output", type=Path, default=Path("."))
    args = parser.parse_args()
    submit(args.choice, args.seeds, args.output, args.rounds, args.context)
