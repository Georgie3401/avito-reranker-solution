"""Generate frozen features for all candidates, reusing any shortlist scores."""
import argparse

import numpy as np
import pandas as pd

from src.checkpoint import WORK, check_space, save_frame
from src.competition import neural_features
from src.features import CACHE, KEYS
from src.shortlist import score


def expand(mapping, frame, logits, name):
    if not logits.index.is_unique:
        raise ValueError("Repeated neural scores")
    if not mapping[KEYS].equals(frame[KEYS]):
        raise ValueError("Candidate alignment failed")
    values = mapping.pair.map(logits)
    if not np.isfinite(values).all():
        raise ValueError("Missing or non-finite text predictions")
    features = neural_features(frame, values, name)
    return pd.concat([mapping[KEYS], features], axis=1)


def build(split, name, batch):
    check_space(200*2**20)
    mapping = pd.read_parquet(WORK/f"{split}_map.parquet")
    ids = mapping.pair.unique()
    values = score(name, ids, batch)
    columns = KEYS+["price", "pctr", "pctr_percentile", "trigram_recall"]
    frame = pd.read_parquet(CACHE/f"{split}.parquet", columns=columns)
    aligned = mapping[KEYS].merge(frame, on=KEYS, sort=False, validate="1:1")
    out = expand(mapping, aligned, values, name)
    path = WORK/f"{split}_{name}.parquet"
    if path.exists():
        if not pd.read_parquet(path).equals(out):
            raise ValueError("Existing large model feature cache differs")
    else:
        save_frame(out, path)
    print(split, name, len(ids), "pairs", len(out), "candidates", path)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("name", choices=["qwen4", "qwen8"])
    p.add_argument("split", choices=["train", "test"])
    p.add_argument("--batch", type=int)
    args = p.parse_args()
    build(args.split, args.name, args.batch or {"qwen4":64, "qwen8":32}[args.name])
