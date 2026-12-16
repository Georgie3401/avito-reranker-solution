"""Verify the exact packed top-10 positions against the saved CSV."""
import argparse
import base64
import zlib
from pathlib import Path

import numpy as np
import pandas as pd

from pack_submission import HEADER, align_predictions, test_fingerprint
from src.features import KEYS


def verify(directory):
    keys = pd.read_csv("dataset/test.csv", usecols=KEYS, dtype="string", keep_default_na=False)
    scores = pd.read_csv(directory/"submission.csv", dtype={k: "string" for k in KEYS},
                         keep_default_na=False, float_precision="round_trip")
    frame = align_predictions(keys, scores).sort_values(KEYS, ignore_index=True)
    header, fingerprint, payload = (directory/"submission-top10.txt").read_text().splitlines()
    if header != HEADER or fingerprint != test_fingerprint(frame):
        raise ValueError("Wrong packed format or test fingerprint")
    raw = zlib.decompress(base64.b64decode(payload, validate=True))
    # This dataset has at most 100 candidates per search (one-byte positions).
    groups = frame.groupby("search_id", sort=False).size().to_numpy()
    if groups.max() > 256:
        raise ValueError("Expected one-byte indices")
    values = frame.score.to_numpy()
    expected = bytearray()
    offset = 0
    for size in groups:
        order = np.argsort(-values[offset:offset+size], kind="stable")[:10]
        expected.extend(order.tolist())
        offset += size
    if expected != raw:
        raise ValueError("Packed ranking differs from the CSV")
    print(f"Verified {len(frame):,} candidates, {len(groups):,} searches, {len(raw):,} positions")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("directory", nargs="?", type=Path, default=Path("."))
    verify(parser.parse_args().directory)
