"""Build chronological out-of-fold bases needed by the final corrections."""
import argparse

import numpy as np
import pandas as pd

from src.calibration import first_fold
from src.checkpoint import WORK, check_space, save_frame
from src.features import CACHE, KEYS
from src.models import ROOT, train_data
from src.pairnet import oof_scores as pairnet_oof
from src.rerank import augment, fit, reference

BASE = "lexical_market_qwen8_bge"
BASE_FEATURES = ["lexical", "market", "qwen8", "bge"]
SEEDS = (42, 123)
TAGS = (BASE, BASE+"_band", BASE+"_title")


def ensure_reference_frames():
    folder = ROOT/"predictions"
    paths = {day: folder/f"tune_{day}.parquet" for day in (2, 3, 4)}
    if all(path.exists() for path in paths.values()):
        return
    data = train_data()
    folder.mkdir(parents=True, exist_ok=True)
    for day, path in paths.items():
        if path.exists():
            continue
        valid = data[data.day == day].reset_index(drop=True)
        columns = [c for c in KEYS+["category", "size", "target", "pctr"] if c in valid]
        save_frame(valid[columns], path)
        print("Saved reference frame", day, len(valid))


def features_for(tag):
    features = BASE_FEATURES.copy()
    suffix = tag.removeprefix(BASE).lstrip("_")
    if suffix:
        features.append(suffix)
    return features


def ensure_catboost_oof(tags=(BASE,)):
    outputs = {}
    for tag in tags:
        for day in (2, 3, 4):
            outputs[(tag, day)] = [WORK/"oof"/f"{tag}-gpu-{seed}-{day}.parquet"
                                   for seed in SEEDS]
    if all(path.exists() for group in outputs.values() for path in group):
        return
    for tag in tags:
        missing = [(day, seed) for day in (2, 3, 4) for seed in SEEDS
                   if not (WORK/"oof"/f"{tag}-gpu-{seed}-{day}.parquet").exists()]
        if not missing:
            print("CatBoost OOF already present", tag)
            continue
        data = augment(train_data(), "train", features_for(tag))
        for day in (2, 3, 4):
            seeds = [seed for d, seed in missing if d == day]
            if not seeds:
                continue
            out = reference(str(day))
            valid = data[data.day == day].reset_index(drop=True)
            if not out[KEYS].equals(valid[KEYS]):
                raise ValueError("CatBoost OOF holdout mismatch")
            train = data[data.day < day]
            for seed in seeds:
                path = WORK/"oof"/f"{tag}-gpu-{seed}-{day}.parquet"
                if path.exists():
                    cached = pd.read_parquet(path)
                    if not cached[KEYS].equals(out[KEYS]) or not np.isfinite(cached.score).all():
                        raise ValueError("Stale CatBoost OOF prediction")
                    continue
                check_space()
                scores = fit(train, valid, "gpu", seed)
                save_frame(out[KEYS].assign(score=scores), path)
                print("CatBoost OOF", tag, day, seed, len(scores))
            del train
        del data


def ensure_pairnet_oof(folds=(2, 3, 4)):
    missing = [day for day in folds if not all(
        (WORK/name/f"{day}.parquet").exists() for name in ("onehot", "piecewise"))]
    if not missing:
        return
    data = augment(train_data(), "train", ["lexical", "market", "qwen", "bge"])
    for day in missing:
        pairnet_oof(str(day), data)
    del data


def build(folds=(2, 3, 4), tags=TAGS):
    ensure_reference_frames()
    first_fold()
    ensure_catboost_oof(tags)
    ensure_pairnet_oof(folds)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--folds", nargs="+", default=["2", "3", "4"])
    p.add_argument("--tags", nargs="+", choices=TAGS, default=list(TAGS))
    args = p.parse_args()
    build(args.folds, tuple(args.tags))
