"""Check inputs before either training script removes weights or caches."""
import argparse
from importlib import import_module

import pandas as pd
import pyarrow.parquet as pq
from catboost.utils import get_gpu_device_count

from pack_submission import align_predictions
from src.browsing import path as browse_path
from src.checkpoint import check_space
from src.dec_release import check_destination
from src.features import KEYS, RAW
from src.gpu import check_gpu
from src.impressions import name as link_path
from src.pairnet import FEATURES as PAIR_FEATURES
from src.paths import CACHE, ROOT, SUBMISSION, WORK
from src.set_rank import FEATURES as SET_FEATURES


def check_csv_inputs():
    required = set(KEYS + RAW + [
        "day", "query", "title", "user_known", "user_history_present", "user_views_7d",
        "user_item_views_7d", "user_logcat_views_7d", "user_item_hours_since_view",
        "user_logcat_view_share_7d", "user_logcat_hours_since_view",
        "user_logcat_median_view_price_7d", "price_vs_user_logcat_median_7d",
    ])
    for split in ("train", "test"):
        path = ROOT/"dataset"/f"{split}.csv"
        row = pd.read_csv(path, nrows=1)
        columns = required | {"target"} if split == "train" else required
        if row.empty or not columns.issubset(row):
            raise ValueError(f"Empty or invalid {path}. Missing columns: {sorted(columns - set(row))}")

    # Detect a mismatched template before spending hours on training.
    options = dict(usecols=KEYS, dtype="string", keep_default_na=False)
    test = pd.read_csv(ROOT/"dataset/test.csv", **options)
    template = pd.read_csv(ROOT/"sample_submission.csv", **options)
    align_predictions(test, template.assign(score=0))


def feature_files():
    """Only inputs retained by recalc_weights.sh, including validation splits."""
    yield WORK/"pairs.parquet"
    for split in ("train", "test"):
        yield CACHE/f"{split}.parquet"
        for feature in sorted({"map", *PAIR_FEATURES, *SET_FEATURES}):
            yield WORK/f"{split}_{feature}.parquet"
    for parts in (1, 3):
        for direction in ("past", "future"):
            yield WORK/f"train_{direction}{parts}.parquet"
        for day in range(1, 5):
            yield browse_path(day, parts)
    for day in (3, 4):
        yield link_path(day, 1)
    for day in range(8, 13):
        yield link_path(day, 1)
        yield browse_path(day, 1)
    for seed in (0, 123, 731, 2026):
        yield link_path(4, 3, seed)
        if seed:
            yield browse_path(4, 3, seed)


def check_features():
    for path in feature_files():
        with path.open("rb") as stream:
            if stream.read(64).startswith(b"version https://git-lfs.github.com/spec/"):
                raise ValueError(f"{path} is a Git LFS pointer. Run git lfs pull")
            stream.seek(0)
            try:
                metadata = pq.read_metadata(stream)
            except (OSError, ValueError) as error:
                raise ValueError(f"Invalid Parquet cache: {path}") from error
        columns = ["pair", "query", "title"] if path.name == "pairs.parquet" else KEYS
        if not set(columns).issubset(metadata.schema.names):
            raise ValueError(f"Missing columns in {path}. Expected {columns}")

    # The title model joins raw titles to cached rows by position.
    for split in ("train", "test"):
        raw = pd.read_csv(ROOT/f"dataset/{split}.csv", usecols=KEYS, dtype="string",
                          keep_default_na=False)
        cached = pd.read_parquet(CACHE/f"{split}.parquet", columns=KEYS)
        if not raw[KEYS].equals(cached):
            raise ValueError(f"Candidate IDs or order differ between {split}.csv and its cache")


def check_encoders():
    # Import the extra dependencies only for the stages that need them.
    from src.lexical import morphology
    from src.neural import model_directory

    for name in ("qwen", "qwen8", "bge"):
        model_directory(name)
    import_module("accelerate")
    import_module("bitsandbytes.nn")
    morphology()


def check(mode):
    # Load both entry points before cleanup so missing imports fail safely.
    import_module("src.train_all")
    import_module("src.predict")
    check_destination(SUBMISSION, replace=True)
    check_space()
    check_csv_inputs()
    if mode == "scratch":
        check_encoders()
    else:
        check_features()
    check_gpu()
    if get_gpu_device_count() < 1:
        raise RuntimeError("CatBoost cannot access a CUDA device")
    print(f"Preflight passed ({mode})")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["scratch", "cached"])
    try:
        check(parser.parse_args().mode)
    except (ImportError, OSError, RuntimeError, ValueError) as error:
        parser.exit(1, f"Preflight failed: {error}\n")
