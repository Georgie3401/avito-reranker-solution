"""Build any missing test caches from trained weights and export the verified submission."""
import argparse
import shutil

import numpy as np
import pandas as pd

from src.batch_rank import METHODS as BATCH_METHODS, MODELS as BATCH_MODELS, OUT as BATCH_OUT
from src.batch_rank import run as batch_run
from src.checkpoint import WORK
from src.dec_release import LIGHT, release
from src.features import CACHE, KEYS
from src.finalist import MODEL_ROOT, final_score
from src.listnet import SEEDS as NET_SEEDS
from src.oof import TAGS, SEEDS as TREE_SEEDS
from src.page_rank import MODELS as PAGE_MODELS, run as page_run
from src.pairnet import OUT as PAIRNET_MODELS, score_test as pairnet_score_test
from src.paths import SUBMISSION, WEIGHTS
from src.rank_objectives import MODELS as LGB_MODELS, OUT as LGB_OUT, evaluate as lightgbm_evaluate
from src.selection import NEW, ROOT, frame
from src.set_rank import FEATURES as SET_FEATURES, fit as set_fit
from src.title_model import FOLDS as TITLE_FOLDS, OUT as TITLE_OUT
from src.token_adjust import MODELS as TOKEN_MODELS, run as token_run
from src.train_all import ensure_title


def keys_match(path, expected):
    if not path.exists():
        return False
    cached = pd.read_parquet(path, columns=KEYS)
    return cached[KEYS].equals(expected)


def finite_columns(path, columns):
    if not path.exists():
        return False
    saved = pd.read_parquet(path, columns=list(columns))
    return all(np.isfinite(saved[column].to_numpy()).all() for column in columns)


def ensure_catboost_test():
    test = pd.read_parquet(CACHE/"test.parquet")
    for tag in TAGS:
        for seed in TREE_SEEDS:
            member = f"{tag}-gpu-{seed}"
            model = MODEL_ROOT/f"{member}.cbm"
            if not model.exists():
                raise FileNotFoundError(f"Missing CatBoost weight: {model}")
            final_score(member, None, test)
    return test[KEYS]


def ensure_lightgbm_test(keys):
    models = [LGB_MODELS/f"{method}_{seed}.model" for method in LIGHT for seed in TREE_SEEDS]
    missing = [p for p in models if not p.exists()]
    if missing:
        raise FileNotFoundError(f"Missing LightGBM weights: {missing[0]}")
    cache = LGB_OUT/"test.parquet"
    if keys_match(cache, keys):
        saved = pd.read_parquet(cache, columns=KEYS+list(LIGHT))
        if all(np.isfinite(saved[column].to_numpy()).all() for column in LIGHT):
            print("LightGBM test cache already present")
            return
    lightgbm_evaluate("test", LIGHT)


def ensure_pairnet_test(keys):
    required = [PAIRNET_MODELS/"transform.npz"]
    required += [PAIRNET_MODELS/f"{name}-{seed}.pt"
                 for name in ("onehot", "piecewise") for seed in NET_SEEDS]
    missing = [p for p in required if not p.exists()]
    if missing:
        raise FileNotFoundError(f"Missing PairNet weight: {missing[0]}")
    paths = [WORK/name/"test.parquet" for name in ("onehot", "piecewise")]
    if all(keys_match(path, keys) and finite_columns(path, ["score"]) for path in paths):
        print("PairNet test cache already present")
        return
    pairnet_score_test()


def ensure_sets_test(keys, prefix, modes, features):
    weights = [WEIGHTS/(prefix+"sets")/f"{mode}-{seed}.pt"
               for mode in modes for seed in NET_SEEDS]
    weights.append(WEIGHTS/(prefix+"sets")/"transform.npz")
    missing = [p for p in weights if not p.exists()]
    if missing:
        raise FileNotFoundError(f"Missing network weight: {missing[0]}")
    paths = [ROOT/(prefix+"sets")/f"{mode}_test.parquet" for mode in modes]
    if all(keys_match(path, keys) and finite_columns(path, ["score"]) for path in paths):
        print(prefix+"sets test cache already present")
        return
    set_fit("test", modes, features, prefix=prefix)


def ensure_tokens_test(keys):
    weight = TOKEN_MODELS/"weights_80.npz"
    if not weight.exists():
        raise FileNotFoundError(f"Missing token weights: {weight}")
    cache = ROOT/"tokens"/"test_80.parquet"
    if keys_match(cache, keys) and finite_columns(cache, ["delta"]):
        print("Token test cache already present")
        return
    token_run(["test"], 80)


def ensure_batch_test(keys):
    models = [BATCH_MODELS/f"{method}_{seed}.model"
              for method in BATCH_METHODS for seed in (42, 123, 731)]
    missing = [p for p in models if not p.exists()]
    if missing:
        raise FileNotFoundError(f"Missing batch weight: {missing[0]}")
    cache = BATCH_OUT/"final"/"delta_0.parquet"
    if keys_match(cache, keys) and finite_columns(cache, ["list", "soft", "binary", "cat"]):
        print("Batch test cache already present")
        return
    batch_run(True, BATCH_METHODS, [0])


def ensure_page_test(keys):
    models = [PAGE_MODELS/f"page_terms_{parts}_{seed}.model"
              for parts in (1, 3) for seed in (42, 123)]
    missing = [p for p in models if not p.exists()]
    if missing:
        raise FileNotFoundError(f"Missing page weight: {missing[0]}")
    cache = ROOT/"browse"/"correction_test.parquet"
    if keys_match(cache, keys) and finite_columns(cache, ["terms1", "terms3"]):
        print("Page test cache already present")
        return
    page_run(test=True)


def build_caches():
    ensure_title()
    keys = ensure_catboost_test()
    ensure_lightgbm_test(keys)
    ensure_pairnet_test(keys)
    ensure_sets_test(keys, "", NEW, SET_FEATURES)
    ensure_sets_test(keys, "title_", ("plain", "residual"), SET_FEATURES+["title"])
    ensure_tokens_test(keys)
    ensure_batch_test(keys)
    ensure_page_test(keys)
    return frame("test")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--caches-only", action="store_true")
    args = p.parse_args()
    build_caches()
    if args.caches_only:
        print("All test prediction caches ready")
        return
    if SUBMISSION.exists():
        if SUBMISSION.is_dir():
            shutil.rmtree(SUBMISSION)
        else:
            SUBMISSION.unlink()
    release(SUBMISSION)


if __name__ == "__main__":
    main()
