"""Fit the release models from cached features, skipping completed weights."""
import argparse
import time

from src.batch_rank import METHODS as BATCH_METHODS, MODELS as BATCH_MODELS
from src.batch_rank import run as batch_run
from src.checkpoint import WORK
from src.dec_release import LIGHT
from src.finalist import MODEL_ROOT, fitted_model
from src.listnet import SEEDS as NET_SEEDS
from src.models import train_data
from src.oof import build as oof_build
from src.page_rank import MODELS as PAGE_MODELS, run as page_run
from src.pairnet import train_final as pairnet_train
from src.paths import WEIGHTS
from src.rank_objectives import MODELS as LGB_MODELS, evaluate as lightgbm_evaluate
from src.selection import BASE, ROOT
from src.set_rank import FEATURES as SET_FEATURES, VARIANTS, fit as set_fit
from src.title_model import FOLDS as TITLE_FOLDS, OUT as TITLE_OUT, fit as title_fit, infer as title_infer
from src.token_adjust import MODELS as TOKEN_MODELS, run as token_run

TAGS = (BASE, BASE+"_band", BASE+"_title")
TITLE_SEEDS = (42, 123)


def seconds(t):
    return round(time.monotonic()-t, 1)


def ensure_title():
    TITLE_OUT.mkdir(parents=True, exist_ok=True)
    weights = [TITLE_OUT/f"coef_{k}.npy" for k in range(TITLE_FOLDS)]
    centers = [TITLE_OUT/f"center_{k}.parquet" for k in range(TITLE_FOLDS)]
    if not all(p.exists() for p in weights + centers):
        title_fit(2, TITLE_OUT)
    for split in ("train", "test"):
        path = WORK/f"{split}_title.parquet"
        if not path.exists():
            title_infer(split, TITLE_OUT, "title")
    print("Title ridge ready")


def ensure_catboost():
    missing = [f"{tag}-gpu-{seed}" for tag in TAGS for seed in TITLE_SEEDS
               if not (MODEL_ROOT/f"{tag}-gpu-{seed}.cbm").exists()]
    if not missing:
        print("CatBoost final models already present")
        return
    train = train_data()
    for member in missing:
        t = time.monotonic()
        fitted_model(member, train)
        print("trained CatBoost", member, seconds(t))
    del train


def ensure_lightgbm():
    models = [LGB_MODELS/f"{method}_{seed}.model" for method in LIGHT for seed in TITLE_SEEDS]
    cache = ROOT/"objectives"/"test.parquet"
    if all(p.exists() for p in models) and cache.exists():
        print("LightGBM final models and test cache already present")
        return
    t = time.monotonic()
    # Pass every method so a resumed run always writes a complete test table.
    lightgbm_evaluate("test", LIGHT)
    print("LightGBM stage", LIGHT, seconds(t))


def ensure_pairnet():
    pairnet_train()


def ensure_sets():
    mode_paths = [ROOT/"sets"/f"{m}_test.parquet" for m in VARIANTS]
    weight_paths = [WEIGHTS/"sets"/f"{m}-{s}.pt" for m in VARIANTS for s in NET_SEEDS]
    transform = WEIGHTS/"sets"/"transform.npz"
    if transform.exists() and all(p.exists() for p in mode_paths+weight_paths):
        print("sets final models already present")
        return
    set_fit("test", VARIANTS, SET_FEATURES)


def ensure_title_sets():
    modes = ("plain", "residual")
    mode_paths = [ROOT/"title_sets"/f"{m}_test.parquet" for m in modes]
    weight_paths = [WEIGHTS/"title_sets"/f"{m}-{s}.pt" for m in modes for s in NET_SEEDS]
    transform = WEIGHTS/"title_sets"/"transform.npz"
    if transform.exists() and all(p.exists() for p in mode_paths+weight_paths):
        print("title_sets final models already present")
        return
    set_fit("test", modes, SET_FEATURES+["title"], prefix="title_")


def ensure_tokens():
    path = TOKEN_MODELS/"weights_80.npz"
    cache = ROOT/"tokens"/"test_80.parquet"
    if path.exists() and cache.exists():
        print("Token adjustment weights and test cache already present", path)
        return
    t = time.monotonic()
    token_run(["test"], 80)
    print("trained token adjustment", seconds(t))


def ensure_batch():
    models = [BATCH_MODELS/f"{method}_{seed}.model"
              for method in BATCH_METHODS for seed in (42, 123, 731)]
    if all(p.exists() for p in models):
        print("Batch repeat models already present")
        return
    t = time.monotonic()
    batch_run(True, BATCH_METHODS, [0])
    print("Batch repeat stage", seconds(t))


def ensure_page():
    models = [PAGE_MODELS/f"page_terms_{parts}_{seed}.model"
              for parts in (1, 3) for seed in (42, 123)]
    if all(p.exists() for p in models) and (ROOT/"browse"/"correction_test.parquet").exists():
        print("Page term models already present")
        return
    t = time.monotonic()
    page_run(test=True)
    print("Page term stage", seconds(t))


STEPS = {
    "title": ensure_title,
    "oof": lambda: oof_build(),
    "catboost": ensure_catboost,
    "lightgbm": ensure_lightgbm,
    "pairnet": ensure_pairnet,
    "sets": ensure_sets,
    "title_sets": ensure_title_sets,
    "tokens": ensure_tokens,
    "batch": ensure_batch,
    "page": ensure_page,
}


def main(steps):
    order = ["title", "oof", "catboost", "lightgbm", "pairnet", "sets", "title_sets",
             "tokens", "batch", "page"]
    selected = set(steps) if steps else set(order)
    for name in order:
        if name not in selected:
            continue
        t = time.monotonic()
        print(f"=== {name} ===")
        STEPS[name]()
        print(f"--- {name} done in {seconds(t)}s ---")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("steps", nargs="*", choices=list(STEPS))
    args = p.parse_args()
    main(args.steps)
