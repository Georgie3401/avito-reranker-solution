"""Reproduce a fixed blend on validation folds or fit it to all eligible searches."""
import argparse
import gc
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
from catboost import CatBoostRanker

from src.checkpoint import WORK, check_space, save_frame
from src.evaluate import bootstrap
from src.features import CACHE, KEYS
from src.metrics import SearchMetric
from src.models import ROOT, train_data
from src.paths import WEIGHTS
from src.rerank import augment, reference, train_model
from src.submission import export
from src.verify import verify


MODEL_ROOT = WEIGHTS/"catboost"


def parse_member(name):
    features, objective, seed = name.split("-")
    return features.split("_"), objective, int(seed)


def validation_score(name, fold, reference_frame):
    if name in ("base", "context"):
        return reference_frame[name].to_numpy()
    cached = pd.read_parquet(WORK/"oof"/f"{name}-{fold}.parquet")
    if not cached[KEYS].equals(reference_frame[KEYS]):
        raise ValueError(f"{name}: mismatched validation candidates")
    return cached.score.to_numpy()


def validation_blend(members, fold, frame):
    return np.mean([validation_score(m, fold, frame) for m in members], axis=0)


def evaluate(members, folds, baseline=("base",)):
    if len(set(folds)) != len(folds):
        raise ValueError("Duplicate validation folds would double-count searches")
    print("Baseline", list(baseline), "candidate", members)
    results = []
    for fold in folds:
        frame = reference(fold)
        metric = SearchMetric(frame)
        scores = validation_blend(members, fold, frame)
        previous = validation_blend(baseline, fold, frame)
        stats = pd.DataFrame({"baseline": metric.per_search(previous),
                              "candidate": metric.per_search(scores)})
        stats["delta"] = stats.candidate-stats.baseline
        stats["contact"] = frame.groupby("search_id", sort=False).target.max().to_numpy() == 3
        print(fold, stats.mean().round(7).to_dict(), "95% CI", bootstrap(stats.delta))
        if fold != "gap":
            results.append(stats)
    if results:
        pooled = pd.concat(results, ignore_index=True)
        print("Pooled", pooled.mean().round(7).to_dict(), "95% CI", bootstrap(pooled.delta))
        print(pooled.groupby("contact").mean())


def fitted_model(member, train):
    features, objective, seed = parse_member(member)
    model_path = MODEL_ROOT/f"{member}.cbm"
    if model_path.exists():
        model = CatBoostRanker()
        model.load_model(str(model_path))
    else:
        print("Fitting", member)
        model = train_model(augment(train, "train", features), objective, seed)
        model_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = model_path.with_suffix(".partial")
        model.save_model(str(tmp))
        tmp.replace(model_path)
    return model


def final_score(member, train, test):
    if member == "base":
        raise ValueError("The legacy base submission is not part of the release recipe")
    if member == "context":
        member = "context-raw-42"
    path = WORK/"test_predictions"/f"{member}.parquet"
    if path.exists():
        cached = pd.read_parquet(path)
        if not cached[KEYS].equals(test[KEYS]):
            raise ValueError("Mismatched test candidates")
        return cached.score.to_numpy()
    features, _, _ = parse_member(member)
    model = fitted_model(member, train)
    check_space()
    valid = augment(test, "test", features)
    scores = model.predict(valid[model.feature_names_], thread_count=6)
    save_frame(test[KEYS].assign(score=scores), path)
    return scores


def submit(members, directory):
    spec = "\n".join(members)+"\n"
    if directory.exists():
        manifest = directory/"members.txt"
        if manifest.is_file() and manifest.read_text() == spec:
            verify(directory)
            return
        raise FileExistsError(f"Existing output without the requested model list: {directory}")
    check_space(200*1024**2)
    train = train_data()
    test = pd.read_parquet(CACHE/"test.parquet")
    scores = []
    for member in members:
        check_space()
        scores.append(final_score(member, train, test))
        gc.collect()
    keys = test[KEYS]
    del test, train
    gc.collect()
    directory.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".staging-", dir=directory.parent) as temp:
        staged = Path(temp)/"candidate"
        export(keys, np.mean(scores, axis=0), staged)
        (staged/"members.txt").write_text(spec)
        verify(staged)
        staged.rename(directory)
    print("Verified submission:", directory)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("members", nargs="+", help="base, context or features-objective-seed")
    p.add_argument("--baseline", nargs="+", default=["base"],
                   help="Members of the comparison blend, used only for validation")
    p.add_argument("--folds", nargs="+", default=["2", "3", "4", "gap"])
    p.add_argument("--submit", type=Path)
    args = p.parse_args()
    evaluate(args.members, args.folds, args.baseline)
    if args.submit:
        submit(args.members, args.submit)
