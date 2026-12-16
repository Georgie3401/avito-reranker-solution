"""Compare context, tree counts and seed stability on forward development folds."""
import argparse

import pandas as pd

from src.features import CACHE, KEYS
from src.metrics import SearchMetric
from src.models import ROOT, predict, train_data


def contextual(frame, split="train", gap=False):
    features = pd.read_parquet(CACHE/f"{split}_context.parquet")
    if gap:
        history = pd.read_parquet(CACHE/"gap_context.parquet")
        if not features[KEYS].equals(history[KEYS]):
            raise ValueError("Mismatched context")
        features[history.columns] = history
    features = features.astype({c: "float32" for c in features if c not in KEYS})
    result = frame.merge(features, on=KEYS, how="left", sort=False, validate="one_to_one")
    if result["item_id_impressions"].isna().any():
        raise ValueError("Missing context")
    return result


def tune():
    data = train_data()
    extra = contextual(data)
    for day in (2, 3):
        baseline = pd.read_parquet(ROOT/"predictions"/f"day_{day}.parquet")
        valid = data[data.day == day].reset_index(drop=True)
        if not baseline[KEYS].equals(valid[KEYS]):
            raise ValueError("Mismatched development fold")
        metric = SearchMetric(valid)
        for model in ["gain", "cat"]:
            base = baseline[model].to_numpy()
            print(day, model, "reference", metric(base))
            for name, frame, seed, count in [
                ("short", data, 42, 45 if model == "gain" else 85),
                ("long", data, 42, 135 if model == "gain" else 240),
                ("seed", data, 123, None),
                ("context", extra, 42, None),
            ]:
                scores = predict(model, frame[frame.day < day], frame[frame.day == day],
                                 seed=seed, rounds=count)
                print(day, model, name, metric(scores), "avg", metric((scores+base)/2))
                baseline[model+"_"+name] = scores
        baseline.to_parquet(ROOT/"predictions"/f"tune_{day}.parquet", index=False)
    print(summary().to_string())


def summary():
    rows = []
    for day in (2, 3):
        frame = pd.read_parquet(ROOT/"predictions"/f"tune_{day}.parquet")
        metric = SearchMetric(frame)
        results = {}
        for model in ["gain", "cat"]:
            for col in [model, model+"_short", model+"_long", model+"_context"]:
                results[col] = metric.per_search(frame[col])
            results[model+"_seeds"] = metric.per_search((frame[model]+frame[model+"_seed"])/2)
        rows.append(pd.DataFrame(results).assign(day=day))
    scores = pd.concat(rows, ignore_index=True)
    report = scores.groupby("day").mean().T
    report["pooled"] = scores.drop(columns="day").mean()
    return report.sort_values("pooled", ascending=False)


def check():
    from src.evaluate import bootstrap

    data = train_data()
    for fold, cutoff in [("2", 2), ("3", 3), ("4", 4)]:
        frame = pd.read_parquet(ROOT/"predictions"/f"day_{fold}.parquet")
        subset = data[(data.day < cutoff) | (data.day == cutoff)]
        valid = subset[subset.day == cutoff].reset_index(drop=True)
        if not frame[KEYS].equals(valid[KEYS]):
            raise ValueError("Mismatched holdout")
        second = predict("cat", subset[subset.day < cutoff], valid, seed=123)
        frame["cat_seeds"] = (frame.cat+second)/2
        extra = contextual(subset, gap=fold == "gap")
        frame["cat_context"] = predict("cat", extra[extra.day < cutoff], extra[extra.day == cutoff])
        metric = SearchMetric(frame)
        baseline = metric.per_search(frame.cat)
        for name in ("cat", "cat_seeds", "cat_context"):
            scores = metric.per_search(frame[name])
            print(fold, name, scores.mean(), "delta CI", bootstrap(pd.Series(scores-baseline)))
        frame.to_parquet(ROOT/"predictions"/f"tune_{fold}.parquet", index=False)
        del extra


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    if parser.parse_args().check:
        check()
    else:
        tune()
