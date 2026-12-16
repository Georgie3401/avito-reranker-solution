"""Compare fixed blends on days 2–3, then report forward and time-gap checks."""
import numpy as np
import pandas as pd

from src.metrics import SearchMetric
from src.models import EXPERIMENTS, ROOT, standardize


BLENDS = {
    "all": ["rank", "cat", "two", "gain", "multi"],
    "trees": ["rank", "cat", "gain"],
    "point": ["two", "gain", "multi"],
    "soft": ["cat", "gain", "two"],
    "anchor": ["cat", "gain", "two", "pctr"],
}


def blend(frame, names, method="score"):
    result = np.zeros(len(frame))
    for name in names:
        scores = frame[name].astype(float)
        if method == "rank":
            scores = scores.groupby(frame.search_id, sort=False).rank(pct=True)
        elif method == "score" and name in ("multi", "two", "gain", "pctr"):
            scores = np.log(scores.clip(lower=1e-6))
        result += standardize(frame, scores).to_numpy()
    return result/len(names)


def compare(fold):
    frame = pd.read_parquet(ROOT/"predictions"/f"day_{fold}.parquet")
    metric = SearchMetric(frame)
    stats = frame.iloc[metric.starts][["category", "size"]].reset_index(drop=True)
    for name in ["pctr", *EXPERIMENTS]:
        stats[name] = metric.per_search(frame[name])
    for name, members in BLENDS.items():
        for method in ["score", "rank"]:
            stats[f"{name}_{method}"] = metric.per_search(blend(frame, members, method))
    stats["day"] = fold
    return stats


def bootstrap(delta):
    rng = np.random.default_rng(42)
    x = delta.to_numpy()
    means = [rng.choice(x, size=(100, len(x))).mean(axis=1) for _ in range(20)]
    return np.quantile(np.concatenate(means), [0.025, 0.975])


if __name__ == "__main__":
    stats = pd.concat([compare(d) for d in ("2", "3", "4", "gap")], ignore_index=True)
    stats.to_parquet(ROOT/"predictions"/"search_metrics.parquet", index=False)
    metrics = stats.drop(columns=["category", "size"])
    report = metrics.groupby("day").mean().T
    report["selection"] = metrics[metrics.day.isin(["2", "3"])].mean(numeric_only=True)
    report = report.sort_values("selection", ascending=False)
    print(report.to_string(float_format=lambda x: f"{x:.7f}"))
    best = report.index[0]
    check = stats[stats.day == "4"].copy()
    check["delta"] = check[best]-check.pctr
    print(best, "day 4 paired improvement 95% CI", bootstrap(check.delta))
    for key in ["category", "size"]:
        print(check.groupby(key).delta.agg(["count", "mean"]).nlargest(10, "count"))
