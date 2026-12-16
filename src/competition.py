"""Compare each listing to the other candidates a buyer can choose from."""
import argparse

import numpy as np
import pandas as pd

from src.checkpoint import WORK, check_space, save_frame
from src.features import CACHE, KEYS
from src.metrics import group_sizes


def local_prices(frame, relevance):
    """Price levels of high-relevance and high-PCTR alternatives in the same search."""
    price = np.log(frame.price.where(frame.price > 0))
    ids = frame.search_id
    data = {}
    for name, score in (("match", relevance), ("ctr", frame.pctr)):
        rank = score.groupby(ids, sort=False).rank(ascending=False, method="min")
        center = price.where(rank <= 8).groupby(ids, sort=False).transform("median")
        data[name+"_price"] = price-center
        data[name+"_distance"] = (price-center).abs()
    return data


def market(frame):
    ids = frame.search_id
    price = np.log(frame.price.where(frame.price > 0))
    history = frame.user_price_distance
    group = history.groupby(ids, sort=False)
    row = {
        "user_best_gap": history-group.transform("min"),
        "user_budget_pct": group.rank(pct=True),
        "user_exact_price": history.eq(0),
        "pctr_at_price": frame.pctr.groupby([ids, frame.price], sort=False).rank(ascending=False),
        "price_fraction": frame.price.mod(1000)/1000,
        "price_round": frame.price.mod(100).eq(0),
        "price_odd": frame.price.mod(10).eq(9),
        "zero_price": frame.price.eq(0),
        "age_fraction": frame.item_age_days.mod(1),
        "history_center": history-group.transform("median"),
        "ctr_log": np.log(frame.pctr.clip(lower=1e-6)),
    }
    token_sim = (frame.trigram_recall+frame.trigram_precision+frame.coverage)/3
    row.update(local_prices(frame, token_sim))
    # Combine two independent indications of price: buyer budget and comparable ads.
    reliability = frame.user_logcat_views_7d.fillna(0)/(frame.user_logcat_views_7d.fillna(0)+5)
    prior = np.log(frame.user_logcat_median_view_price_7d.where(
        frame.user_logcat_median_view_price_7d > 0))
    median = price.groupby(ids, sort=False).transform("median")
    budget = median+(prior-median).fillna(0)*reliability
    row["budget_gap"] = price-budget
    row["budget_distance"] = (price-budget).abs()
    row["price_vs_ctr"] = frame.price_percentile-frame.pctr_percentile
    row["ctr_token_gap"] = token_sim.groupby(ids, sort=False).rank(
        pct=True, ascending=False)-frame.pctr_percentile
    # Crowd density and relative PCTR among similarly priced candidates.
    ranges = np.cumsum(group_sizes(ids))
    costs = price.to_numpy()
    ctr = frame.pctr.to_numpy()
    density = np.zeros((len(frame), 4), dtype=np.float32)
    start = 0
    for end in ranges:
        p = costs[start:end]
        c = ctr[start:end]
        distance = np.abs(p[:, None]-p[None, :])
        near = distance < 0.25
        count = near.sum(axis=1)
        higher = c[None, :] > c[:, None]
        density[start:end, 0] = count/len(p)
        density[start:end, 1] = (near & higher).sum(axis=1)
        density[start:end, 2] = c - near.dot(c)/np.maximum(count, 1)
        density[start:end, 3] = (higher & (p[None, :] < p[:, None])).sum(axis=1)
        start = end
    for col, values in zip(("similar_prices", "better_at_price", "local_ctr", "cheaper_better"),
                           density.T):
        row[col] = values
    return pd.DataFrame(row, index=frame.index).astype("float32")


def neural(frame, mapping, kind):
    max_pair = int(mapping.pair.max())
    paths = sorted(p for p in (WORK/f"{kind}_scores").glob("*.parquet") if int(p.stem) <= max_pair)
    scores = pd.concat([pd.read_parquet(p) for p in paths], ignore_index=True)
    if scores.pair.duplicated().any():
        raise ValueError("Overlapping score checkpoints")
    values = mapping.pair.map(scores.set_index("pair")[kind])
    if not np.isfinite(values).all():
        raise ValueError(f"{values.isna().sum()} missing {kind} scores")
    return neural_features(frame, values, kind)


def neural_features(frame, values, kind):
    if not values.index.equals(frame.index):
        raise ValueError("Text scores must follow the candidate order")
    ids = frame.search_id
    group = values.groupby(ids, sort=False)
    gmax = group.transform("max")
    mean = group.transform("mean")
    sigma = group.transform("std")
    rank = group.rank(ascending=False, pct=True)
    rows = {
        kind: values, kind+"_gap": gmax-values, kind+"_mean": mean,
        kind+"_z": (values-mean)/(sigma+1e-4), kind+"_std": sigma,
        kind+"_pct": rank, kind+"_rank": group.rank(ascending=False),
        kind+"_ctr_disagreement": rank-frame.pctr_percentile,
        kind+"_lexical_disagreement": rank-frame.trigram_recall.groupby(
            ids, sort=False).rank(ascending=False, pct=True),
    }
    for name, arr in local_prices(frame, values).items():
        if name.startswith("match_"):
            rows[kind+"_"+name] = arr
    return pd.DataFrame(rows).astype("float32")


def build(split, kind):
    check_space()
    mapping = pd.read_parquet(WORK/f"{split}_map.parquet")
    cols = KEYS+["price", "pctr", "user_price_distance", "item_age_days", "trigram_recall",
                "trigram_precision", "coverage", "user_logcat_views_7d",
                "user_logcat_median_view_price_7d", "price_percentile", "pctr_percentile"]
    base = pd.read_parquet(CACHE/f"{split}.parquet", columns=cols)
    frame = mapping[KEYS].merge(base, how="left", validate="one_to_one", on=KEYS, sort=False)
    extra = market(frame) if kind == "market" else neural(frame, mapping, kind)
    save_frame(pd.concat([frame[KEYS], extra], axis=1), WORK/f"{split}_{kind}.parquet")
    print(split, kind, extra.shape)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("split", choices=["train", "test"])
    p.add_argument("kind", choices=["market", "qwen", "bge"])
    args = p.parse_args()
    build(args.split, args.kind)
