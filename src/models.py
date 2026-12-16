"""Fit on complete active searches. Use the same transformations at inference."""
import lightgbm as lgb
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from catboost import CatBoostRanker

from src.features import CACHE, KEYS, RAW
from src.metrics import DISCOUNT, group_sizes
from src.paths import WORKROOT


ROOT = WORKROOT
EXPERIMENTS = ("raw", "relative", "personal", "rank", "cat", "multi", "two", "gain")


def train_data():
    # Each row group is a complete batch of searches from features.build().
    source = pq.ParquetFile(CACHE/"train.parquet")
    parts = []
    for i in range(source.num_row_groups):
        frame = source.read_row_group(i).to_pandas()
        active = frame.groupby("search_id", sort=False).target.transform("max").gt(0)
        parts.append(frame[active])
    return pd.concat(parts, ignore_index=True)


def columns(frame, name):
    if name == "raw":
        return RAW
    numeric = frame.drop(columns=KEYS+["day", "target"])
    # Every candidate in a search has the same location in these data.
    numeric = numeric.drop(columns=["locations", "location_id_count", "location_id_share",
                                    "location_pctr_gap", "location_pctr_rank"])
    if name in ("relative", "personal"):
        numeric = numeric.loc[:, :"user_price_positive"].drop(columns=["title_count", "title_share"])
    if name == "relative":
        numeric = numeric.loc[:, ~numeric.columns.str.contains("user")]
    return list(numeric)


def normalized_gain(y, sizes):
    """Conditional expected target/IDCG is the score that maximizes expected NDCG."""
    starts = np.cumsum(sizes)-sizes
    contacts = np.add.reduceat((y == 3).astype(int), starts)
    positive = np.add.reduceat((y > 0).astype(int), starts)
    cum = np.r_[0, DISCOUNT.cumsum()]
    ideal = cum[positive.clip(max=10)] + 2*cum[contacts.clip(max=10)]
    return y / np.repeat(ideal, sizes)


def predict(name, train, test, seed=42, save=False, rounds=None):
    cols = columns(train, name)
    x, valid = train[cols], test[cols]
    sizes = group_sizes(train.search_id)
    y = train.target.to_numpy()
    path = ROOT/"models"/f"{name}_{seed}"
    if save:
        path.parent.mkdir(parents=True, exist_ok=True)
    if name == "cat":
        model = CatBoostRanker(
            loss_function="QuerySoftMax", iterations=rounds or 160, depth=6,
            learning_rate=0.085, l2_leaf_reg=4, random_seed=seed, verbose=False,
            allow_writing_files=False, thread_count=8,
        )
        model.fit(x, y, group_id=np.repeat(np.arange(len(sizes)), sizes))
        if save:
            model.save_model(str(path)+".cbm")
        return model.predict(valid, thread_count=8)

    def fit(objective, label, n, suffix="", **kwargs):
        rank = objective == "lambdarank"
        data = lgb.Dataset(x, label=label, group=sizes if rank else None)
        params = dict(
            objective=objective, num_leaves=19, learning_rate=0.065,
            min_data_in_leaf=200, lambda_l2=3, feature_fraction=0.85,
            max_bin=127, seed=seed, num_threads=8, verbosity=-1,
            force_col_wise=True, **kwargs,
        )
        model = lgb.train(params, data, num_boost_round=rounds or n)
        if save:
            model.save_model(str(path)+suffix+".txt")
        return model.predict(valid, num_threads=8)

    if name == "multi":
        prob = fit("multiclass", y.clip(max=2), 75, num_class=3)
        return prob[:, 1]+3*prob[:, 2]
    if name == "two":
        opened = fit("binary", y > 0, 85, "_action")
        x = x.loc[y > 0]
        contact = fit("binary", y[y > 0] == 3, 35, "_contact")
        return opened*(1+2*contact)
    if name == "gain":
        return fit("cross_entropy", normalized_gain(y, sizes), 85)
    if name not in EXPERIMENTS:
        raise ValueError(name)
    return fit("lambdarank", y, 85, label_gain=[0, 1, 2, 3],
               lambdarank_truncation_level=13, eval_at=[10])


def standardize(frame, scores):
    group = pd.Series(np.asarray(scores), index=frame.index).groupby(frame.search_id, sort=False)
    return (scores-group.transform("mean")) / group.transform("std").fillna(0).clip(lower=1e-8)
