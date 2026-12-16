"""Chronological, restartable comparison of hybrid and tabular listwise models."""
import argparse

import numpy as np
import pandas as pd
from catboost import CatBoostRanker

from src.checkpoint import WORK, check_space, save_frame
from src.evaluate import bootstrap
from src.features import CACHE, KEYS
from src.metrics import SearchMetric, group_sizes
from src.models import ROOT, columns, normalized_gain, train_data


LOSSES = {
    "gpu": "QuerySoftMax", "gpuyeti": "YetiRank", "gpupair": "PairLogit",
    "raw": "QuerySoftMax", "idcg": "QuerySoftMax", "equal": "QuerySoftMax",
    "shallow": "QuerySoftMax", "deep": "QuerySoftMax", "deepidcg": "QuerySoftMax",
    "lambda": "LambdaMart:metric=NDCG;top=10;type=Base",
    "yeti": "YetiRank:mode=NDCG;top=10;dcg_type=Base",
    "pair": "YetiRankPairwise:mode=NDCG;top=10;dcg_type=Base",
}


def without_history(frame):
    derived = {"price_vs_user_logcat_median_7d", "history_center", "budget_gap", "budget_distance"}
    return frame.drop(columns=[c for c in frame if c in derived or
                               (c.startswith("user_") and c != "user_known")])


def relative_text(frame):
    """Search-local price dispersion and relative lexical evidence."""
    ids = frame.search_id
    prices = frame.price.groupby(ids, sort=False)
    median = prices.transform("median")
    low = prices.transform("quantile", q=.25)
    high = prices.transform("quantile", q=.75)
    extra = {
        "price_rel_median": frame.price / median.where(median > 0),
        "price_in_iqr": frame.price.between(low, high),
        "price_robust_z": (frame.price-median) / (high-low).where(high > low),
    }
    for col in ("match_words", "jaccard", "title_len", "lemma_jaccard", "trigram_recall"):
        vals = frame[col]
        group = vals.groupby(ids, sort=False)
        rank = group.rank(ascending=False, method="min")
        extra[col+"_within_z"] = (vals-group.transform("mean")) / (group.transform("std")+1e-6)
        extra[col+"_within_pct"] = rank / frame["size"]
        extra[col+"_top3"] = rank.le(3)
    return pd.concat([frame, pd.DataFrame(extra).astype("float32")], axis=1)


def augment(data, split, features, gap=False):
    if "context" in features or "idf" in features:
        # Restrict the larger context table to the current rows in the original order.
        path = WORK/f"{split}_active_context.parquet"
        if not path.exists():
            frame = pd.read_parquet(CACHE/f"{split}_context.parquet")
            if split == "train":
                labels = pd.read_parquet(CACHE/"train.parquet", columns=["search_id", "target"])
                active = labels.groupby("search_id", sort=False).target.transform("max").gt(0)
                frame = frame[active].reset_index(drop=True)
                if not frame[KEYS].equals(data[KEYS]):
                    raise ValueError("Mismatched active historical features")
                del labels
            save_frame(frame, path)
            del frame
        cols = None if "context" in features else KEYS+["idf_recall", "tfidf_cosine"]
        extra = pd.read_parquet(path, columns=cols)
        if not extra[KEYS].equals(data[KEYS]):
            raise ValueError("Mismatched context")
        if gap and "context" in features:
            history = pd.read_parquet(CACHE/"gap_context.parquet")
            mask = history.search_id.isin(data.search_id.unique())
            history = history[mask].reset_index(drop=True)
            if not history[KEYS].equals(data[KEYS]):
                raise ValueError("Mismatched gap history")
            extra[history.columns] = history
        data = pd.concat([data, extra.drop(columns=KEYS).astype("float32")], axis=1)
    for kind in features:
        if kind in ("base", "context", "idf", "nohistory", "dropmedian", "relative"):
            continue
        source = "valuegap" if gap and kind == "value" else kind
        feat = pd.read_parquet(WORK/f"{split}_{source}.parquet")
        if not feat[KEYS].equals(data[KEYS]):
            raise ValueError(f"{kind}: key or row order mismatch")
        data = pd.concat([data, feat.drop(columns=KEYS)], axis=1)
    if "dropmedian" in features:
        # Direct-column ablation only. Other features still encode related comparisons.
        data = data.drop(columns=["pctr_percentile", "pctr_center", "price_center"])
    if "relative" in features:
        data = relative_text(data)
    if data.columns.duplicated().any():
        raise ValueError("Duplicate features")
    return without_history(data) if "nohistory" in features else data


def train_model(train, objective, seed):
    check_space()
    options = {}
    if objective.startswith("gpu"):
        from src.gpu import check_gpu
        check_gpu()
        options = dict(task_type="GPU", devices="0", gpu_ram_part=.55, border_count=128)
    sizes = group_sizes(train.search_id)
    y = train.target.to_numpy(dtype=float)
    if objective in ("idcg", "deepidcg"):
        y = normalized_gain(y, sizes)
    elif objective == "equal":
        totals = np.add.reduceat(y, np.cumsum(sizes)-sizes)
        y = y/np.repeat(totals, sizes)
    if objective in ("idcg", "deepidcg", "equal"):
        y *= train.target.sum()/y.sum()
    cols = columns(train, "cat")
    iterations, depth, rate, l2 = {
        "shallow": (400, 5, 0.045, 8),
        "deep": (320, 7, 0.045, 12),
        "deepidcg": (320, 7, 0.045, 12),
    }.get(objective, (320, 7, 0.045, 12) if options else (160, 6, 0.085, 4))
    model = CatBoostRanker(
        loss_function=LOSSES[objective], iterations=iterations, depth=depth,
        learning_rate=rate, l2_leaf_reg=l2, random_seed=seed, verbose=False,
        allow_writing_files=False, thread_count=6, **options,
    )
    model.fit(train[cols], y, group_id=np.repeat(np.arange(len(sizes)), sizes))
    if options:
        if model.get_all_params().get("task_type") != "GPU":
            raise RuntimeError("Expected CatBoost GPU training")
        print("CatBoost GPU", objective, seed, model.tree_count_)
    return model


def fit(train, valid, objective, seed):
    model = train_model(train, objective, seed)
    return model.predict(valid[model.feature_names_], thread_count=6)


def reference(fold):
    saved = pd.read_parquet(ROOT/"predictions"/f"tune_{fold}.parquet")
    if "cat_seeds" in saved:
        base = saved.cat_seeds
    elif "cat_seed" in saved and "cat" in saved:
        base = (saved.cat+saved.cat_seed)/2
    elif "base" in saved:
        base = saved.base
    elif "cat" in saved:
        base = saved.cat
    else:
        base = pd.Series(0.0, index=saved.index)
    if "cat_context" in saved:
        context = saved.cat_context
    elif "context" in saved:
        context = saved.context
    else:
        context = pd.Series(0.0, index=saved.index)
    return saved[KEYS+["target"]].assign(base=base, context=context)


def run(features, objectives, seeds, folds):
    base = train_data()
    data = augment(base, "train", features)
    tag = "_".join(features)
    for fold in folds:
        if fold == "gap" and {"context", "value"}.intersection(features):
            current = augment(base, "train", features, gap=True)
        else:
            current = data
        day, end = (4, 1) if fold == "gap" else (int(fold), int(fold))
        train = current[current.day < end]
        valid = current[current.day == day].reset_index(drop=True)
        out = reference(fold)
        if not out[KEYS].equals(valid[KEYS]):
            raise ValueError("Fold alignment failed")
        metric = SearchMetric(out)
        baseline = metric.per_search(out.base)
        for objective in objectives:
            all_scores = []
            for seed in seeds:
                check_space()
                path = WORK/"oof"/f"{tag}-{objective}-{seed}-{fold}.parquet"
                if path.exists():
                    cached = pd.read_parquet(path)
                    if not cached[KEYS].equals(out[KEYS]):
                        raise ValueError("Stale predictions")
                    scores = cached.score.to_numpy()
                else:
                    scores = fit(train, valid, objective, seed)
                    save_frame(out[KEYS].assign(score=scores), path)
                all_scores.append(scores)
            avg = np.mean(all_scores, axis=0)
            values = metric.per_search(avg)
            delta = values-baseline
            print(f"{tag} {fold} {objective} {seeds} NDCG={values.mean():.7f} "
                  f"delta={delta.mean():+.7f} half-blend={metric((avg+out.base)/2):.7f}")
            if fold == "4":
                print("paired 95% CI", bootstrap(pd.Series(delta)))
        del train, valid, current


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--features", nargs="+", default=["base"])
    p.add_argument("--objectives", nargs="+", choices=LOSSES, default=["raw"])
    p.add_argument("--seeds", nargs="+", type=int, default=[42])
    p.add_argument("--folds", nargs="+", choices=["2", "3", "4", "gap"], default=["2", "3"])
    args = p.parse_args()
    run(args.features, args.objectives, args.seeds, args.folds)
