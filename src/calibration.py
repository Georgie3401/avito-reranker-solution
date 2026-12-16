"""Estimate small conditional score corrections from strictly earlier out-of-fold predictions."""
import argparse

import numpy as np
import pandas as pd
import torch

from src.checkpoint import WORK, check_space, save_frame
from src.evaluate import bootstrap
from src.features import CACHE, KEYS
from src.finalist import validation_blend
from src.gpu import check_gpu, training_memory
from src.listnet import SEEDS, fit, groups
from src.metrics import SearchMetric, group_sizes
from src.models import normalized_gain, standardize, train_data
from src.rerank import augment, reference, train_model

FOLDER = WORK/"calibration"


def first_fold():
    """Day one is needed only for estimating corrections to predicted scores."""
    check_space()
    path = FOLDER/"1.parquet"
    if path.exists():
        return
    data = augment(train_data(), "train", ["lexical", "market", "qwen", "bge"])
    train = data[data.day == 0]
    valid = data[data.day == 1].reset_index(drop=True)
    net = fit(train, valid, SEEDS)
    predictions = []
    for seed in [42, 123]:
        model = train_model(train, "gpu", seed)
        predictions.append(model.predict(valid[model.feature_names_], thread_count=6))
    result = valid[KEYS+["target"]].assign(net=net, tree=np.mean(predictions, axis=0))
    save_frame(result, path)
    print("Day 1 training scores", len(result))


def inputs():
    cols = KEYS+["pctr", "price_center", "user_price_distance", "user_history_present",
                "user_item_views_7d", "trigram_recall", "query_words", "price_std",
                "item_age_days", "category", "user_logcat_views_7d"]
    data = pd.read_parquet(CACHE/"train.parquet", columns=cols)
    qwen = pd.read_parquet(WORK/"train_qwen.parquet", columns=KEYS+["qwen", "qwen_pct"])
    bge = pd.read_parquet(WORK/"train_bge.parquet", columns=KEYS+["bge", "bge_pct"])
    if not qwen[KEYS].equals(bge[KEYS]):
        raise ValueError("Text keys differ")
    return qwen.assign(bge=bge.bge, bge_pct=bge.bge_pct).merge(data, on=KEYS, validate="1:1")


def build(day, features):
    if day == 1:
        frame = pd.read_parquet(FOLDER/"1.parquet")
    else:
        fold = str(day)
        frame = reference(fold)
        net = pd.read_parquet(WORK/"listnet"/f"{day}.parquet")
        if not frame[KEYS].equals(net[KEYS]):
            raise ValueError("Missing out-of-fold predictions")
        members = (WORK/"qwen_bge_blend"/"members.txt").read_text().splitlines()
        frame["tree"] = validation_blend(members, fold, frame)
        frame["net"] = net.score
    f = frame.merge(features, on=KEYS, validate="1:1")
    if not f[KEYS].equals(frame[KEYS]):
        raise ValueError("Missing features")
    ids = f.search_id
    def z(values):
        return standardize(f, values.fillna(0.)).clip(-4, 4)
    tree = standardize(f, f.tree)
    net = standardize(f, f.net)
    base = .75*tree+.25*net
    rank = base.groupby(ids, sort=False).rank(ascending=False, method="first")
    signals = {
        "base": base,
        "net_tree": net-tree,
        "qwen": z(f.qwen),
        "bge": z(f.bge),
        "pctr": z(f.pctr),
        "trigram": z(f.trigram_recall),
        "price": z(f.price_center),
        "budget": -z(f.user_price_distance),
        "seen": f.user_item_views_7d.fillna(0).gt(0).astype(float),
        "age": z(np.log1p(f.item_age_days)),
        "first": rank.eq(1).astype(float),
        "short": rank.le(10).astype(float),
    }
    def avg(v):
        return v.groupby(ids, sort=False).transform("mean")
    context = {
        "bias": np.ones(len(f)),
        "semantic": (avg((f.qwen_pct-f.bge_pct).abs())-.2)*5,
        "agreement": (avg((net-tree).abs())-.3)*3,
        "history": f.user_history_present.fillna(0)-.8,
        "budget": avg(f.user_price_distance.notna())-.6,
        "familiar": avg(np.log1p(f.user_logcat_views_7d.fillna(0)))/2-1,
        "spread": f.price_std.fillna(0).clip(upper=2)-1,
        "length": (f.query_words.clip(upper=6)-2)/3,
        "clothing": f.category.isin([27,29]).astype(float)-.25,
        "parts": f.category.eq(10).astype(float)-.1,
        "score_std": (f.tree.groupby(ids, sort=False).transform("std").fillna(0)-.4)*2,
    }
    s = np.column_stack(list(signals.values())).astype(np.float32)
    c = np.column_stack(list(context.values())).astype(np.float32)
    if not np.isfinite(s).all() or not np.isfinite(c).all():
        raise ValueError("Nonfinite calibration features")
    return frame[KEYS+["target"]], s, c


def calibrate(training, valid, penalty, dynamic):
    check_gpu()
    table = pd.concat([item[0] for item in training], ignore_index=True)
    s = torch.from_numpy(np.concatenate([item[1] for item in training])).cuda()
    c = torch.from_numpy(np.concatenate([item[2] for item in training])).cuda()
    if not dynamic:
        c = c[:, :1]
    idx = torch.from_numpy(groups(table.search_id)).cuda()
    gain = normalized_gain(table.target.to_numpy(dtype=float), group_sizes(table.search_id))
    y = torch.tensor(gain, device="cuda", dtype=torch.float32)
    mask = idx >= 0
    target = y[idx]*mask
    weights = torch.nn.Parameter(torch.zeros((c.shape[1], s.shape[1]), device="cuda"))
    optimizer = torch.optim.LBFGS([weights], max_iter=40, line_search_fn="strong_wolfe")
    def closure():
        optimizer.zero_grad()
        # The base logit scale is learned without penalizing temperature.
        score = .5*s[:, 0] + ((c @ weights)*s).sum(1)
        logits = score[idx].masked_fill(~mask, -1e9)
        loss = -(logits.log_softmax(1)*target).sum(1).mean()
        loss = loss + penalty*weights.flatten()[1:].square().sum()
        loss.backward()
        return loss
    optimizer.step(closure)
    training_memory([weights])
    w = weights.detach().cpu().numpy()
    print("base temperature coefficient", round(float(.5+w[0,0]), 4))
    return .5*valid[1][:,0] + ((valid[2][:,:len(w)] @ w)*valid[1]).sum(1)


def run(days):
    first_fold()
    features = inputs()
    folds = [build(i, features) for i in range(1, max(days)+1)]
    results = []
    for day in days:
        valid = folds[day-1]
        metric = SearchMetric(valid[0])
        stats = {"base": metric.per_search(valid[1][:,0])}
        for mode, penalty in [("fixed", .1), ("dynamic", .1), ("dynamic", .01)]:
            check_space()
            label = f"{mode}_{penalty}"
            scores = calibrate(folds[:day-1], valid, penalty, mode == "dynamic")
            stats[label] = metric.per_search(scores)
            save_frame(valid[0][KEYS].assign(score=scores), FOLDER/f"{label}_{day}.parquet")
        stats = pd.DataFrame(stats)
        print(day, stats.mean().round(7).to_dict())
        results.append(stats)
    pooled = pd.concat(results, ignore_index=True)
    for name in pooled.columns[1:]:
        delta = pooled[name]-pooled.base
        print(name, pooled[name].mean(), delta.mean(), bootstrap(delta))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("days", nargs="+", type=int, choices=[2, 3, 4])
    args = p.parse_args()
    if len(set(args.days)) != len(args.days):
        p.error("Duplicate validation day")
    run(args.days)
