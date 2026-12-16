"""Small listwise neural ensembles with frozen text scores and optional pCTR offsets."""
import argparse
import gc
import time

import numpy as np
import pandas as pd
import torch

from src.checkpoint import WORK, check_space, save_frame
from src.features import CACHE, KEYS
from src.gpu import check_gpu
from src.listnet import ListNet, PiecewiseNet, SEEDS, groups, ranking_loss
from src.metrics import SearchMetric, group_sizes
from src.models import columns, normalized_gain, train_data
from src.paths import WEIGHTS
from src.rerank import augment, reference

ROOT = WORK/"dec14"
VARIANTS = ["plain", "residual", "spline", "curved"]
COMPACT = ["small", "attend", "gated"]
FEATURES = ["lexical", "market", "qwen8", "bge", "band"]
SHORT = """size category price item_age_days price_center price_rank price_std item_age_days_rank
item_age_days_center item_age_days_std user_known user_views_7d user_item_views_7d user_logcat_views_7d
user_item_hours_since_view user_logcat_view_share_7d user_logcat_hours_since_view
price_vs_user_logcat_median_7d user_price_distance user_price_rank user_best_gap user_budget_pct
budget_gap budget_distance preferred preferred_distance user_strength similar_prices
trigram_recall trigram_recall_gap trigram_precision coverage number_match
title_len query_len title_count price_count pctr pctr_rank pctr_ratio pctr_z
band_p band_avg band_sd band_rank band_pct band_gap band_z band_ratio band_price band_diff
qwen8 qwen8_gap qwen8_rank qwen8_pct qwen8_z qwen8_match_price qwen8_mean
bge bge_gap bge_z bge_pct lemma_recall lemma_precision numeric_conflict fuzzy_recall
value_typical value_resid value_resid_rank value_magnitude age_resid interest_resid
popularity_resid""".split()


def prepare(train,compact=False):
    state = {}
    fields = []
    for col in columns(train, "cat"):
        if compact and col not in SHORT:
            continue
        v = train[col].to_numpy(dtype=np.float32)
        ok = v[np.isfinite(v)]
        if len(ok) == 0:
            continue
        if len(ok) != len(v):
            fields.append("?"+col)
        if ok.min() != ok.max():
            fields.append("#"+col)
            state[col] = np.quantile(ok, np.linspace(0, 1, 101)).astype("float32")
    state["piecewise"] = len(fields)
    counts = train.groupby("category", sort=False).search_id.nunique()
    fields.extend("cat="+str(cat) for cat in counts[counts>=150].index)
    state["features"] = np.asarray(fields)
    return state


def encode(data, state):
    fields = state["features"]
    matrix = np.empty((len(data), len(fields)), dtype=np.float32, order="F")
    for j,key in enumerate(fields):
        if key.startswith("cat="):
            matrix[:, j] = data.category.to_numpy() == float(key[4:])
            continue
        v = data[key[1:]].to_numpy(dtype=np.float32)
        missing = ~np.isfinite(v)
        if key.startswith("?"):
            matrix[:, j] = missing
            continue
        knots = state[key[1:]]
        rank = (np.searchsorted(knots, v, side="left") +
                np.searchsorted(knots, v, side="right")) / len(knots) - 1
        rank[missing] = 0
        matrix[:, j] = rank
    return matrix


def offset(frame):
    p = np.log(frame.band_p.clip(lower=.005))
    return (p-p.groupby(frame.search_id, sort=False).transform("mean")).clip(-2,2).to_numpy(np.float32)


def width_of(mode, state):
    return int(state["piecewise"]) if mode in ("spline","curved","piecewise") else len(state["features"])


class CompetitionNet(ListNet):
    def __init__(self,width,mode):
        super().__init__(width)
        self.mode = mode
        if mode == "attend":
            self.attention = torch.nn.MultiheadAttention(64,2,batch_first=True)
            self.norm = torch.nn.LayerNorm(64)
        else:
            self.gate = torch.nn.Sequential(torch.nn.Linear(128,64),torch.nn.SiLU(),
                                            torch.nn.Linear(64,64),torch.nn.Sigmoid())
            self.dropout = torch.nn.Dropout(.10)

    def forward(self,x,mask):
        h = self.encode(x)
        if self.mode == "attend":
            q = self.norm(h)
            ctx,_ = self.attention(q,q,h,key_padding_mask=~mask,need_weights=False)
        else:
            mean = (h*mask[...,None]).sum(1,keepdim=True)/mask.sum(1)[:,None,None]
            mx = h.masked_fill(~mask[...,None],-1.e9).amax(1,keepdim=True)
            gate = self.gate(torch.cat([mean,mx],-1))
            ctx = mean+(h-mean)*(1.-2.*gate)
            h = self.dropout(h)
        score = self.score(torch.cat([h,h-ctx],dim=-1)).squeeze(-1)
        return score.masked_fill(~mask,-1.e9)


def network(mode, width):
    if mode in ("attend","gated"):
        return CompetitionNet(width,mode)
    cls = PiecewiseNet if mode in ("spline","curved","piecewise") else ListNet
    return cls(width)


def forward(model, x, init, idx, mode):
    mask = idx >= 0
    rows = idx.clamp_min(0)
    pred = model(x[rows], mask)
    if mode in ("residual", "curved"):
        pred = pred+init[rows]
    return pred


@torch.inference_mode()
def predict(model, x, init, idx, mode):
    model.eval()
    preds = [forward(model, x, init, block, mode)[block >= 0] for block in idx.split(256)]
    result = torch.cat(preds).cpu().numpy()
    if not np.isfinite(result).all():
        raise ValueError("Nonfinite network scores")
    return result


def train_one(mode, seed, x, initial, idx, gain, epochs):
    torch.manual_seed(seed)
    model = network(mode, x.shape[1]).cuda()
    optimizer = torch.optim.AdamW(model.parameters(), lr=.002)
    for epoch in range(epochs):
        model.train()
        if epoch == epochs*2//3:
            optimizer.param_groups[0]["lr"] = .0006
        shuffle = torch.randperm(len(idx), device="cuda")
        for block in idx[shuffle].split(128):
            pred = forward(model, x, initial, block, mode)
            loss = ranking_loss(pred, gain[block.clamp_min(0)], block >= 0, "softmax")
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
            optimizer.step()
    return model


def load_transform(path):
    with np.load(path) as params:
        state = {key: params[key] for key in params.files}
    state["piecewise"] = int(state["piecewise"])
    return state


def fit(fold, modes, features, prefix="", epochs=6):
    family = prefix+"sets"
    pred_out = ROOT/family
    weight_out = WEIGHTS/family
    if fold != "test":
        modes = [m for m in modes if not (pred_out/f"{m}_{fold}.parquet").exists()]
        if not modes:
            return
    pred_out.mkdir(exist_ok=True, parents=True)
    check_space()
    t = time.monotonic()
    train_features = ["titlegap" if fold == "gap" and f == "title" else f for f in features]
    state = None
    train = None
    valid = None
    if fold == "test":
        weight_out.mkdir(exist_ok=True, parents=True)
        transform_path = weight_out/"transform.npz"
        if transform_path.exists():
            state = load_transform(transform_path)
        else:
            train = augment(train_data(), "train", train_features)
            state = prepare(train, compact=modes[0] in COMPACT)
            tmp = transform_path.with_suffix(".partial")
            with tmp.open("wb") as stream:
                np.savez(stream, **state)
            tmp.replace(transform_path)
        missing = any(not (weight_out/f"{mode}-{seed}.pt").exists()
                      for mode in modes for seed in SEEDS)
        if missing:
            if train is None:
                train = augment(train_data(), "train", train_features)
        else:
            train = None
        if train is not None:
            idx = torch.from_numpy(groups(train.search_id)).cuda()
            gain = normalized_gain(train.target.to_numpy(float), group_sizes(train.search_id))
            gain = torch.tensor(gain, dtype=torch.float32, device="cuda")
            init = torch.from_numpy(offset(train)).cuda()
            x = torch.from_numpy(encode(train, state)).cuda().contiguous()
            del train
            gc.collect()
        else:
            idx = gain = init = x = None
    else:
        data = augment(train_data(), "train", train_features)
        if fold in ("gap","delay"):
            day, end = 4, (1 if fold == "gap" else 3)
        else:
            day, end = int(fold), int(fold)
        train = data[data.day < end].reset_index(drop=True)
        valid = data[data.day == day].reset_index(drop=True)
        if not valid[KEYS].equals(reference("4" if fold == "delay" else fold)[KEYS]):
            raise ValueError("Holdout mismatch")
        del data
        state = prepare(train, compact=modes[0] in COMPACT)
        idx = torch.from_numpy(groups(train.search_id)).cuda()
        gain = normalized_gain(train.target.to_numpy(float), group_sizes(train.search_id))
        gain = torch.tensor(gain, dtype=torch.float32, device="cuda")
        init = torch.from_numpy(offset(train)).cuda()
        x = torch.from_numpy(encode(train, state)).cuda().contiguous()
        del train
        gc.collect()
    if valid is None:
        valid = augment(pd.read_parquet(CACHE/"test.parquet"), "test", features)
    valid_idx = torch.from_numpy(groups(valid.search_id)).cuda()
    vinit = torch.from_numpy(offset(valid)).cuda()
    vx = torch.from_numpy(encode(valid, state)).cuda().contiguous()
    metric = None if fold == "test" else SearchMetric(valid)
    keys = valid[KEYS].copy()
    del valid
    print(fold, "encoded", None if x is None else x.shape, vx.shape, round(time.monotonic()-t, 1))
    for mode in modes:
        preds = []
        w = width_of(mode, state)
        for seed in SEEDS:
            check_space()
            weight_path = weight_out/f"{mode}-{seed}.pt" if fold == "test" else None
            if weight_path is not None and weight_path.exists():
                saved = torch.load(weight_path, map_location="cpu", weights_only=True)
                if (saved["name"], saved["seed"], saved["width"]) != (mode, seed, w):
                    raise ValueError("Unexpected network parameters")
                model = network(mode, w)
                model.load_state_dict(saved["state"], strict=True)
                model = model.cuda()
            else:
                model = train_one(mode, seed, x[:, :w], init, idx, gain, epochs)
                if weight_path is not None:
                    tmp = weight_path.with_suffix(".partial")
                    with tmp.open("wb") as stream:
                        torch.save(dict(name=mode, seed=seed, width=w,
                                        state={k: v.cpu() for k, v in model.state_dict().items()}),
                                   stream)
                    tmp.replace(weight_path)
            preds.append(predict(model, vx[:, :w], vinit, valid_idx, mode))
        avg = np.mean(preds, axis=0)
        save_frame(keys.assign(score=avg), pred_out/f"{mode}_{fold}.parquet")
        print(fold, mode, f"{metric(avg):.7f}" if metric else "test", round(time.monotonic()-t, 1),
              "peak GiB", round(torch.cuda.max_memory_allocated()/2**30, 2))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("folds", nargs="+", choices=["2","3","4","gap","test"])
    p.add_argument("--modes", nargs="+", choices=VARIANTS+COMPACT, default=VARIANTS)
    p.add_argument("--extra", nargs="+", default=[])
    p.add_argument("--prefix", default="")
    p.add_argument("--epochs", type=int, default=6)
    args = p.parse_args()
    if len({m in COMPACT for m in args.modes}) != 1:
        p.error("Use a separate run for compact models")
    if (args.extra or args.epochs != 6 or args.modes[0] in COMPACT) and not args.prefix:
        p.error("Use a new prefix for alternative training settings")
    check_gpu()
    for fold in args.folds:
        fit(fold, args.modes, FEATURES+args.extra, args.prefix, args.epochs)
