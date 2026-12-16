"""Small neural ranker with per-search pooling and an IDCG-weighted listwise loss."""
import argparse

import numpy as np
import pandas as pd
import torch
from torch import nn

from src.checkpoint import WORK, check_space, save_frame
from src.features import CACHE, KEYS
from src.gpu import check_gpu, training_memory
from src.metrics import group_sizes
from src.models import columns, normalized_gain, train_data
from src.rerank import augment, reference

SEEDS = (42, 123, 731, 2026)


def transform(train, valid, category_mode=None):
    # Approximate training percentiles compress long tails. Encode missingness separately.
    cols = columns(train, "cat")
    blocks = []
    for col in cols:
        values = train[col].to_numpy(dtype=np.float32)
        present = values[np.isfinite(values)]
        if len(present) == 0:
            continue
        vector = np.concatenate([values, valid[col].to_numpy(dtype=np.float32)])
        missing = ~np.isfinite(vector)
        if len(present) < len(values):
            blocks.append(missing.astype(np.float32))
        if present.min() == present.max():
            continue
        knots = np.quantile(present, np.linspace(0, 1, 101)).astype(np.float32)
        rank = (np.searchsorted(knots, vector, side="left") +
                np.searchsorted(knots, vector, side="right")) / len(knots) - 1
        rank[missing] = 0
        blocks.append(rank.astype(np.float32))
    if category_mode:
        counts = train.groupby("category", sort=False).search_id.nunique()
        common = counts[counts >= 150].index
        categories = np.concatenate([train.category, valid.category])
        for cat in common:
            blocks.append((categories == cat).astype(np.float32))
        if category_mode == "local":
            # Only earlier impressions determine a category's price, age and score distribution.
            for col in ["price", "item_age_days", "pctr", "user_price_distance",
                        "qwen", "bge", "title_len", "lemma_recall"]:
                v = np.concatenate([train[col], valid[col]])
                local = np.zeros(len(v), dtype=np.float32)
                for cat in common:
                    sel = (categories == cat) & np.isfinite(v)
                    ref = v[:len(train)][sel[:len(train)]]
                    if len(ref) < 100:
                        continue
                    knots = np.quantile(ref, np.linspace(0, 1, 101))
                    local[sel] = (np.searchsorted(knots, v[sel], side="left") +
                                  np.searchsorted(knots, v[sel], side="right")) / len(knots)-1
                blocks.append(local)
    return np.ascontiguousarray(np.stack(blocks, axis=1))


def groups(ids):
    sizes = group_sizes(ids)
    starts = np.cumsum(sizes)-sizes
    positions = np.arange(sizes.max())
    return np.where(positions < sizes[:, None], starts[:, None]+positions, -1)


class ListNet(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.encode = nn.Sequential(nn.Linear(width, 96), nn.SiLU(),
                                    nn.Linear(96, 64), nn.SiLU())
        self.score = nn.Sequential(nn.Linear(128, 48), nn.SiLU(), nn.Dropout(.15),
                                   nn.Linear(48, 1))

    def forward(self, x, mask):
        hidden = self.encode(x)
        mean = (hidden*mask[..., None]).sum(1, keepdim=True)/mask.sum(1)[:, None, None]
        scores = self.score(torch.cat([hidden, hidden-mean], dim=-1)).squeeze(-1)
        return scores.masked_fill(~mask, -1e9)


class PiecewiseNet(ListNet):
    """Interpolate numerical inputs between five fixed percentile knots."""
    def __init__(self, width):
        super().__init__(width*5)
        self.register_buffer("knots", torch.linspace(-1., 1., 5))

    def expand(self, x):
        weights = (1.-2.*(x[..., None]-self.knots).abs()).clamp_min(0.)
        return weights.flatten(-2)

    def forward(self, x, mask):
        return super().forward(self.expand(x), mask)


class AttentionNet(ListNet):
    """Learn a different comparison set per candidate, independent of input order."""
    def __init__(self, width):
        super().__init__(width)
        self.attention = nn.MultiheadAttention(64, 4, batch_first=True)
        self.norm = nn.LayerNorm(64)

    def forward(self, x, mask):
        hidden = self.encode(x)
        q = self.norm(hidden)
        context, _ = self.attention(q, q, hidden, key_padding_mask=~mask, need_weights=False)
        scores = self.score(torch.cat([hidden, hidden-context], dim=-1)).squeeze(-1)
        return scores.masked_fill(~mask, -1e9)


def buyer_features(frame):
    """Compare price and relevance with alternatives close to the buyer's budget."""
    ids = frame.search_id
    gap = frame.price_vs_user_logcat_median_7d
    near = gap.abs().lt(.35)
    sem = (frame.qwen_pct + frame.bge_pct) * .5
    rank = frame.pctr_percentile
    age = frame.user_logcat_hours_since_view
    strength = frame.user_logcat_views_7d.clip(upper=20)/(1+age/48)
    log_price = np.log(frame.price.where(frame.price > 0))
    center = log_price.where(sem <= .25).groupby(ids, sort=False).transform("median")
    spread = log_price.groupby(ids, sort=False).transform("std").clip(lower=.1)
    adjustment = (center-log_price+gap).clip(-1.5, 1.5)
    preferred = (log_price-center)+adjustment*strength/(strength+4)
    out = {
        "budget_support": strength,
        "premium": adjustment/spread,
        "preferred_gap": preferred/spread,
        "preferred_distance": preferred.abs()/spread,
        "preferred_rank": preferred.abs().groupby(ids, sort=False).rank(pct=True),
        "near_fraction": near.groupby(ids, sort=False).transform("mean"),
        "within_budget_ctr": rank-rank.where(near).groupby(ids, sort=False).transform("min"),
        "within_budget_sem": sem-sem.where(near).groupby(ids, sort=False).transform("min"),
        "budget_sem": sem+gap.abs().clip(upper=3)/4,
        "budget_ctr": rank+gap.abs().clip(upper=3)/4,
        "view_share": frame.user_item_views_7d/frame.user_logcat_views_7d.clip(lower=1),
        "latest_item": frame.user_item_hours_since_view.eq(age),
        "category_gap": frame.user_logcat_view_share_7d.groupby(ids, sort=False).transform("max")
                        -frame.user_logcat_view_share_7d,
    }
    return pd.concat([frame, pd.DataFrame(out).astype("float32")], axis=1)


def ranking_loss(logits, gain, mask, objective):
    """gain contains linear target/IDCG. Ignore padding in every term."""
    ce = -(logits.log_softmax(1)*gain*mask).sum(1)
    if objective == "softmax":
        return ce.mean()
    if objective == "conditional":
        # Compare each action to the candidates with strictly lower gain.
        weaker = (gain[:, None, :] < gain[:, :, None]) & mask[:, None, :]
        diffs = logits[:, None, :]-logits[:, :, None]
        penalties = diffs.masked_fill(~weaker, -torch.inf)
        penalties = torch.cat([penalties, torch.zeros_like(gain[..., None])], dim=2)
        return (penalties.logsumexp(2)*gain*mask).sum(1).mean()
    if objective != "swap":
        raise ValueError(objective)
    # Stop gradients through rank, then weight each preference by the NDCG
    # change of swapping its two positions under the current model.
    with torch.no_grad():
        ranks = logits.argsort(dim=1, descending=True, stable=True).argsort(dim=1)
        discount = (ranks < 10) / torch.log2(2.+ranks)
        diff = (gain[:, :, None]-gain[:, None, :]).clamp_min(0)
        weight = diff * (discount[:, :, None]-discount[:, None, :]).abs()
        weight *= mask[:, :, None] & mask[:, None, :]
    pair = nn.functional.softplus(logits[:, None, :]-logits[:, :, None])
    weighted = (pair*weight).sum((1, 2))/weight.sum((1, 2)).clamp_min(1e-6)
    return (.5*ce + weighted).mean()


def fit_seed(x, y, idx, seed, architecture, epochs=6, objective="softmax"):
    """Train one seeded model on pre-encoded rows (used by fit() and PairNet recovery)."""
    torch.manual_seed(seed)
    model = architecture(x.shape[1]).cuda()
    optimizer = torch.optim.AdamW(model.parameters(), lr=.002)
    for epoch in range(epochs):
        check_space()
        model.train()
        if epoch == epochs*2//3:
            optimizer.param_groups[0]["lr"] = .0006
        shuffle = torch.randperm(len(idx), device="cuda")
        for block in idx[shuffle].split(128):
            mask = block >= 0
            rows = block.clamp_min(0)
            logits = model(x[rows], mask)
            loss = ranking_loss(logits, y[rows], mask, objective)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.)
            optimizer.step()
    training_memory(model.parameters())
    return model


def fit(train, valid, seeds, architecture=ListNet, contact_weight=1., epochs=6, objective="softmax",
        category_mode=None):
    check_gpu()
    x = torch.from_numpy(transform(train, valid, category_mode)).cuda()
    y = torch.tensor(normalized_gain(train.target.to_numpy(dtype=float), group_sizes(train.search_id)),
                     device="cuda", dtype=torch.float32)
    if contact_weight != 1.:
        y[torch.tensor(train.target.to_numpy() == 3, device="cuda")] *= contact_weight
    train_idx = torch.from_numpy(groups(train.search_id)).cuda()
    valid_idx = torch.from_numpy(groups(valid.search_id)).cuda()
    predictions = []
    for seed in seeds:
        check_space()
        torch.manual_seed(seed)
        model = architecture(x.shape[1]).cuda()
        optimizer = torch.optim.AdamW(model.parameters(), lr=.002)
        for epoch in range(epochs):
            check_space()
            model.train()
            if epoch == epochs*2//3:
                optimizer.param_groups[0]["lr"] = .0006
            shuffle = torch.randperm(len(train_idx), device="cuda")
            for idx in train_idx[shuffle].split(128):
                mask = idx >= 0
                rows = idx.clamp_min(0)
                logits = model(x[rows], mask)
                loss = ranking_loss(logits, y[rows], mask, objective)
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 1.)
                optimizer.step()
        training_memory(model.parameters())
        model.eval()
        with torch.no_grad():
            batches = []
            for idx in valid_idx.split(256):
                mask = idx >= 0
                batches.append(model(x[len(train)+idx.clamp_min(0)], mask)[mask])
            result = torch.cat(batches).cpu().numpy()
            if not np.isfinite(result).all():
                raise ValueError("Nonfinite predictions")
            predictions.append(result)
            print("seed", seed, "finished")
    return np.mean(predictions, axis=0)


def run(folds, variant="listnet", *, seeds=SEEDS):
    features = ["lexical", "market", "qwen", "bge"]
    if variant in ("constraints", "latent", "nohistory", "neighbors", "value", "qwen4net", "qwen8net"):
        features.append(variant.removesuffix("net"))
    data = augment(train_data(), "train", features)
    if variant == "buyer":
        data = buyer_features(data)
    for fold in folds:
        root = WORK if seeds == SEEDS else WORK/"replication"/"_".join(map(str, seeds))
        path = root/variant/f"{fold}.parquet"
        if path.exists():
            continue
        if fold == "test":
            train = data
            valid = augment(pd.read_parquet(CACHE/"test.parquet"), "test", features)
            if variant == "buyer":
                valid = buyer_features(valid)
        else:
            day, end = (4, 1) if fold == "gap" else (int(fold), int(fold))
            current = (augment(train_data(), "train", features, gap=True)
                       if fold == "gap" and variant == "value" else data)
            train = current[current.day < end]
            valid = current[current.day == day].reset_index(drop=True)
            del current
            if not valid[KEYS].equals(reference(fold)[KEYS]):
                raise ValueError("Mismatched fold")
        architecture = {"attention": AttentionNet, "piecewise": PiecewiseNet}.get(variant, ListNet)
        scores = fit(train, valid, seeds, architecture,
                     2. if variant == "contact" else 1., {"early": 3, "late": 12}.get(variant, 6),
                     variant if variant in ("conditional", "swap") else "softmax",
                     variant if variant in ("onehot", "local") else None)
        save_frame(valid[KEYS].assign(score=scores), path)
        print("Finished", variant, fold)
        del train, valid


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("folds", nargs="+", choices=["2", "3", "4", "gap", "test"])
    parser.add_argument("--variants", nargs="+", choices=["listnet", "nohistory", "attention",
                                                         "buyer", "contact", "constraints",
                                                         "early", "late", "latent", "conditional", "swap",
                                                         "onehot", "local", "neighbors", "value", "piecewise",
                                                         "qwen4net", "qwen8net"],
                        default=["listnet"])
    args = parser.parse_args()
    for variant in args.variants:
        run(args.folds, variant)
