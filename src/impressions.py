"""Offline-only same-day search comparisons, using candidate features only."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from src.band import reflect
from src.checkpoint import WORK, save_frame
from src.features import KEYS

OUT = WORK/"dec14"/"links"


def read_rows(split):
    names = {"query":"q", "location_id":"loc", "pctr":"raw", "item_age_days":"age",
             "user_known":"known", "user_views_7d":"views", "user_logcat_views_7d":"cat",
             "user_logcat_hours_since_view":"hours", "user_logcat_median_view_price_7d":"budget",
             "user_item_views_7d":"seen"}
    rows = pd.read_csv(Path("dataset")/f"{split}.csv", usecols=KEYS+["day"]+list(names),
                       dtype={k:"string" for k in KEYS}).rename(columns=names)
    rows["q"] = pd.factorize(rows.q.fillna("").str.lower())[0].astype("int32")
    rows["s"] = pd.factorize(rows.search_id)[0].astype("int32")
    return rows


def edge_rows(frame, parts, seed):
    if frame.day.nunique() != 1:
        raise ValueError("Compare only candidates from a single day")
    d = frame.copy()
    d["ix"] = frame.index
    if seed == 0:
        bucket = pd.util.hash_pandas_object(d.search_id, index=False).to_numpy() % parts
    else:
        rng = np.random.default_rng(seed)
        bucket = rng.integers(parts, size=d.s.max()+1)[d.s]
    d["bucket"] = bucket.astype("int16")
    d["p"] = reflect(d.raw)
    g = d.groupby("s", sort=False).p
    d["rank"] = g.rank(ascending=False)
    d["avg"] = g.transform("mean")
    d["n"] = g.transform("size")
    keys = ["item_id","views","bucket"]
    shared = d[d.duplicated(keys, keep=False) & d.views.notna()].drop(columns=["search_id","day"])
    z = shared.merge(shared, on=keys, suffixes=("", "_next"), sort=False)
    # Retain short matches and flag ambiguous histories instead of hard-dropping them.
    z = z[z.age_next.gt(z.age) & z.s.ne(z.s_next)].copy()
    z["dt"] = (z.age_next-z.age)*86400
    z["clock"] = ((z.hours_next-z.hours)*3600-z.dt).abs()
    z["consistent"] = z.clock.le(2+.016*z.age)
    z["same_hist"] = z["cat"].eq(z.cat_next) & z.budget.eq(z.budget_next)
    z["same_loc"] = z["loc"].eq(z.loc_next)
    z["same_known"] = z.known.eq(z.known_next)
    z["same_q"] = z.q.eq(z.q_next)
    groups = z.groupby(["s","s_next"], sort=False)
    z["time"] = groups.dt.transform("median")
    z["error"] = (z.dt-z.time).abs()
    z = z[z.error.le(6.+.025*z.age) & z.time.le(86400)].copy()
    z["dp"] = z.p_next-z.p
    z["observed"] = z.raw_next-z.raw
    z["jump"] = (z.dp-z.observed).abs()
    z["dl"] = np.log((z.p_next+.0001)/(z.p+.0001))
    z["change"] = z.dp.abs()
    z["static"] = z.observed.eq(0)
    z["dr"] = z["rank"]-z.rank_next
    z["dmean"] = z.avg_next-z.avg
    groups = z.groupby(["s","s_next"], sort=False)
    z["overlap"] = groups.ix.transform("size")
    z["share"] = z.overlap/z.n
    z["share_next"] = z.overlap/z.n_next
    z["jaccard"] = z.overlap/(z.n+z.n_next-z.overlap)
    z["stable"] = groups.static.transform("mean")
    z["sync"] = groups.consistent.transform("mean")
    z["base_move"] = groups.dp.transform("median")
    z["dother"] = (groups.dp.transform("sum")-z.dp)/(z.overlap-1).clip(lower=1)
    z["common"] = groups.change.transform("median")
    z["ctr_rank"] = groups.p.rank(ascending=False, pct=True)
    z["rank_shift"] = z.ctr_rank-groups.p_next.rank(ascending=False, pct=True)
    z["adjusted"] = z.dp-z.base_move
    z["log_adjusted"] = z.dl-groups.dl.transform("median")
    z["mag"] = z.adjusted.abs()
    z["mad"] = groups.mag.transform("median")
    z["outlier"] = z.adjusted/(z.mad+.0001)
    z["part"] = z.adjusted/(groups.mag.transform("sum")+.0001)
    z["raw_part"] = z.dp/(groups.change.transform("sum")+.0001)
    z["peak_gap"] = z.adjusted-groups.adjusted.transform("max")
    z["which"] = groups.dp.rank(ascending=False, method="min")
    z["prominent"] = z.adjusted/np.sqrt(1+z.time/600)
    z["above"] = z.dp.gt(.009)
    z["num_up"] = groups.above.transform("sum")
    z["peer"] = z.dp-z.dother
    z["prior"] = z.known * 2 + z.same_q + z.same_loc + z.same_hist + z.sync
    return z


NEAR = ["time","clock","consistent","same_hist","same_loc","same_known","same_q",
        "dp","observed","jump","dl","change","static","dr","dmean","overlap","share",
        "share_next","jaccard","stable","sync","base_move","dother","common","ctr_rank",
        "rank_shift","adjusted","log_adjusted","mag","mad","outlier","part","raw_part",
        "peak_gap","which","prominent","num_up","peer","prior","p_next","rank_next","avg_next"]


def collapse(z):
    near = z.sort_values(["ix","time","overlap"], ascending=[True,True,False], kind="stable")
    f = near.drop_duplicates("ix").set_index("ix")[NEAR]
    g = near.groupby("ix", sort=False)
    more = g.agg(count=("time","size"), hi=("dp","max"), lo=("dp","min"), mean=("dp","mean"),
                 adj_hi=("adjusted","max"), adj_lo=("adjusted","min"), adj_mean=("adjusted","mean"),
                 log_max=("dl","max"), share_max=("part","max"), best=("prominent","max"),
                 max_overlap=("overlap","max"), max_clock=("sync","max"), last=("time","max"),
                 max_sim=("jaccard","max"), stability=("static","mean"), biggest=("change","max"))
    future = f.join(more).add_prefix("f_")
    past = z.sort_values(["ix_next","time","overlap"], ascending=[True,True,False], kind="stable")
    prev = past.drop_duplicates("ix_next").set_index("ix_next")[
        ["time","dp","dl","adjusted","outlier","overlap","same_q","same_loc","same_known",
         "stable","same_hist","sync","rank_shift","share_next","part","p","prior","static"]]
    prev = prev.join(past.groupby("ix_next").agg(count=("dp","size"), hi=("dp","max"), lo=("dp","min"),
                      avg=("dp","mean"), max_sim=("jaccard","max"), adj_hi=("adjusted","max")))
    return future.join(prev.add_prefix("b_"), how="outer").astype("float32")


def name(day, parts=1, seed=0):
    return OUT/f"{day}_{parts}_{seed}.parquet"


def build(rows, day, parts, seed):
    path = name(day, parts, seed)
    if path.exists():
        return
    frame = rows[rows.day.eq(day)].reset_index(drop=True)
    if frame.empty or frame.duplicated(KEYS).any():
        raise ValueError("Check day and candidate keys")
    links = edge_rows(frame, parts, seed)
    block = collapse(links)
    meta = frame.loc[block.index, KEYS+["views","seen","known"]].copy()
    counts = block.groupby(meta.search_id, sort=False).f_time.transform("count")
    block["next_count"] = counts
    block["next_fraction"] = counts/meta.search_id.map(frame.search_id.value_counts())
    block["next_gap"] = block.f_dp-block.f_dp.groupby(meta.search_id,sort=False).transform("max")
    block["next_max"] = block.f_dp.groupby(meta.search_id,sort=False).transform("max")
    out = pd.concat([meta,block],axis=1).reset_index(drop=True)
    save_frame(out, path)
    hit = out.f_time.notna()
    print(path, len(links), "match", round(hit.sum()/len(frame),4),
          "search", round(out[hit].search_id.nunique()/frame.search_id.nunique(),4),
          "median seconds", round(out.f_time.median(),1), "overlap", out.f_overlap.median())


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("split", choices=["train","test"])
    p.add_argument("--days", nargs="+", type=int)
    p.add_argument("--parts", type=int, default=1)
    p.add_argument("--seeds", nargs="+", type=int, default=[0])
    args = p.parse_args()
    data = read_rows(args.split)
    for day in args.days or sorted(data.day.unique()):
        for seed in args.seeds:
            build(data, day, args.parts, seed)
