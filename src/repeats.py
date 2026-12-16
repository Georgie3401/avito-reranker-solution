"""Contrasts across overlapping candidate lists. The 'batch' block looks ahead."""
import argparse

import numpy as np
import pandas as pd

from src.checkpoint import WORK, check_space, save_frame
from src.features import KEYS


def links(rows, parts):
    """Match within day and a whole-search subsample without any outcome columns."""
    d = rows.copy()
    d["bucket"] = (pd.util.hash_pandas_object(d.search_id, index=False).to_numpy() % parts).astype("int16")
    d["s"] = pd.factorize(d.search_id, sort=False)[0].astype("int32")
    d["ix"] = d.index
    d["q"] = pd.factorize(d["query"].fillna("").str.lower(), sort=False)[0].astype("int32")
    keys = ["day", "bucket", "item_id", "views"]
    fields = ["s", "ix", "q", "age", "hours", "pctr", "category", "location_id", "cat_views", "median"]
    rep = d.loc[d.duplicated(keys, keep=False) & d.views.notna(), keys+fields]
    z = rep.merge(rep, on=keys, suffixes=("", "_other"), sort=False)
    z = z[z.s.ne(z.s_other)].copy()
    z["seconds"] = (z.age_other-z.age)*86400
    z["clock_error"] = ((z.hours_other-z.hours)*3600-z.seconds).abs()
    z["same_history"] = z.cat_views.eq(z.cat_views_other) & z["median"].eq(z.median_other)
    z["same_query"] = z.q.eq(z.q_other)
    z["same_region"] = z.location_id.eq(z.location_id_other)
    z["clock"] = z.same_history & z.clock_error.lt(3.+z.age*.015)
    z["elapsed"] = z.seconds.abs()
    z["dp"] = z.pctr_other-z.pctr
    z["logratio"] = np.log((z.pctr_other+.0001)/(z.pctr+.0001))
    return z.drop(columns=keys[:-1]+["item_id"]).assign(history=z.views.gt(0))


def contrasts(z, direction):
    """Derive shifts only from permitted records before doing any aggregation."""
    if direction == "past":
        # Conservative margin exceeds the precision of the supplied listing ages.
        z = z[z.seconds < -(2.+.015*z.age)].copy()
    elif direction == "future":
        z = z[z.seconds > 0].copy()
    else:
        raise ValueError(direction)
    keys = ["s", "s_other"]
    groups = z.groupby(keys, sort=False)
    z["overlap"] = groups.ix.transform("size")
    z["time"] = groups.elapsed.transform("median")
    z["offset"] = (z.elapsed-z.time).abs()
    z["clock_share"] = groups.clock.transform("mean")
    z["reliable"] = z.history & (z.clock | z.clock_share.gt(.3))
    keep = z.reliable | (z.history & z.overlap.ge(2)) | (
        z.same_region & z.overlap.ge(3) & z.time.lt(3600))
    z = z[keep & z.time.le(86400) & z.offset.lt(15.+.03*z.age)].copy()
    groups = z.groupby(keys, sort=False)
    for name in ("dp", "logratio"):
        diff = z[name]-groups[name].transform("median")
        z[name+"_res"] = diff
        z[name+"_mag"] = diff.abs()
        denom = groups[name+"_mag"].transform("sum")
        z[name+"_share"] = diff/(denom+.00001)
        z[name+"_strength"] = diff.abs()/(denom+.00001)
        z[name+"_z"] = diff/(groups[name+"_mag"].transform("median")+.0001)
    z["pctr_move"] = groups.dp.transform("median")
    z["pctr_scale"] = groups.dp_mag.transform("median")
    z["move_rank"] = groups.dp_mag.rank(ascending=False, method="min")
    z["no_change"] = z.dp.eq(0)
    z["stable"] = groups.no_change.transform("mean")
    z["extreme"] = z.dp_mag-groups.dp_mag.transform("max")
    z["power"] = z.dp_mag/np.sqrt(1+z.time/60)
    return z


def summarize(links_table, direction):
    z = contrasts(links_table, direction)
    # Closest matching list and largest observed disturbance can differ.
    columns = ["time", "overlap", "pctr_other", "dp", "logratio", "pctr_move", "pctr_scale",
               "same_query", "same_region", "same_history", "reliable", "clock_share",
               "move_rank", "stable", "extreme", "power"]
    columns += [name+"_"+t for name in ["dp","logratio"] for t in ["res","mag","share","strength","z"]]
    near = z.sort_values(["ix", "time", "overlap"], ascending=[True, True, False], kind="stable")
    near = near.drop_duplicates("ix").set_index("ix")[columns]
    by_item = z.groupby("ix", sort=False)
    summary = by_item.agg(count=("s_other","size"), strongest=("dp_mag","max"), avg=("dp_res","mean"),
                          peak=("dp_strength","max"), log_peak=("logratio_strength","max"),
                          low=("dp_res","min"), high=("dp_res","max"), most=("overlap","max"))
    return near.join(summary).astype("float32").add_prefix(direction+"_")


def load(split):
    cols = KEYS+["query","day","category","location_id","item_age_days","pctr","user_views_7d",
                 "user_logcat_views_7d","user_logcat_hours_since_view","user_logcat_median_view_price_7d"]
    d = pd.read_csv(f"dataset/{split}.csv", usecols=cols, dtype={k:"string" for k in KEYS})
    d = d.rename(columns={"user_views_7d":"views","user_logcat_views_7d":"cat_views",
                          "user_logcat_median_view_price_7d":"median", "item_age_days":"age",
                          "user_logcat_hours_since_view":"hours"})
    return d


def build(split, parts, audit=False):
    d = load(split)
    target = pd.read_parquet(WORK/f"{split}_map.parquet", columns=KEYS)
    if d.duplicated(KEYS).any() or not d.index.is_unique:
        raise ValueError("Nonunique input")
    resolved = target.merge(d[KEYS].assign(ix=d.index), on=KEYS, sort=False, validate="1:1")
    if not resolved[KEYS].equals(target):
        raise ValueError("Candidate mapping mismatch")
    chunks = {"past":[], "future":[]}
    for day, rows in d.groupby("day", sort=True):
        check_space()
        table = links(rows, parts)
        for key in chunks:
            if audit and key == "past":
                continue
            feat = summarize(table, key)
            if audit:
                print(split, day, parts, "all candidates", round(len(feat)/len(rows), 4),
                      "linked searches", round(rows.loc[feat.index, "search_id"].nunique()/rows.search_id.nunique(), 4),
                      "time", round(feat.future_time.median(), 1), "stable", round(feat.future_stable.mean(), 4),
                      "overlap", feat.future_overlap.median(), "pctr std", round(feat.future_dp_res.std(), 5))
                continue
            chunks[key].append(feat)
            touched = rows.loc[feat.index, "search_id"].nunique()
            print(split, day, parts, key, len(feat), "rows", touched, "of", rows.search_id.nunique())
        del table
    if audit:
        return
    for key, items in chunks.items():
        check_space()
        features = pd.concat(items, verify_integrity=True).reindex(resolved.ix).reset_index(drop=True)
        suffix = f"{key}{parts}"
        output = pd.concat([target, features], axis=1)
        save_frame(output, WORK/f"{split}_{suffix}.parquet")
        print(suffix, output.shape, "nonmissing", output[key+"_time"].notna().mean())


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("split", choices=["train", "test"])
    p.add_argument("--parts", type=int, default=3)
    p.add_argument("--audit", action="store_true")
    args = p.parse_args()
    if args.parts < 1 or (args.split == "test" and args.parts != 1):
        p.error("Use positive parts for validation and one part for test")
    build(args.split, args.parts, args.audit)
