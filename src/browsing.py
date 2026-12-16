"""Offline context from changes in search terms and page prices within a day."""
import argparse
from functools import lru_cache
import re

import numpy as np
import pandas as pd

from src.checkpoint import WORK, save_frame
from src.features import KEYS

OUT = WORK/"dec14"/"browse"
GROUP = ["user_views_7d","category","user_logcat_views_7d","user_logcat_median_view_price_7d","bucket"]
TIME = "user_logcat_hours_since_view"


@lru_cache(maxsize=90000)
def terms(text):
    return frozenset(t[:5] for t in re.findall(r"[а-яa-z]+|\d+",text.lower().replace("ё","е")) if len(t)>1 or t.isdigit())


def context(df, parts, seed=0):
    d = df[df[TIME].notna() & df.user_logcat_median_view_price_7d.notna()].copy()
    if seed:
        codes = pd.factorize(df.search_id)[0]
        d["bucket"] = np.random.default_rng(seed).integers(parts,size=codes.max()+1)[codes[d.index]]
    else:
        d["bucket"] = pd.util.hash_pandas_object(d.search_id,index=False).to_numpy() % parts
    d["cnt"] = d.groupby(GROUP+["search_id"],sort=False).price.transform("size")
    reps = d.sort_values("cnt",ascending=False,kind="stable").drop_duplicates("search_id")
    reps = reps[reps.duplicated(GROUP,keep=False)].sort_values(TIME,kind="stable")
    d = df[df.search_id.isin(reps.search_id)].copy()
    d["cost"] = np.log1p(d.price)
    d["age"] = np.log1p(d.item_age_days)
    d["top"] = d.cost.where(d.groupby("search_id",sort=False).pctr.rank(ascending=False)<=6)
    stats = d.groupby("search_id",sort=False).agg(
        median=("cost","median"),lo=("cost","min"), hi=("cost","max"), sigma=("cost","std"),
        age=("age","median"), best=("top","median"), rows=("cost","size"))
    r = reps.set_index("search_id")[GROUP+[TIME,"query"]].join(stats)
    groups = r.groupby(GROUP,sort=False)
    extra = {}
    for key in ["median","age","best"]:
        extra[key+"_others"] = (groups[key].transform("sum")-r[key])/(groups[key].transform("size")-1)
    extra["pages"] = groups["rows"].transform("size")
    extra["page_index"] = groups.cumcount()
    extra["distinct"] = groups["query"].transform("nunique")
    for direction,j in [("after",-1),("before",1)]:
        other = groups.shift(j)
        for key in ["median","lo","hi","age","best","rows"]:
            extra[direction+"_"+key] = other[key]
        extra[direction+"_dt"] = (other[TIME]-r[TIME]).abs()*3600
        extra[direction+"_same"] = r["query"].eq(other["query"])
    rivals = pd.DataFrame(extra).join(stats)
    rows = d[["search_id","cost","age"]].join(rivals.rename(columns={"age":"age_base"}),on="search_id")
    feats = {"pages":rows.pages,"page_index":rows.page_index,"distinct":rows.distinct,
             "other_cost":rows.cost-rows.median_others,"other_distance":(rows.cost-rows.median_others).abs(),
             "other_age":rows.age-rows.age_others,"other_best":rows.cost-rows.best_others}
    for st in ("after","before"):
        y = rows[st+"_median"]
        feats[st+"_dt"] = rows[st+"_dt"]
        feats[st+"_same"] = rows[st+"_same"]
        feats[st+"_rows"] = rows[st+"_rows"]
        feats[st+"_step"] = y-rows["median"]
        feats[st+"_cost"] = rows.cost-y
        feats[st+"_price_distance"] = (rows.cost-y).abs()
        feats[st+"_best"] = rows.cost-rows[st+"_best"]
        feats[st+"_age"] = rows.age-rows[st+"_age"]
        feats[st+"_asc"] = rows[st+"_lo"]-rows.hi
        feats[st+"_desc"] = rows.lo-rows[st+"_hi"]
    # Focus on query refinements. A term already in the current query is no new evidence.
    refs = {}
    for _,g in r[r.index.isin(rivals.index[rivals.distinct.gt(1)])].groupby(GROUP,sort=False):
        tokens = [terms(t) for t in g["query"]]
        for j,s in enumerate(g.index):
            cur = tokens[j]
            prev = [v for v in reversed(tokens[:j]) if v != cur]
            nxt = [v for v in tokens[j+1:] if v != cur]
            refs[s] = tuple((v-cur) for v in (prev[0] if prev else set(), nxt[0] if nxt else set(),
                                             set().union(*prev), set().union(*nxt)))
    text = np.zeros((len(d),8),dtype=np.float32)
    for i,(sid,title) in enumerate(zip(d.search_id, d.title)):
        if sid not in refs:
            continue
        t = terms(title)
        for j,v in enumerate(refs[sid]):
            if v:
                text[i,2*j] = len(t&v)
                text[i,2*j+1] = len(t&v)/len(v)
    for j in range(8):
        feats["refine"+str(j)] = text[:,j]
    result = pd.DataFrame(feats,index=d.index).astype("float32")
    return pd.concat([d[KEYS], result],axis=1).reset_index(drop=True)


def path(day,parts,seed=0):
    return OUT/f"{day}_{parts}_{seed}.parquet"


def build(split, days, parts, seeds):
    names = KEYS+GROUP[:-1]+[TIME,"day","item_age_days","pctr","price","query","title"]
    df = pd.read_csv(f"dataset/{split}.csv",usecols=names,dtype={k:"string" for k in KEYS})
    df[["query","title"]] = df[["query","title"]].fillna("")
    for day in days:
        data = df[df.day.eq(day)].reset_index(drop=True)
        for size in parts:
            for seed in seeds if size>1 else [0]:
                dest = path(day,size,seed)
                if dest.exists():
                    continue
                out = context(data,size,seed)
                save_frame(out,dest)
                print(day,size,seed,len(out),out.search_id.nunique(),int(out.refine2.sum()))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("split",choices=["train","test"])
    p.add_argument("--days",type=int,nargs="+",required=True)
    p.add_argument("--parts",type=int,nargs="+",default=[1])
    p.add_argument("--seeds",type=int,nargs="+",default=[0])
    args = p.parse_args()
    build(args.split,args.days,args.parts,args.seeds)
