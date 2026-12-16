"""Fit offline adjustments for same-day matches using earlier, fully labelled days."""
import argparse
import gc
import time

import lightgbm as lgb
import numpy as np
import pandas as pd
from catboost import CatBoostRanker, Pool

from src.band import reflect
from src.checkpoint import check_space, save_frame
from src.features import CACHE, KEYS
from src.impressions import name
from src.metrics import SearchMetric, group_sizes
from src.models import normalized_gain
from src.paths import WEIGHTS
from src.rank_average import contact_metric
from src.selection import ROOT, basic, frame

METHODS = ("list", "binary", "soft", "cat")
SEEDS = (42, 123, 731)
OUT = ROOT/"batch"
MODELS = WEIGHTS/"batch"
TEMP = .60


def data_for(days, parts=1, seed=0):
    block = pd.concat([pd.read_parquet(name(day,parts,seed)) for day in days],ignore_index=True)
    block["next_fraction"] = block.next_fraction.astype("float32")
    return block


def base(day):
    f = frame(str(day))
    cat, net = basic(f, str(day))
    return f[KEYS+["target"]].assign(base=.75*cat+.25*net)


def attach(f, features, train=False):
    a = f.merge(features, how="left", on=KEYS, sort=False, validate="1:1")
    if not a[KEYS].equals(f[KEYS]):
        raise ValueError("Unaligned repeat features")
    if train:
        a = a[a.known.notna().groupby(a.search_id,sort=False).transform("any")].reset_index(drop=True)
    return a


def train_inputs(days, block, all_rows):
    if all_rows:
        cols = KEYS+["day","pctr","target"]
        h = pd.read_parquet(CACHE/"train.parquet", columns=cols, filters=[("day","in",days)])
        p = pd.Series(reflect(h.pctr), index=h.index)
        prior = (p+.01)/(p.groupby(h.search_id,sort=False).transform("mean")+.01)
        h["base"] = np.log(prior.clip(.15,5))
        h = h[KEYS+["target","base"]]
    else:
        h = pd.concat([base(d) for d in days],ignore_index=True)
    return attach(h,block,train=True)


def soft_gradient(raw, dataset):
    y = dataset.get_label()
    sizes = dataset.get_group()
    start = np.cumsum(sizes)-sizes
    v = np.exp(np.clip(raw,-20,20))
    prob = v/np.repeat(np.add.reduceat(v,start),sizes)
    w = np.repeat(np.add.reduceat(y,start),sizes)
    return prob*w-y, np.maximum(prob*(1-prob)*w,1.e-6)


def fit_one(train, fields, method, seed):
    sizes = group_sizes(train.search_id)
    if method == "binary":
        label = train.target.gt(0).to_numpy(float)
        init = train.base.to_numpy(float)-4.0
    else:
        label = normalized_gain(train.target.to_numpy(float), sizes)
        init = TEMP*train.base.to_numpy(float)
    if method == "cat":
        pool = Pool(train[fields],label=label,baseline=init,group_id=np.repeat(np.arange(len(sizes)),sizes),
                    thread_count=4)
        model = CatBoostRanker(loss_function="QuerySoftMax",depth=5,iterations=210,learning_rate=.06,
                               l2_leaf_reg=4,random_seed=seed,border_count=96,thread_count=5,
                               allow_writing_files=False,verbose=False)
        model.fit(pool)
        return model
    objective = {"list":soft_gradient, "soft":"cross_entropy", "binary":"binary"}[method]
    if method == "soft":
        init = init-np.repeat(np.log(np.add.reduceat(np.exp(init),np.cumsum(sizes)-sizes)),sizes)
    ds = lgb.Dataset(train[fields],label=label,init_score=init,
                     group=sizes if method == "list" else None)
    params = dict(objective=objective, metric="None",force_col_wise=True,verbosity=-1,seed=seed,
                  num_threads=5,max_bin=96,learning_rate=.07,lambda_l2=2.5,num_leaves=12,
                  feature_fraction=.73,min_data_in_leaf=70,bagging_fraction=.9,bagging_freq=1)
    return lgb.train(params,ds,num_boost_round=100)


def predict(model, data, method):
    fields = model.feature_names_ if method == "cat" else model.feature_name()
    matched = data.known.notna().to_numpy()
    idx = np.flatnonzero(matched)
    # A single all-missing reference row anchors the shift to zero on every unmatched row.
    x = data.loc[matched,fields]
    x = pd.concat([x,pd.DataFrame(np.nan,index=[-1],columns=fields)],ignore_index=True)
    if method == "cat":
        pred = model.predict(x,thread_count=4)
    else:
        pred = model.predict(x,raw_score=True,num_threads=4)
    delta = np.zeros(len(data),dtype=float)
    delta[idx] = (pred[:-1]-pred[-1])/TEMP
    if not np.isfinite(delta).all():
        raise ValueError("Nonfinite repeat scores")
    return delta


def fit(days, methods, folder):
    folder.mkdir(exist_ok=True,parents=True)
    features = None
    fields = None
    for all_rows in [False,True]:
        selected = [m for m in methods if (m=="binary")==all_rows]
        if not selected:
            continue
        missing = any(not (folder/f"{method}_{seed}.model").exists()
                      for method in selected for seed in SEEDS)
        if not missing:
            print("batch models already present", days, all_rows)
            continue
        if features is None:
            features = data_for(days)
            fields = list(features.columns.difference(KEYS))
        train = train_inputs(days, features, all_rows)
        print("fit",days,len(train),len(fields))
        for method in selected:
            for seed in SEEDS:
                path = folder/f"{method}_{seed}.model"
                if path.exists():
                    continue
                check_space()
                t = time.monotonic()
                model = fit_one(train,fields,method,seed)
                temp = path.with_suffix(".partial")
                model.save_model(str(temp))
                temp.replace(path)
                print(method,seed,"seconds",round(time.monotonic()-t,1))
        del train
        gc.collect()


def estimate(data, methods, folder=MODELS):
    output = {}
    for method in methods:
        scores = []
        for seed in SEEDS:
            path = folder/f"{method}_{seed}.model"
            if method == "cat":
                model = CatBoostRanker()
                model.load_model(str(path))
            else:
                model = lgb.Booster(model_file=str(path))
            scores.append(predict(model,data,method))
        output[method] = np.mean(scores,axis=0)
    return pd.DataFrame(output)


def run(test, methods, seeds):
    folder = MODELS if test else MODELS/"validation"
    cache = OUT/("final" if test else "validation")
    fit([3,4] if test else [3], methods, folder)
    if test:
        f = frame("test")
    else:
        f = base(4)
        metric, contact = SearchMetric(f), contact_metric(f)
        print("baseline",metric(f.base), contact(f.base))
    for seed in seeds:
        days = range(8,13) if test else [4]
        parts = 1 if test or seed == -1 else 3
        data = attach(f, data_for(days,parts,max(seed,0)))
        scores = estimate(data,methods,folder)
        save_frame(pd.concat([f[KEYS],scores],axis=1),cache/f"delta_{seed}.parquet")
        del data
        if test:
            print("test",scores.describe().round(3))
            return
        scores["blend"] = scores.mean(axis=1)
        for key in scores:
            vals = [round(float(metric(f.base+w*scores[key])),7) for w in (.6,.85,1.,1.25)]
            print(seed,key, vals,"contact",round(float(contact(f.base+scores[key])),6))
        gc.collect()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--test",action="store_true")
    p.add_argument("--methods",choices=METHODS,nargs="+",default=METHODS)
    p.add_argument("--seeds",type=int,nargs="+",default=[0,123,731,2026,-1])
    args = p.parse_args()
    run(args.test,args.methods,[0] if args.test else args.seeds)
