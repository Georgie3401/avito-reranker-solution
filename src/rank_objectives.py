"""Chronological model comparison using the same title features for each objective."""
import argparse
import gc
import time

import lightgbm as lgb
import numpy as np
import pandas as pd

from src.batch_rank import soft_gradient
from src.checkpoint import check_space, save_frame
from src.features import CACHE, KEYS
from src.metrics import SearchMetric, group_sizes
from src.models import columns, normalized_gain, standardize, train_data
from src.paths import WEIGHTS
from src.rerank import augment
from src.selection import ROOT, frame

OUT = ROOT/"objectives"
MODELS = WEIGHTS/"lightgbm"
SEEDS = (42,123)
FEATURES = ["lexical","market","qwen8","bge","band","title"]
LOSSES = {"soft":"cross_entropy","mse":"regression","xendcg":"rank_xendcg",
          "xendcg2":"rank_xendcg","list":soft_gradient}


def fit(train, train_columns, method, seed):
    sizes = group_sizes(train.search_id)
    y = train.target.to_numpy(float)
    if method=="xendcg2":
        y = y.clip(max=2)
    if not method.startswith("xendcg"):
        y = normalized_gain(y,sizes)
    ds = lgb.Dataset(train[train_columns], label=y,
                     group=sizes if method.startswith("xendcg") or method=="list" else None)
    params = dict(objective=LOSSES[method],metric="None",num_threads=6,verbosity=-1,seed=seed,
                  max_bin=80,feature_fraction=.76,num_leaves=22,learning_rate=.052,lambda_l2=4,
                  min_data_in_leaf=140,force_col_wise=True)
    return lgb.train(params,ds,num_boost_round=230)


def evaluate(fold, methods):
    check_space()
    t = time.monotonic()
    data = augment(train_data(), "train", FEATURES)
    cols = columns(data,"cat")
    if fold == "test":
        train = data
        val = None
    else:
        first, day = (3,4) if fold == "delay" else (int(fold),int(fold))
        train = data[data.day<first]
        val = data[data.day==day].reset_index(drop=True)
        if not frame(str(day))[KEYS].equals(val[KEYS]):
            raise ValueError("Check holdout")
        metric = SearchMetric(val)
    del data
    models = {}
    out = None
    OUT.mkdir(exist_ok=True,parents=True)
    MODELS.mkdir(exist_ok=True,parents=True)
    for method in methods:
        models[method] = []
        for seed in SEEDS:
            check_space()
            path = MODELS/f"{method}_{seed}.model"
            if fold=="test" and path.exists():
                model = lgb.Booster(model_file=str(path))
            else:
                model = fit(train,cols,method,seed)
                if fold=="test":
                    tmp = path.with_suffix(".partial")
                    model.save_model(str(tmp))
                    tmp.replace(path)
            models[method].append(model)
        if val is not None:
            v = np.mean([model.predict(val[cols],num_threads=6) for model in models[method]],axis=0)
            if out is None:
                out = val[KEYS].copy()
            out[method] = v
            print(fold,method,round(float(metric(v)),7),round(time.monotonic()-t,1))
        else:
            print("trained",method,round(time.monotonic()-t,1))
    del train
    gc.collect()
    if fold=="test":
        val = augment(pd.read_parquet(CACHE/"test.parquet"),"test",FEATURES)
        out = val[KEYS].copy()
        for key,ms in models.items():
            out[key] = np.mean([m.predict(val[cols],num_threads=6) for m in ms],axis=0)
    save_frame(out,OUT/f"{fold}.parquet")


def load(f,fold,methods):
    out = pd.read_parquet(OUT/f"{fold}.parquet")
    if not f[KEYS].equals(out[KEYS]):
        raise ValueError("Objective mismatch")
    ans = []
    for key in methods:
        x = out[key].to_numpy()
        if key in ("soft","mse"):
            x = np.log(np.maximum(x,1e-5))
        ans.append(standardize(f,x))
    return np.mean(ans,axis=0)


if __name__=="__main__":
    p = argparse.ArgumentParser()
    p.add_argument("folds",nargs="+",choices=["2","3","4","test"])
    p.add_argument("--methods",nargs="+",choices=list(LOSSES),default=list(LOSSES))
    args = p.parse_args()
    for fold in args.folds:
        evaluate(fold,args.methods)
        gc.collect()
