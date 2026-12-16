"""Measure additive context from related pages beyond same-item comparisons."""
import argparse

import lightgbm as lgb
import numpy as np
import pandas as pd

from src.batch_rank import OUT as BATCH, attach, base, fit_one
from src.browsing import OUT, path
from src.checkpoint import save_frame
from src.features import KEYS
from src.metrics import SearchMetric
from src.paths import WEIGHTS
from src.repeat_fit import base_frame
from src.selection import frame

MODELS = WEIGHTS/"page"


def joined(days, parts, seed, test=False):
    f = frame("test") if test else pd.concat([base_frame(1) if day==1 else base(day)
                                             for day in days],ignore_index=True)
    b = pd.concat([pd.read_parquet(path(day, parts,seed)) for day in days],ignore_index=True)
    a = attach(f,b)
    return a, list(b.columns.difference(KEYS))


def adjust(a, cols, model):
    matched = a.pages.notna()
    pred = np.zeros(len(a))
    pred[matched] = model.predict(a.loc[matched,cols],raw_score=True,num_threads=4)/.60
    return pred


def term_predictions(valid, folder=MODELS):
    results = valid[KEYS].copy()
    for parts in [1,3]:
        scores = []
        for seed in (42,123):
            model = lgb.Booster(model_file=str(folder/f"page_terms_{parts}_{seed}.model"))
            scores.append(adjust(valid,model.feature_name(),model))
        results["terms"+str(parts)] = np.mean(scores,axis=0)
    return results


def run(test=False):
    for day in (["test"] if test else [2,3,4]):
        days = range(1,5 if test else day)
        valid,cols = joined(range(8,13) if test else [day],1 if test else 3,0,test)
        delta = 0.
        if day==4:
            z = pd.read_parquet(BATCH/"validation"/"delta_0.parquet")
            if not valid[KEYS].equals(z[KEYS]):
                raise ValueError("Invalid order")
            delta = z[["list","soft","binary","cat"]].mean(axis=1)*1.15
        if not test:
            m = SearchMetric(valid)
            old = valid.base+delta
            print(day,"baseline",m(old))
        output = valid[KEYS].copy()
        for parts in [1,3]:
            selected_tags = ("terms",) if test else ("terms","all")
            loaded = {}
            if test:
                for tag in selected_tags:
                    selected = [k for k in cols if k.startswith("refine")]
                    paths = [MODELS/f"page_{tag}_{parts}_{seed}.model" for seed in (42, 123)]
                    if all(p.exists() for p in paths):
                        loaded[tag] = [lgb.Booster(model_file=str(p)) for p in paths]
            if loaded and all(tag in loaded for tag in selected_tags):
                a = None
            else:
                a, _ = joined(days,parts,0)
                a = a[a.pages.notna()].reset_index(drop=True)
            for tag in selected_tags:
                selected = cols if tag == "all" else [k for k in cols if k.startswith("refine")]
                preds = []
                if tag in loaded:
                    for model in loaded[tag]:
                        preds.append(adjust(valid,selected,model))
                else:
                    for seed in (42,123):
                        folder = MODELS if test else MODELS/"validation"
                        path_model = folder/f"page_{tag}_{parts}_{seed}.model"
                        if (test or day == 4) and path_model.exists():
                            model = lgb.Booster(model_file=str(path_model))
                        else:
                            model = fit_one(a,selected,"list",seed)
                            if test or day == 4:
                                folder.mkdir(parents=True,exist_ok=True)
                                tmp = path_model.with_suffix(".partial")
                                model.save_model(str(tmp))
                                tmp.replace(path_model)
                        preds.append(adjust(valid,selected,model))
                change = np.mean(preds,axis=0)
                output[tag+str(parts)] = change
                if not test:
                    print(parts,tag,[round(m(old+w*change)-m(old),7) for w in (.25,.5,1.)])
            del a
        output["terms"] = valid[["refine0","refine2","refine4","refine6"]].fillna(0).clip(upper=1).sum(axis=1)*.12
        if not test:
            print("rule",[round(m(old+w*output.terms)-m(old),7) for w in (.5,1.,1.5)])
        save_frame(output,OUT/f"correction_{day}.parquet")
        if day==4:
            for seed in (123,731,2026):
                other,_ = joined([4],3,seed)
                save_frame(term_predictions(other,MODELS/"validation"),OUT/f"correction_4_{seed}.parquet")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--test",action="store_true")
    run(p.parse_args().test)
