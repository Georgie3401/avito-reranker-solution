"""Chronological ranking comparisons and reusable score assembly."""
import argparse

import numpy as np
import pandas as pd

from src.checkpoint import WORK
from src.compare_tree import scores
from src.evaluate import bootstrap
from src.features import CACHE, KEYS
from src.incumbent import cached_delta, finish, query_map
from src.metrics import SearchMetric
from src.models import standardize
from src.neural_blend import cluster_interval, load_neural
from src.rank_average import contact_metric
from src.rerank import reference

ROOT = WORK/"dec14"
BASE = "lexical_market_qwen8_bge"
NEW = ("plain", "residual", "spline", "curved")


def frame(fold):
    return pd.read_parquet(CACHE/"test.parquet", columns=KEYS) if fold == "test" else reference(fold)


def checked(f, df, column="score"):
    if not f[KEYS].equals(df[KEYS]) or not np.isfinite(df[column]).all():
        raise ValueError(f"Order or value mismatch for {column}")
    return df[column].to_numpy()


def tree(f, fold, tag=BASE):
    if fold != "test":
        return scores(tag, "gpu", fold, f)
    return np.mean([checked(f, pd.read_parquet(WORK/"test_predictions"/f"{tag}-gpu-{seed}.parquet"))
                    for seed in [42,123]], axis=0)


def basic(f, fold):
    cat = standardize(f, tree(f, fold))
    net = standardize(f, checked(f, load_neural("pairnet", fold)))
    return cat, net


def load_set(f, fold, key, prefix=""):
    raw = checked(f, pd.read_parquet(ROOT/(prefix+"sets")/f"{key}_{fold}.parquet"))
    return standardize(f, raw)


def text_scores(f, fold):
    s = "test" if fold == "test" else "train"
    data = f[KEYS].copy()
    for name in ("bge","qwen"):
        values = pd.read_parquet(WORK/f"{s}_{name}.parquet", columns=KEYS+[name])
        if fold != "test":
            values = values[values.search_id.isin(f.search_id.unique())].reset_index(drop=True)
        data[name] = checked(f, values, name)
    return data


def candidates(f, fold):
    cat, net = basic(f, fold)
    new = {m:load_set(f,fold,m) for m in NEW}
    alt = standardize(f, tree(f, fold, BASE+"_band"))
    z = (cat+alt)/2
    newnet = np.mean(list(new.values()), axis=0)
    allnet = (net+2*newnet)/3
    result = {"old":.75*cat+.25*net, "tree":cat, "band":.75*alt+.25*net,
              "band_blend":.75*z+.25*net, **new,
              **{"with_"+name:.75*cat+.25*v for name,v in new.items()},
              "new":.75*cat+.25*newnet, "all":.75*cat+.25*allnet,
              "balanced":.5*cat+.5*allnet, "full":.6*z+.4*allnet,
              "full25":.75*z+.25*allnet}
    return result


def compare(folds, agreement=False, batch=False):
    results = []
    queries = query_map()
    for fold in folds:
        f = frame(fold)
        m = SearchMetric(f)
        c = contact_metric(f)
        texts = text_scores(f,fold) if agreement else None
        values = candidates(f,fold)
        stats = {}
        contacts = {}
        delta = cached_delta(f, "batch_1_3_on3", "4") if batch else 0
        for key, v in values.items():
            score = finish(f, texts, v+delta) if agreement else v+delta
            stats[key] = m.per_search(score)
            contacts[key] = round(c(score),5)
        table = pd.DataFrame(stats)
        print(fold, table.mean().round(7).to_dict())
        print("contacts", {k:float(v) for k,v in contacts.items()})
        table["query"] = f.search_id.iloc[m.starts].map(queries).to_numpy()
        if fold != "gap" or len(folds)==1:
            results.append(table)
    pooled = pd.concat(results,ignore_index=True)
    for k in stats:
        d = pooled[k]-pooled.old
        print(k,round(pooled[k].mean(),7),round(d.mean(),7), bootstrap(d).round(6),
              cluster_interval(pooled.assign(delta=d)).round(6))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("folds", nargs="+", choices=["2","3","4","gap"])
    p.add_argument("--agreement",action="store_true")
    p.add_argument("--batch",action="store_true")
    args = p.parse_args()
    if args.batch and args.folds != ["4"]:
        p.error("Batch comparison is day 4 only")
    compare(args.folds,args.agreement,args.batch)
