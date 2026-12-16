"""Measure complementary signals against the frozen Qwen8 + PairNet reference."""
import argparse

import numpy as np
import pandas as pd

from src.checkpoint import WORK
from src.evaluate import bootstrap
from src.incumbent import cached_delta, finish, query_map
from src.metrics import SearchMetric
from src.models import standardize
from src.neural_blend import cluster_interval
from src.rank_average import contact_metric
from src.rank_objectives import LOSSES, load
from src.selection import BASE, NEW, ROOT, basic, checked, frame, load_set, text_scores, tree


def components(f, day, more=False):
    cat, net = basic(f,day)
    band, title = [standardize(f,tree(f,day,BASE+"_"+x)) for x in ("band","title")]
    sets = np.mean([load_set(f,day,m) for m in NEW],axis=0)
    titles = np.mean([load_set(f,day,m,"title_") for m in ("plain","residual")],axis=0)
    trees = (cat+band+title)/3
    neural = (net+sets+titles)/3
    shift = checked(f,pd.read_parquet(ROOT/"tokens"/f"{day}_80.parquet"),"delta")
    base = .55*trees+.45*neural
    result = {"old":.75*cat+.25*net,"family":base,"balanced":.5*(trees+neural),
              "title":.6*title+.4*neural, "tokens":base+.25*shift,
              "tokens2":base+.5*shift}
    if more:
        compact = np.mean([load_set(f,day,m,"compact_") for m in ("small","attend","gated")],axis=0)
        result["compact"] = base+.15*(compact-neural)
        for k in LOSSES:
            result[k] = base+.15*(load(f,day,[k])-trees)
        lgb = load(f,day,list(LOSSES))
        result["all_trees"] = base+.15*(lgb-trees)
        result["rich"] = base+.15*(lgb-trees)+.15*(compact-neural)+.25*shift
    return result


def repeat_delta(f,day,seed=0):
    root = ROOT/"batch"/("final" if day=="test" else "validation")
    delta = pd.read_parquet(root/f"delta_{seed}.parquet")
    suffix = f"_{seed}" if seed else ""
    terms = pd.read_parquet(ROOT/"browse"/f"correction_{day}{suffix}.parquet")
    page = (checked(f,terms,"terms1")+checked(f,terms,"terms3"))/2
    new = np.mean([checked(f,delta,k) for k in ["list","soft","binary","cat"]],axis=0)
    custom = .5*checked(f,delta,"cat")+.25*(checked(f,delta,"list")+checked(f,delta,"soft"))
    return new, custom, page


def test_batch(f, features, seed):
    mean, custom, page = repeat_delta(f,"4",seed)
    x = features["tokens"]
    return {"base":x,"new":x+1.15*mean, "custom":x+1.15*custom,
            "light":x+.9*mean, "strong":x+1.4*mean,
            "page":x+1.15*mean+.8*page, "custom_page":x+1.15*custom+.8*page}


def compare(days, more, batch):
    records = []
    queries = query_map()
    for day in days:
        f = frame(day)
        texts = text_scores(f,day)
        features = components(f,day,more)
        m,c = SearchMetric(f),contact_metric(f)
        baseline = finish(f,texts,features["old"])
        if batch:
            baseline = finish(f,texts,features["old"]+cached_delta(f,"batch_1_3_on3",day))
            for seed in [0,123,731,2026]:
                table = test_batch(f,features,seed)
                print("repeat sensitivity",seed,{k:round(float(m(v)),7) for k,v in table.items()})
            variants = test_batch(f,features,0)
        else:
            variants = {k:v for k,v in features.items() if k != "old"}
        values = {"control":baseline,**variants}
        for k in (["page","custom_page"] if batch else ["family","tokens"]+(["rich"] if more else [])):
            values["gate_"+k] = finish(f,texts,variants[k])
        result = pd.DataFrame({k:m.per_search(v) for k,v in values.items()})
        print(day, result.mean().round(7).to_dict())
        print("contact", {k:round(float(c(v)),5) for k,v in values.items()})
        result["query"] = f.search_id.iloc[m.starts].map(queries).to_numpy()
        records.append(result)
    pooled = pd.concat(records,ignore_index=True)
    for k in values:
        delta = pooled[k]-pooled.control
        print(k,round(float(pooled[k].mean()),7),round(float(delta.mean()),7),bootstrap(delta).round(6),
              cluster_interval(pooled.assign(delta=delta)).round(6))


if __name__=="__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--more",action="store_true")
    p.add_argument("--batch",action="store_true")
    p.add_argument("--days",nargs="+",default=["2","3","4"])
    args = p.parse_args()
    compare(["4"] if args.batch else args.days,args.more,args.batch)
