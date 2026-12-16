"""Fixed sensitivity comparisons for normalization and candidate pool composition."""
import numpy as np
import pandas as pd

from src.dec_compare import repeat_delta
from src.metrics import SearchMetric
from src.models import standardize
from src.neural_blend import load_neural
from src.rank_average import contact_metric
from src.rank_objectives import load
from src.selection import BASE, NEW, ROOT, checked, frame, tree


def pool(f,day):
    old_t,band,title = (tree(f,day,BASE+s) for s in ("","_band","_title"))
    net_old = [checked(f,load_neural(k,day)) for k in ("onehot","piecewise")]
    net_new = [checked(f,pd.read_parquet(ROOT/"sets"/f"{k}_{day}.parquet")) for k in NEW]
    net_title = [checked(f,pd.read_parquet(ROOT/"title_sets"/f"{k}_{day}.parquet")) for k in NEW[:2]]
    return [old_t,band,title],net_old,net_new,net_title


def merge(f,pools,raw=False):
    def norm(a):
        if not raw:
            return standardize(f,a)
        group = pd.Series(a).groupby(f.search_id,sort=False)
        return (a-group.transform("mean"))/.55
    trees = np.mean([norm(x) for x in pools[0]],axis=0)
    nets = [np.mean([norm(x) for x in v],axis=0) for v in pools[1:]]
    if not raw:
        nets[0] = standardize(f,nets[0])
    return trees,nets


def proposed(f,day):
    pools = pool(f,day)
    t,n = merge(f,pools)
    raw_t,raw_n = merge(f,pools,True)
    base = .5*t+.5*np.mean(n,axis=0)
    title_weighted = .25*t+.25*standardize(f,pools[0][2])+.5*np.mean(n,axis=0)
    avg = .5*raw_t+.5*np.mean(raw_n,axis=0)
    lex = checked(f,pd.read_parquet(ROOT/"tokens"/f"{day}_80.parquet"),"delta")
    direct = np.mean([standardize(f,x) for x in pools[2][:2]],axis=0)
    light = load(f,day,["xendcg","xendcg2","list"])
    more = .5*t+.125*n[0]+.125*direct+.25*n[2]
    mix = {
        "base":base, "baselex":base+.25*lex, "raw":avg+.25*lex,
        "hybrid":.5*(base+avg)+.25*lex, "title":title_weighted+.25*lex,
        "title_no_lex":title_weighted, "title_heavy":.4*t+.3*n[2]+.15*n[0]+.15*n[1]+.25*lex,
        "simple":more+.25*lex, "light":base+.25*lex+.15*(light-t),
        "lite_title":title_weighted+.25*lex+.15*(light-t),
    }
    return mix


if __name__=="__main__":
    records = []
    for day in ("2","3","4"):
        f = frame(day)
        mix = proposed(f,day)
        m,c = SearchMetric(f),contact_metric(f)
        table = pd.DataFrame({k:m.per_search(v) for k,v in mix.items()})
        print(day,table.mean().round(7).to_dict())
        print("contact",{k:round(float(c(v)),5) for k,v in mix.items()})
        records.append(table)
        if day=="4":
            for seed in [0,123,731,2026]:
                mean,custom,page = repeat_delta(f,day,seed)
                delta = 1.15*(.5*mean+.5*custom)+.8*page
                print("batch",seed,{k:round(float(m(v+delta)),7) for k,v in mix.items()})
    print("development",pd.concat(records[:2]).mean().round(7).to_dict())
    print("pooled",pd.concat(records).mean().round(7).to_dict())
