"""Frozen December 14 ranking recipe, chronological report, export and replay."""
import argparse
import hashlib
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

from src.blend_check import merge, pool
from src.dec_compare import repeat_delta
from src.evaluate import bootstrap
from src.features import KEYS
from src.incumbent import cached_delta, finish, query_map
from src.metrics import SearchMetric
from src.neural_blend import cluster_interval
from src.rank_average import contact_metric
from src.rank_objectives import load
from src.selection import ROOT, basic, checked, frame, text_scores
from src.submission import export
from src.verify import verify


LIGHT = ["xendcg","xendcg2","list"]
DEST = Path(__file__).resolve().parents[1]/"submission"


def query_score(f, day):
    trees, nets = merge(f,pool(f,day))
    light = load(f,day,LIGHT)
    terms = checked(f,pd.read_parquet(ROOT/"tokens"/f"{day}_80.parquet"),"delta")
    return .35*trees + .15*light + .50*np.mean(nets,axis=0) + .25*terms


def offline_score(f,day,query,seed=0):
    # The validation seed affects both types of linkage, never the base score.
    mean,custom,page = repeat_delta(f,day,seed)
    return query+1.15*(.5*mean+.5*custom)+.8*page


def rank_scores(f,score):
    if not np.isfinite(score).all() or len(score)!=len(f):
        raise ValueError("Invalid submission scores")
    # Keys are sorted lexicographically, so 'first' implements the official tie rule.
    ordered = pd.Series(np.asarray(score),index=f.index)
    return -ordered.groupby(f.search_id,sort=False).rank(method="first",ascending=False)


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream,"sha256").hexdigest()


def check_destination(dest, replace):
    if dest.is_symlink() or (dest.exists() and (not replace or not dest.is_dir())):
        raise FileExistsError(dest)
    backup = dest.with_name(f".{dest.name}.previous")
    if backup.exists() or backup.is_symlink():
        raise FileExistsError(f"Check the previous submission before continuing: {backup}")
    return backup


def publish(staged, dest, replace):
    """Keep the backup outside the temporary directory so a failed rollback is recoverable."""
    backup = check_destination(dest, replace)
    if not dest.exists():
        staged.rename(dest)
        return
    dest.rename(backup)
    try:
        staged.rename(dest)
    except BaseException:
        backup.rename(dest)
        raise
    shutil.rmtree(backup)


def release(dest, reference=None, *, replace=False):
    check_destination(dest, replace)
    f = frame("test")
    if not f.search_id.is_monotonic_increasing or not pd.MultiIndex.from_frame(f[KEYS]).is_monotonic_increasing:
        raise ValueError("Search and item IDs out of order")
    query = query_score(f,"test")
    scores = {"offline":offline_score(f,"test",query), "query-time":query}
    dest.parent.mkdir(parents=True,exist_ok=True)
    with TemporaryDirectory(dir=dest.parent) as tmp:
        staged = Path(tmp)/"candidate"
        lines = []
        for label,s in scores.items():
            ranks = rank_scores(f,s)
            d = staged/label
            export(f[KEYS],ranks,d)
            verify(d)
            for filename in ["submission.csv","submission-top10.txt"]:
                checksum = digest(d/filename)
                if reference and digest(reference/label/filename)!=checksum:
                    raise ValueError(f"Different {label}/{filename}")
                lines.append(f"{checksum}  {label}/{filename}\n")
        (staged/"SHA256SUMS").write_text("".join(lines))
        publish(staged, dest, replace)
    print("Verified both versions at",dest)


def report(table):
    change = table.new-table.old
    print(len(table),"searches",round(table.old.mean(),7),"->",round(table.new.mean(),7),
          "change",round(change.mean(),7),"paired",bootstrap(change).round(7),
          "by query",cluster_interval(table.assign(delta=change)).round(7),
          "net hits",int((table.new>0).sum()-(table.old>0).sum()))


def breakdown(m,scores):
    order = np.lexsort((-np.asarray(scores),m.group))
    gain = m.y[order]*m.weights
    values = {}
    for y,key in [(1,"open"),(3,"contact")]:
        for start,end in [(0,1),(1,5),(5,10)]:
            use = (m.y[order]==y)&(m.positions>=start)&(m.positions<end)
            dcg = np.add.reduceat(gain*use,m.starts)
            values[key+"_"+str(start+1)+"-"+str(end)] = dcg[m.active]/m.ideal[m.active]
    out = pd.DataFrame(values)
    np.testing.assert_allclose(out.sum(axis=1),m.per_search(scores),rtol=0,atol=1.e-12)
    return out


def evaluate():
    records = []
    queries = query_map()
    for day in ("2","3","4"):
        f = frame(day)
        m,c = SearchMetric(f),contact_metric(f)
        cat,net = basic(f,day)
        texts = text_scores(f,day)
        old = finish(f,texts,.75*cat+.25*net)
        query = query_score(f,day)
        new = rank_scores(f,query)
        np.testing.assert_array_equal(m.per_search(query),m.per_search(new))
        q = f.search_id.iloc[m.starts].map(queries).to_numpy()
        if pd.isna(q).any():
            raise ValueError("Missing validation query")
        data = pd.DataFrame({"old":m.per_search(old),"new":m.per_search(new),"query":q})
        print("query-time",day,"contacts",round(c(old),7),round(c(new),7))
        report(data)
        records.append(data)
        if day=="4":
            previous = finish(f,texts,.75*cat+.25*net+cached_delta(f,"batch_1_3_on3",day))
            for seed in (0,123,731,2026):
                offline = offline_score(f,day,query,seed)
                ranked = rank_scores(f,offline)
                np.testing.assert_array_equal(m.per_search(offline),m.per_search(ranked))
                print("offline",day,seed,round(m(ranked),7),"contact",round(c(ranked),7))
                if seed == 0:
                    print("previous offline",round(m(previous),7),"contact",round(c(previous),7))
                    report(pd.DataFrame({"old":m.per_search(previous),"new":m.per_search(ranked),"query":q}))
                    for key,v in [("query-time",new),("offline",ranked)]:
                        print(key,breakdown(m,v).mean().round(7).to_dict())
    print("combined query-time")
    report(pd.concat(records,ignore_index=True))


if __name__=="__main__":
    p = argparse.ArgumentParser()
    p.add_argument("step",choices=["evaluate","release","replay"])
    p.add_argument("--dest",type=Path,default=DEST)
    args = p.parse_args()
    if args.step=="evaluate":
        evaluate()
    elif args.step=="release":
        release(args.dest)
    else:
        with TemporaryDirectory(dir=ROOT) as folder:
            release(Path(folder)/"reproduced",args.dest)
        print("Both CSVs and both packed submissions match byte for byte")
