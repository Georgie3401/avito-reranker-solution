"""Item-disjoint auxiliary regression for price, age and click-score priors."""
import argparse
import gc
import time

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.feature_extraction.text import HashingVectorizer

from src.band import reflect
from src.checkpoint import WORK, check_space, save_frame
from src.features import CACHE, KEYS
from src.paths import WEIGHTS

OUT = WEIGHTS/"title"
FOLDS = 3
TARGETS = ["value", "age", "interest", "popularity"]
COLS = KEYS+["day", "category", "price", "item_age_days", "pctr", "pctr_z"]
WORD = HashingVectorizer(n_features=2**20, alternate_sign=False, binary=True, dtype=np.float32,
                         token_pattern=r"(?u)[^\W\d_]+|\d+", ngram_range=(1,2))
CHAR = HashingVectorizer(n_features=2**19, alternate_sign=False, binary=True, dtype=np.float32,
                         analyzer="char_wb", ngram_range=(4,4))


def design(title):
    t = title.fillna("").str.lower().str.replace("ё","е")
    return sparse.hstack([WORD.transform(t), .7*CHAR.transform(t)], format="csr", dtype=np.float32)


def ridge(x, y, penalty=1.6, steps=23):
    """Solve four ridge problems together, with diagonal preconditioning."""
    diag = np.bincount(x.indices, weights=x.data**2, minlength=x.shape[1]).astype("float32")
    h = (diag+penalty)[:,None]
    r = np.asarray(x.T@y, dtype=np.float32)
    w = np.zeros_like(r)
    p = r/h
    rz = np.einsum("ij,ij->j", r,p, dtype=np.float64)
    for _ in range(steps):
        hp = x.T@(x@p)+penalty*p
        alpha = (rz/np.maximum(np.einsum("ij,ij->j",p,hp,dtype=np.float64),1e-20)).astype("float32")
        w += p*alpha
        r -= hp*alpha
        z = r/h
        nr = np.einsum("ij,ij->j",r,z,dtype=np.float64)
        p = z + p*(nr/np.maximum(rz,1e-20)).astype("float32")
        rz = nr
    return w


def read(split, days=None, mapped=False):
    a = pd.read_parquet(CACHE/f"{split}.parquet",columns=COLS)
    titles = pd.read_csv(f"dataset/{split}.csv",usecols=["title","item_id"],dtype="string")
    if not titles.item_id.equals(a.item_id):
        raise ValueError("Check title order")
    a["title"] = titles.title
    del titles
    if days:
        a = a[a.day.lt(days)].sort_values("day",kind="stable").drop_duplicates("item_id")
    if mapped:
        keys = pd.read_parquet(WORK/f"{split}_map.parquet",columns=KEYS)
        if split == "train":
            a = a[a.search_id.isin(keys.search_id.unique())].reset_index(drop=True)
        if not a[KEYS].equals(keys):
            raise ValueError("Auxiliary target alignment")
    a["bucket"] = pd.util.hash_pandas_object(a.item_id,index=False).to_numpy() % FOLDS
    a["value"] = np.log(a.price.where(a.price>0))
    a["age"] = np.log1p(a.item_age_days)
    a["interest"] = np.log(np.maximum(.005,reflect(a.pctr)))
    a["popularity"] = a.pctr_z
    return a.reset_index(drop=True)


def fit(days, out):
    out.mkdir(exist_ok=True,parents=True)
    t = time.monotonic()
    data = read("train",days)
    print("Corpus", len(data), round(time.monotonic()-t,1))
    X = design(data.title)
    print("Design",X.shape,X.nnz,round(time.monotonic()-t,1))
    for k in range(FOLDS):
        if (out/f"coef_{k}.npy").exists() and (out/f"center_{k}.parquet").exists():
            continue
        check_space()
        ix = data.bucket.ne(k).to_numpy()
        d = data[ix]
        center = d.groupby("category")[TARGETS].median()
        center.loc[-1] = d[TARGETS].median()
        center.to_parquet(out/f"center_{k}.parquet")
        target = d[TARGETS].to_numpy()-center.loc[d.category].to_numpy()
        limits = np.array([3.5, 4., 1.1, 3.])
        y = np.nan_to_num(target.clip(-limits,limits)).astype(np.float32)
        w = ridge(X[ix], y)
        if not np.isfinite(w).all():
            raise ValueError("Ridge solver failure")
        tmp = out/f"coef_{k}.npy"
        tmp_partial = tmp.with_suffix(".partial")
        with tmp_partial.open("wb") as stream:
            np.save(stream, w)
        tmp_partial.replace(tmp)
        print(k,"coefficients",w.shape,round(time.monotonic()-t,1))


def infer(split,out,suffix):
    t = time.monotonic()
    d = read(split,mapped=True)
    pred = np.zeros((len(d),len(TARGETS)),dtype=np.float32)
    for k in range(FOLDS):
        coef = np.load(out/f"coef_{k}.npy")
        center = pd.read_parquet(out/f"center_{k}.parquet")
        ix = d.bucket.eq(k).to_numpy()
        sub = d[ix]
        c = center.reindex(sub.category).fillna(center.loc[-1])
        pred[ix] = design(sub.title)@coef+c.to_numpy()
        print(split,k,round(time.monotonic()-t,1))
    ids = d.search_id
    signals = {}
    for j,key in enumerate(TARGETS):
        value = pd.Series(pred[:,j])
        gap = d[key]-value
        g = gap.groupby(ids,sort=False)
        signals[key+"_typical"] = value
        signals[key+"_expected_rank"] = value.groupby(ids,sort=False).rank(pct=True)
        signals[key+"_resid"] = gap
        signals[key+"_magnitude"] = gap.abs()
        signals[key+"_centered"] = gap-g.transform("median")
        signals[key+"_resid_rank"] = g.rank(pct=True)
        print(split,key,"corr",round(d[key].corr(value),3),"median abs error",round(gap.abs().median(),3))
    v = signals["value_resid"]
    signals["value_usual"] = v.abs().groupby(ids,sort=False).rank(pct=True)
    signals["relative_adjusted_age"] = signals["age_resid"]-.5*v
    features = pd.DataFrame(signals).astype(np.float32)
    save_frame(pd.concat([d[KEYS],features],axis=1), WORK/f"{split}_{suffix}.parquet")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--gap",action="store_true")
    p.add_argument("--splits",nargs="+",choices=["train","test"],default=["train"])
    args = p.parse_args()
    root = OUT/"gap" if args.gap else OUT
    if not all((root/f"coef_{i}.npy").exists() for i in range(FOLDS)):
        fit(1 if args.gap else 2,root)
        gc.collect()
    for split in args.splits:
        infer(split,root,"titlegap" if args.gap else "title")
