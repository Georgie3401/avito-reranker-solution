"""Regularized term corrections learned from earlier out-of-fold scores."""
import argparse
import re
from functools import lru_cache

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from sklearn.feature_extraction.text import CountVectorizer

from src.batch_rank import base
from src.checkpoint import WORK, save_frame
from src.features import KEYS
from src.metrics import SearchMetric, group_sizes
from src.models import normalized_gain
from src.paths import WEIGHTS
from src.repeat_fit import base_frame
from src.selection import ROOT, frame

OUT = ROOT/"tokens"
MODELS = WEIGHTS/"tokens"


@lru_cache(maxsize=50000)
def tokenize(text):
    return frozenset(re.findall(r"[а-яa-z]+|\d+",text.lower().replace("ё","е")))


def labeled_terms(pair):
    q,t = pair
    q,t = tokenize(q),tokenize(t)
    return ["m"+v for v in q&t]+["a"+v for v in t-q]+["n"+v for v in q-t]


def corpus(f,pairs,split="train"):
    mapping = pd.read_parquet(WORK/f"{split}_map.parquet")
    keys = f[KEYS].merge(mapping,on=KEYS,sort=False,validate="1:1")
    if not keys[KEYS].equals(f[KEYS]):
        raise ValueError("Text mapping mismatch")
    return pairs.loc[keys.pair,["query","title"]].itertuples(index=False,name=None)


def terms(f,tokenizer,pairs,split="train"):
    return tokenizer.transform(corpus(f,pairs,split))


def gradient(w, x, starts, sizes, gain, init, mass, alpha):
    score = x@w+init
    z = np.exp(score)
    denom = np.add.reduceat(z,starts)
    value = mass@np.log(denom)-gain@score+.5*alpha*(w@w)
    grad = x.T@(z*np.repeat(mass/denom,sizes)-gain)+alpha*w
    return value, grad


def fit(train,pairs,alpha):
    vocab = CountVectorizer(analyzer=labeled_terms,min_df=70,binary=True,dtype=np.float64)
    x = vocab.fit_transform(corpus(train,pairs))
    sizes = group_sizes(train.search_id)
    starts = np.cumsum(sizes)-sizes
    gain = normalized_gain(train.target.to_numpy(float), sizes)
    mass = np.add.reduceat(gain,starts)
    params = (x,starts,sizes,gain,train.base.to_numpy()*.60,mass,alpha)
    result = minimize(gradient,np.zeros(x.shape[1]),args=params,jac=True,
                      method="L-BFGS-B",options={"maxiter":30})
    print(len(train),x.shape[1],result.nit,round(np.linalg.norm(result.x),2))
    return vocab, result.x


def load_weights(path):
    with np.load(path) as state:
        coef = state["coef"]
        vocabulary = {key: i for i, key in enumerate(state["terms"].astype(str))}
    return coef, vocabulary


def run(days,alpha):
    pairs = pd.read_parquet(WORK/"pairs.parquet").set_index("pair").fillna("")
    for day in days:
        test = day=="test"
        weight_path = MODELS/f"weights_{alpha}.npz"
        if test and weight_path.exists():
            coef, vocabulary = load_weights(weight_path)
            vocab = CountVectorizer(analyzer=labeled_terms,binary=True,dtype=np.float64,
                                    vocabulary=vocabulary)
            w = coef
            print("Loaded token weights", weight_path, len(w))
        else:
            end = 5 if test else int(day)
            hist = pd.concat([base_frame(1) if i==1 else base(i) for i in range(1,end)],ignore_index=True)
            vocab,w = fit(hist,pairs,alpha)
            if test:
                MODELS.mkdir(parents=True, exist_ok=True)
                tmp = weight_path.with_suffix(".partial")
                with tmp.open("wb") as stream:
                    np.savez(stream,coef=w,terms=vocab.get_feature_names_out().astype(str))
                tmp.replace(weight_path)
        f = frame(day) if test else base(int(day))
        x = terms(f,vocab,pairs,"test" if test else "train")
        delta = (x@w)/.60
        if not test:
            m = SearchMetric(f)
            print(day,[round(float(m(f.base+scale*delta)-m(f.base)),6) for scale in [.25,.5,1.,2.]])
        save_frame(f[KEYS].assign(delta=delta),OUT/f"{day}_{alpha}.parquet")


if __name__=="__main__":
    p = argparse.ArgumentParser()
    p.add_argument("days",nargs="+",choices=["2","3","4","test"])
    p.add_argument("--alpha",type=int,default=80)
    args = p.parse_args()
    run(args.days,args.alpha)
