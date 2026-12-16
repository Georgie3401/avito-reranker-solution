"""Optional features: mature historical outcomes and search-local text IDF."""
from collections import Counter

import numpy as np
import pandas as pd

from src.features import CACHE, KEYS, tokens
from src.metrics import group_sizes


def relevance(query, titles, sizes):
    """Binary term frequencies, with IDF fitted to this candidate set only."""
    out = np.zeros((len(query), 2), dtype="float32")
    offset = 0
    for n in sizes:
        end = offset+n
        words = tokens(query[offset])[1]
        if words:
            docs = [tokens(t)[1] for t in titles[offset:end]]
            counts = Counter(w for doc in docs for w in doc)
            for w in words:
                counts.setdefault(w, 0)
            weights = {w: (1+np.log((1+n)/(1+c)))**2 for w, c in counts.items()}
            qnorm = sum(weights[w] for w in words)
            for i, doc in enumerate(docs, offset):
                numerator = sum(weights[w] for w in words & doc)
                if numerator:
                    dnorm = sum(weights[w] for w in doc)
                    out[i] = numerator/qnorm, numerator/np.sqrt(qnorm*dnorm)
        offset = end
    return out


def add_context(split, gap=False):
    base = KEYS+["day", "category", "pctr", "target"]
    train = pd.read_parquet(CACHE/"train.parquet", columns=base)
    if split == "train":
        rows = train
    else:
        rows = pd.read_parquet(CACHE/"test.parquet", columns=base[:-1])
    for name, frame in [("train", train), ("test", rows)]:
        if name == "test" and split != "test":
            continue
        text = pd.read_csv(f"dataset/{name}.csv", usecols=KEYS+["query", "title"],
                           dtype={k: "string" for k in KEYS}).fillna("")
        if not frame[KEYS].equals(text[KEYS]):
            raise ValueError("Text and feature rows differ")
        frame["query"] = text["query"]
    output = rows[KEYS].copy()
    if not gap:
        output[["idf_recall", "tfidf_cosine"]] = relevance(
            text["query"].tolist(), text.title.tolist(), group_sizes(rows.search_id))
    for day in rows.day.unique():
        # A full intervening day allows every 24-hour outcome window to close.
        prior = train[train.day <= (min(0, day-2) if gap else day-2)]
        ix = rows.day == day
        for key in ["item_id", "query", "category"]:
            stats = prior.groupby(key, sort=False).target.agg(["size", "sum"])
            count = rows.loc[ix, key].map(stats["size"]).fillna(0)
            gain = rows.loc[ix, key].map(stats["sum"]).fillna(0)
            output.loc[ix, key+"_impressions"] = count
            output.loc[ix, key+"_gain"] = (gain+0.4)/(count+20)
    output.to_parquet(CACHE/("gap_context.parquet" if gap else f"{split}_context.parquet"),
                      index=False)


if __name__ == "__main__":
    add_context("train")
    add_context("train", gap=True)
    add_context("test")
