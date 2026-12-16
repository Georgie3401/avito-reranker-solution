"""Build reusable per-search features without consulting other days or labels."""
import re
from functools import lru_cache
import numpy as np
import pandas as pd

from src.paths import CACHE
KEYS = ["search_id", "item_id"]
RAW = ["pctr", "category", "location_id", "price", "item_age_days"]
TOKEN = re.compile(r"[а-яa-z]+|\d+")


@lru_cache(maxsize=60000)
def tokens(text):
    words = TOKEN.findall(text.lower().replace("ё", "е").replace("[скрыто]", " "))
    return " ".join(words), frozenset(words)


TEXT = [
    "query_len", "title_len", "query_words", "title_words", "exact", "phrase",
    "match_words", "coverage", "precision", "jaccard", "number_match",
    "prefix_match", "trigram_recall", "trigram_precision",
]


def text_features(queries, titles):
    result = np.empty((len(queries), len(TEXT)), dtype="float32")
    previous = None
    for i, (query, title) in enumerate(zip(queries, titles)):
        if query != previous:
            previous = query
            q, qw = tokens(query)
            nums = {s for s in qw if s.isdigit()}
            prefixes = {s[:4] for s in qw}
            grams = {q[j:j+3] for j in range(len(q)-2)}
        t, tw = tokens(title)
        common = len(qw & tw)
        tg = {t[j:j+3] for j in range(len(t)-2)}
        matched = len(grams & tg)
        result[i] = (
            len(q), len(t), len(qw), len(tw), bool(q) and q == t, bool(q) and q in t,
            common, common/max(1, len(qw)), common/max(1, len(tw)),
            common/max(1, len(qw)+len(tw)-common),
            len(nums & tw)/len(nums) if nums else np.nan,
            len(prefixes & {s[:4] for s in tw})/max(1, len(prefixes)),
            matched/max(1, len(grams)), matched/max(1, len(tg)),
        )
    return pd.DataFrame(result, columns=TEXT, index=queries.index)


def transform(df):
    group = df.groupby("search_id", sort=False)
    if group.day.nunique().max() != 1 or df.duplicated(KEYS).any():
        raise ValueError("Invalid search grouping or duplicate key")
    size = group.pctr.transform("size")
    f = {"size": size}
    for col in ["pctr", "item_age_days", "price"]:
        values = df[col] if col == "pctr" else np.log1p(df[col])
        g = values.groupby(df.search_id, sort=False)
        rank = g.rank(ascending=(col != "pctr"))
        f[col+"_rank"] = rank
        f[col+"_percentile"] = rank / size
        f[col+"_center"] = values - g.transform("median")
        f[col+"_std"] = g.transform("std")
        f[col+"_z"] = (values-g.transform("mean")) / (f[col+"_std"]+1e-6)
    f["pctr_gap"] = group.pctr.transform("max") - df.pctr
    f["pctr_ratio"] = df.pctr / (group.pctr.transform("mean")+1e-6)
    f["price_abs_center"] = f["price_center"].abs()
    for col in ["location_id", "price", "title"]:
        count = df.groupby(["search_id", col], sort=False, dropna=False).pctr.transform("size")
        f[col+"_count"] = count
        f[col+"_share"] = count/size
    f["locations"] = group.location_id.transform("nunique")
    local = df.groupby(["search_id", "location_id"], sort=False)
    f["location_pctr_gap"] = local.pctr.transform("max") - df.pctr
    f["location_pctr_mean"] = local.pctr.transform("mean")
    f["location_pctr_rank"] = local.pctr.rank(ascending=False)
    f["user_price_distance"] = df.price_vs_user_logcat_median_7d.abs()
    f["user_price_rank"] = f["user_price_distance"].groupby(df.search_id, sort=False).rank()
    f["user_seen_any"] = group.user_item_views_7d.transform("max")
    f["user_price_positive"] = df.price.gt(0) & df.user_logcat_median_view_price_7d.notna()
    text = text_features(df["query"].fillna(""), df.title.fillna(""))
    for col in ["coverage", "trigram_recall", "trigram_precision", "title_len"]:
        g = text[col].groupby(df.search_id, sort=False)
        text[col+"_gap"] = g.transform("max") - text[col]
    keep = KEYS + ["day"] + (["target"] if "target" in df else [])
    personal = [c for c in df if c.startswith(("user_", "price_vs_user"))]
    numeric = pd.concat([df[RAW+personal], pd.DataFrame(f), text], axis=1)
    return pd.concat([df[keep], numeric.astype("float32")], axis=1)


def batches(split, chunksize=180000):
    """Keep the unfinished last search for the next chunk, even for multiline CSV."""
    tail = pd.DataFrame()
    for chunk in pd.read_csv(f"dataset/{split}.csv", chunksize=chunksize,
                             dtype={k: "string" for k in KEYS}):
        frame = pd.concat([tail, chunk], ignore_index=True)
        if not frame.search_id.is_monotonic_increasing:
            raise ValueError("Expected input sorted by search_id")
        last = frame.search_id == frame.search_id.iloc[-1]
        tail = frame[last].copy()
        if not last.all():
            yield frame[~last].sort_values(KEYS, ignore_index=True)
    if not tail.empty:
        yield tail.sort_values(KEYS, ignore_index=True)


def build(split):
    import pyarrow as pa
    import pyarrow.parquet as pq

    CACHE.mkdir(parents=True, exist_ok=True)
    path = CACHE / f"{split}.parquet"
    tmp = path.with_suffix(".partial")
    rows = 0
    with pq.ParquetWriter(tmp, schema_for(split), compression="zstd") as writer:
        for batch in batches(split):
            features = transform(batch)
            writer.write_table(pa.Table.from_pandas(features, preserve_index=False))
            rows += len(batch)
            print(split, rows)
    tmp.replace(path)


def schema_for(split):
    import pyarrow as pa

    sample = next(batches(split, chunksize=500))
    return pa.Schema.from_pandas(transform(sample), preserve_index=False)


if __name__ == "__main__":
    for name in ("train", "test"):
        build(name)
