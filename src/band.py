"""Within-search features for the non-monotone segment of the supplied pCTR."""
import argparse

import numpy as np
import pandas as pd

from src.checkpoint import WORK, save_frame
from src.features import CACHE, KEYS


def reflect(p):
    # Both ends are approximate. Preserve the observed pCTR as a separate feature.
    return np.where((p >= .230555) & (p < .279755), .51031-p, p)


def adjusted(f):
    ids = f.search_id
    p = pd.Series(reflect(f.pctr), index=f.index)
    g = p.groupby(ids, sort=False)
    mean = g.transform("mean")
    std = g.transform("std").fillna(0.)
    r = g.rank(ascending=False, method="average")
    fsize = g.transform("size")
    z = (p-mean) / (std+.00001)
    price = np.log(f.price.where(f.price > 0))
    top = price.where(r <= 6).groupby(ids, sort=False).transform("median")
    tw = (f.qwen8_pct+f.bge_pct)/2
    # Differences between low and high pCTR categories also occur within one search.
    cohort = p.gt(.17)
    same = p.groupby([ids, cohort], sort=False)
    history = f.price_vs_user_logcat_median_7d
    support = (f.user_logcat_views_7d.fillna(0).clip(upper=50)
               / (1 + f.user_logcat_hours_since_view.fillna(168)/48))
    med = price.where(tw < .28).groupby(ids, sort=False).transform("median")
    sem_gap = price-med
    preferred = sem_gap+(history-sem_gap).fillna(0).clip(-1.6,1.6)*support/(support+4.)
    out = dict(band_p=p, band_avg=mean, band_sd=std, band_rank=r, band_pct=r/fsize,
               band_gap=g.transform("max")-p, band_center=p-g.transform("median"),
               band_z=z, band_ratio=p/(mean+.00001), band_margin=p-g.transform("min"),
               band_price=price-top, band_price_distance=(price-top).abs(),
               band_local_rank=same.rank(pct=True, ascending=False),
               band_local_z=(p-same.transform("mean"))/(same.transform("std")+.0001),
               band_local_share=same.transform("size")/fsize,
               consensus=tw, band_diff=tw-r/fsize, band_sum=tw+r/fsize,
               band_budget=history.abs()+r/fsize, preferred=preferred,
               preferred_distance=preferred.abs(), sem_price=sem_gap,
               user_strength=support, user_last=f.user_item_hours_since_view.eq(f.user_logcat_hours_since_view),
               user_fraction=f.user_item_views_7d/f.user_logcat_views_7d.clip(lower=1))
    return pd.DataFrame(out, index=f.index).astype("float32")


def build(split):
    cols = KEYS+["price", "pctr", "user_item_views_7d", "user_logcat_views_7d",
                 "price_vs_user_logcat_median_7d", "user_item_hours_since_view", "user_logcat_hours_since_view"]
    f = pd.read_parquet(CACHE/f"{split}.parquet", columns=cols)
    for name in ("bge", "qwen8"):
        t = pd.read_parquet(WORK/f"{split}_{name}.parquet", columns=KEYS+[name+"_pct"])
        if name == "bge" and split == "train":
            f = t[KEYS].merge(f, on=KEYS, sort=False, validate="1:1")
        if not f[KEYS].equals(t[KEYS]):
            raise ValueError("Text/candidate order")
        f[name+"_pct"] = t[name+"_pct"]
    features = pd.concat([f[KEYS], adjusted(f)], axis=1)
    save_frame(features, WORK/f"{split}_band.parquet")
    print(split, "band", features.shape)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("splits", nargs="+", choices=["train", "test"])
    for split in parser.parse_args().splits:
        build(split)
