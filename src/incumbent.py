"""Compare saved score corrections on the exact PairNet + agreement baseline."""
import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

from src.agreement import correct, inputs
from src.checkpoint import WORK, check_space
from src.compare_tree import scores
from src.evaluate import bootstrap
from src.features import CACHE, KEYS
from src.finalist import final_score
from src.models import train_data
from src.metrics import SearchMetric
from src.neural_blend import cluster_interval, combine, load_neural
from src.rank_average import contact_metric
from src.shortlist import selection, validation_frame
from src.submission import export
from src.verify import verify


def frame_for(day):
    if day != "test":
        return validation_frame(str(day), 0, "pairnet")
    frame = pd.read_csv(WORK/"qwen_bge_blend"/"submission.csv", dtype={k:"string" for k in KEYS})
    frame = frame.sort_values(KEYS, ignore_index=True)
    frame["base"] = combine(frame, frame.score, load_neural("pairnet", "test"))
    return frame


def finish(frame, texts, base):
    if not texts[KEYS].equals(frame[KEYS]):
        raise ValueError("Text rows must follow the base ranking")
    if not np.isfinite(base).all():
        raise ValueError("Invalid corrected logits")
    mask = selection(frame, base)
    return correct(frame.assign(base=base), mask, texts.loc[mask].reset_index(drop=True), "confident")


def cached_delta(frame, name, day):
    if day == "test":
        # Validation subsampling and label embargo affect validation only.
        name = name.removesuffix("_mature").removesuffix("_on3").removesuffix("_on1")
    path = WORK/"repeat_fit"/f"{name}_{day}.parquet"
    block = pd.read_parquet(path)
    if not frame[KEYS].equals(block[KEYS]) or not np.isfinite(block.delta).all():
        raise ValueError(f"Stale correction {path}")
    return block.delta


def query_map():
    pairs = pd.read_parquet(WORK/"pairs.parquet", columns=["query","pair"]).set_index("pair")
    data = pd.read_parquet(WORK/"train_map.parquet", columns=["search_id","pair"])
    query = data.drop_duplicates("search_id").set_index("search_id").pair.map(pairs["query"])
    return query.str.lower().str.replace("ё","е")


def report(table, reference="base"):
    for col in table.columns.difference(["query", reference]):
        delta = table[col]-table[reference]
        print(col, f"{table[col].mean():.7f} vs {reference} {delta.mean():+.7f}",
              "CI", bootstrap(delta), "by query", cluster_interval(table.assign(delta=delta)),
              "net hits", (table[col]>0).sum()-(table[reference]>0).sum())


def evaluate(days, names, trees=False, replacement=False):
    query = query_map()
    records = []
    for day in days:
        f = frame_for(day)
        texts = inputs(f, np.ones(len(f), dtype=bool), "train")
        metric, contact = SearchMetric(f), contact_metric(f)
        variants = {"base": f.base}
        for name in names:
            variants[name] = f.base + cached_delta(f, name, day)
        if trees or replacement:
            net = load_neural("pairnet", day)
            for name in ["qwen_bge", "qwen8_bge"] + (["qwen_bge_qwen8"] if trees else []):
                tree = scores("lexical_market_"+name, "gpu", day, f)
                variants[name] = combine(f, tree, net)
            for name in names:
                variants["8B+"+name] = variants["qwen8_bge"] + cached_delta(f, name, day)
        final = {k:finish(f, texts, v) for k,v in variants.items()}
        table = pd.DataFrame({k:metric.per_search(v) for k,v in final.items()})
        print(day, table.mean().round(7).to_dict())
        print("contact-only", {k:round(float(contact(v)),7) for k,v in final.items()})
        table["query"] = f.search_id.iloc[metric.starts].map(query).to_numpy()
        if table["query"].isna().any():
            raise ValueError("Missing query")
        records.append(table)
    pooled = pd.concat(records, ignore_index=True)
    print("All", len(pooled), pooled.base.mean())
    report(pooled)
    if trees or replacement:
        report(pooled[["query"]+[k for k in variants if k.startswith("qwen")]], "qwen_bge")
        if names:
            report(pooled[["query","qwen8_bge"]+["8B+"+k for k in names]], "qwen8_bge")


def package(replacement, correction=None):
    """Write a separate local candidate, keeping all look-ahead outputs identifiable."""
    label = "qwen8_pairnet" if replacement else "pairnet"
    if correction:
        if not correction.startswith(("batch_", "future_", "past_")):
            raise ValueError("Specify the information available at scoring time")
        label = correction.removesuffix("_on3")+"_"+label
    elif not replacement:
        raise ValueError("The original PairNet candidate is already packaged")
    dest = WORK/label
    if dest.exists():
        raise FileExistsError(dest)
    check_space(200*2**20)
    f = frame_for("test")
    if replacement:
        members = [f"lexical_market_qwen8_bge-gpu-{seed}" for seed in [42,123]]
        trained = all((WORK/"models"/f"{member}.cbm").is_file() for member in members)
        train = None if trained else train_data()
        test = pd.read_parquet(CACHE/"test.parquet")
        if not f[KEYS].equals(test[KEYS]):
            raise ValueError("Test order differs")
        trees = [final_score(member, train, test) for member in members]
        del train, test
        f["base"] = combine(f, np.mean(trees, axis=0), load_neural("pairnet", "test"))
    if correction:
        f["base"] += cached_delta(f, correction, "test")
    texts = inputs(f, np.ones(len(f), dtype=bool), "test")
    result = finish(f, texts, f.base)
    with TemporaryDirectory(dir=WORK) as tmp:
        staged = Path(tmp)/"candidate"
        export(f[KEYS], result, staged)
        verify(staged)
        staged.rename(dest)
    print("Verified", dest)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("days", nargs="+", choices=["2","3","4","gap"])
    p.add_argument("--corrections", nargs="+", default=[])
    p.add_argument("--trees", action="store_true")
    p.add_argument("--replacement", action="store_true")
    p.add_argument("--package", action="store_true")
    args = p.parse_args()
    if len(set(args.days)) != len(args.days):
        p.error("Duplicate validation day")
    if "gap" in args.days and len(args.days)>1:
        p.error("Report the time gap separately")
    if args.package and (args.trees or len(args.corrections)>1):
        p.error("Select the replacement and/or one correction for packaging")
    evaluate(args.days, args.corrections, args.trees, args.replacement)
    if args.package:
        package(args.replacement, *args.corrections)
