"""Chronological score correction for earlier-only vs offline same-day repeats."""
import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
from catboost import CatBoostRanker, Pool

from src.checkpoint import WORK, check_space, save_frame
from src.evaluate import bootstrap
from src.features import KEYS
from src.gpu import check_gpu
from src.metrics import SearchMetric, group_sizes
from src.models import normalized_gain, standardize
from src.rank_average import contact_metric
from src.shortlist import validation_frame
from src.submission import export
from src.verify import verify

TEMPERATURE = .6
SEEDS = (42, 123)
OUT = WORK/"repeat_fit"


def features(split, parts, mode):
    if mode == "affinity":
        days = ["test"] if split == "test" else [d for d in [1,2,3,4]
                                                if (WORK/"affinity"/f"{d}.parquet").exists()]
        return pd.concat([pd.read_parquet(WORK/"affinity"/f"{day}.parquet") for day in days],
                         ignore_index=True)
    if mode not in ("past","future","batch"):
        raise ValueError(mode)
    names = ("past", "future") if mode == "batch" else [mode]
    first = None
    for name in names:
        block = pd.read_parquet(WORK/f"{split}_{name}{parts}.parquet")
        if first is None:
            first = block
        else:
            if not first[KEYS].equals(block[KEYS]):
                raise ValueError("Mismatched repeat features")
            first = pd.concat([first, block.drop(columns=KEYS)], axis=1)
    return first


def base_frame(day):
    if day == 1:
        f = pd.read_parquet(WORK/"calibration"/"1.parquet")
        f["base"] = .75*standardize(f, f.tree)+.25*standardize(f, f.net)
    elif day == "test":
        raise ValueError("Use the release prediction pipeline for test scores")
    else:
        from src.batch_rank import base
        return base(int(day))
    return f[KEYS+["base"]+([] if day == "test" else ["target"])]


def combine(table, block):
    joined = table.merge(block, on=KEYS, sort=False, validate="1:1")
    if not table[KEYS].equals(joined[KEYS]):
        raise ValueError("Incomplete feature table")
    return joined


def fit(train, valid, cols, seed):
    check_space()
    check_gpu()
    sizes = group_sizes(train.search_id)
    y = normalized_gain(train.target.to_numpy(dtype=float), sizes)
    pool = Pool(train[cols], label=y, baseline=train.base.to_numpy()*TEMPERATURE,
                group_id=np.repeat(np.arange(len(sizes)), sizes), thread_count=4)
    model = CatBoostRanker(loss_function="QuerySoftMax", depth=5, iterations=180,
                           learning_rate=.055, l2_leaf_reg=6, random_seed=seed,
                           task_type="GPU", devices="0", gpu_ram_part=.35, border_count=96,
                           allow_writing_files=False, verbose=False, thread_count=4)
    model.fit(pool)
    if model.get_all_params().get("task_type") != "GPU":
        raise RuntimeError("Training must use the GPU")
    print("CatBoost GPU", seed, "training searches", len(sizes))
    return model.predict(valid[cols], thread_count=4)


def predict(day, frame, block, parts, mode, recent, valid_parts=None, mature=False):
    end = 5 if day == "test" else day
    if mature and day != "test":
        end -= 1
        if end <= 1:
            raise ValueError("No mature out-of-fold history for this day")
    start = max(1,end-1) if recent else 1
    if day == "test" and recent:
        start = 3
    tag = f"{mode}_{parts}_{start}"
    if day != "test" and valid_parts and valid_parts != parts:
        tag += f"_on{valid_parts}"
    if mature and day != "test":
        tag += "_mature"
    name = f"{tag}_{day}"
    path = OUT/f"{name}.parquet"
    if not path.exists():
        history = pd.concat([base_frame(i) for i in range(start, end)], ignore_index=True)
        train = combine(history, block)
        cols = list(block.columns.difference(KEYS))
        known = train[cols].notna().any(axis=1)
        # Keep every candidate of each affected search, including non-repeats.
        train = train[known.groupby(train.search_id, sort=False).transform("max")].reset_index(drop=True)
        source = features("test", 1, mode) if day == "test" else block
        if day != "test" and valid_parts and valid_parts != parts:
            source = features("train", valid_parts, mode)
        valid = combine(frame, source)
        out = np.mean([fit(train, valid, cols, seed) for seed in SEEDS], axis=0)
        # The model returns only the correction. Subtract the constant score
        # of an unmatched row to keep unaffected searches bit-for-bit unchanged.
        missing = valid[cols].isna().all(axis=1).to_numpy()
        if mode == "affinity":
            delta = out/TEMPERATURE
        elif not missing.any() or np.ptp(out[missing]) > 1e-8:
            raise ValueError("Nonconstant unmatched correction")
        else:
            delta = (out-out[missing][0])/TEMPERATURE
        save_frame(frame[KEYS].assign(delta=delta), path)
    cached = pd.read_parquet(path)
    if not cached[KEYS].equals(frame[KEYS]) or not np.isfinite(cached.delta).all():
        raise ValueError("Invalid cached repeat corrections")
    return frame.base+cached.delta


def run(days, mode, parts, recent, dest=None, valid_parts=None, mature=False, cache_test=False):
    block = features("train", parts, mode)
    records = []
    for day in days:
        frame = base_frame(day)
        scores = predict(day, frame, block, parts, mode, recent, valid_parts, mature)
        m = SearchMetric(frame)
        c = contact_metric(frame)
        stats = pd.DataFrame({"base":m.per_search(frame.base), "score":m.per_search(scores)})
        diff = stats.score-stats.base
        print(mode, parts, day, "base", stats.base.mean(), "new", stats.score.mean(),
              "delta", diff.mean(), bootstrap(diff), "contacts", c(frame.base), c(scores))
        records.append(stats)
    all_scores = pd.concat(records, ignore_index=True)
    diff = all_scores.score-all_scores.base
    print("Overall", mode, parts, all_scores.score.mean(), diff.mean(), bootstrap(diff),
          "wins/losses", (diff>0).sum(), (diff<0).sum())
    if dest is not None or cache_test:
        if dest is not None and (dest.exists() or not dest.name.startswith(mode+"_")):
            raise ValueError("Use a new folder named after the information available at scoring time")
        frame = base_frame("test")
        scores = predict("test", frame, block, parts, mode, recent)
        if dest is None:
            return
        with TemporaryDirectory(dir=dest.parent) as tmp:
            directory = Path(tmp)/"candidate"
            export(frame[KEYS], scores, directory)
            verify(directory)
            directory.rename(dest)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("mode", choices=["past","future","batch","affinity"])
    p.add_argument("days", nargs="+", type=int, choices=[2,3,4])
    p.add_argument("--parts", type=int, choices=[1,3], default=3)
    p.add_argument("--recent", action="store_true")
    p.add_argument("--valid-parts", type=int, choices=[1,3])
    p.add_argument("--mature", action="store_true", help="Omit the last day of training labels")
    p.add_argument("--cache-test", action="store_true")
    p.add_argument("--submit", type=Path)
    args = p.parse_args()
    if len(set(args.days)) != len(args.days):
        p.error("Duplicate validation days")
    if args.mature and 2 in args.days:
        p.error("Mature corrections require validation day 3 or later")
    run(args.days, args.mode, args.parts, args.recent, args.submit, args.valid_parts,
        args.mature, args.cache_test)
