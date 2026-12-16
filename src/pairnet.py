"""PairNet preparation, training, recovery and inference for the release recipe."""
import argparse
import gc
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from src.checkpoint import WORK, check_space, save_frame
from src.features import CACHE, KEYS
from src.gpu import check_gpu
from src.listnet import ListNet, PiecewiseNet, SEEDS, fit_seed, groups
from src.metrics import group_sizes
from src.models import columns, normalized_gain, train_data
from src.paths import RUNTIME, WEIGHTS
from src.rerank import augment, reference

CONFIG = {"onehot": ListNet, "piecewise": PiecewiseNet}
FEATURES = ["lexical", "market", "qwen", "bge"]
OUT = WEIGHTS/"neural_pairnet"
TMP = RUNTIME/"tmp"/"pairnet"


def prepare_state(train):
    state = {}
    features = []
    for col in columns(train, "cat"):
        values = train[col].to_numpy(dtype=np.float32)
        present = values[np.isfinite(values)]
        if len(present) == 0:
            continue
        if len(present) != len(values):
            features.append("?"+col)
        if present.min() == present.max():
            continue
        features.append("#"+col)
        state[col] = np.quantile(present, np.linspace(0, 1, 101)).astype("float32")
    state["piecewise"] = len(features)
    counts = train.groupby("category", sort=False).search_id.nunique()
    features += ["cat="+str(cat) for cat in counts[counts >= 150].index]
    state["features"] = np.asarray(features)
    return state


def encode(file, state):
    fields = state["features"]
    matrix = np.empty((len(file), len(fields)), dtype=np.float32, order="F")
    for j, key in enumerate(fields):
        if key.startswith("cat="):
            matrix[:, j] = file.category.to_numpy() == float(key[4:])
            continue
        values = file[key[1:]].to_numpy(dtype=np.float32)
        missing = ~np.isfinite(values)
        if key.startswith("?"):
            matrix[:, j] = missing
            continue
        knots = state[key[1:]]
        rank = (np.searchsorted(knots, values, side="left") +
                np.searchsorted(knots, values, side="right")) / len(knots) - 1
        rank[missing] = 0
        matrix[:, j] = rank
    return matrix


def width_of(name, state):
    return int(state["piecewise"]) if name == "piecewise" else len(state["features"])


def save_transform(state, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".partial")
    with tmp.open("wb") as stream:
        np.savez(stream, **state)
    tmp.replace(path)


def load_transform(path):
    with np.load(path) as params:
        state = {key: params[key] for key in params.files}
    state["piecewise"] = int(state["piecewise"])
    return state


@torch.inference_mode()
def score_model(model, x, idx):
    model.eval()
    batches = []
    for block in idx.split(256):
        mask = block >= 0
        batches.append(model(x[block.clamp_min(0)], mask)[mask])
    result = torch.cat(batches).cpu().numpy()
    if not np.isfinite(result).all():
        raise ValueError("Nonfinite PairNet scores")
    return result


def train_final():
    """Fit the full-active-data PairNet transform and eight final seed models."""
    transform_path = OUT/"transform.npz"
    paths = [OUT/f"{name}-{seed}.pt" for name in CONFIG for seed in SEEDS]
    if transform_path.exists() and all(path.exists() for path in paths):
        print("PairNet final weights already present")
        return
    check_gpu()
    OUT.mkdir(parents=True, exist_ok=True)
    data = augment(train_data(), "train", FEATURES)
    if transform_path.exists():
        state = load_transform(transform_path)
    else:
        state = prepare_state(data)
        save_transform(state, transform_path)
    print("width", state["piecewise"], len(state["features"]))
    TMP.mkdir(parents=True, exist_ok=True)
    sizes = group_sizes(data.search_id)
    gain = normalized_gain(data.target.to_numpy(dtype=float), sizes)
    matrix_path = TMP/"train.npy"
    labels_path = TMP/"labels.npz"
    inputs = np.lib.format.open_memmap(matrix_path, mode="w+", dtype="float32",
                                       shape=(len(data), len(state["features"])))
    for i in range(0, len(data), 100000):
        inputs[i:i+100000] = encode(data.iloc[i:i+100000], state)
    inputs.flush()
    np.savez(labels_path, sizes=sizes, gain=gain)
    del data, inputs
    gc.collect()
    idx = torch.from_numpy(groups(np.repeat(np.arange(len(sizes)), sizes))).cuda()
    y = torch.tensor(gain, device="cuda", dtype=torch.float32)
    for name, architecture in CONFIG.items():
        if all((OUT/f"{name}-{seed}.pt").exists() for seed in SEEDS):
            print(name, "already trained")
            continue
        width = width_of(name, state)
        raw = np.load(matrix_path, mmap_mode="c")
        x = torch.from_numpy(np.ascontiguousarray(raw[:, :width])).cuda()
        del raw
        print(name, x.shape, idx.shape)
        for seed in SEEDS:
            path = OUT/f"{name}-{seed}.pt"
            if path.exists():
                continue
            check_space()
            model = fit_seed(x, y, idx, seed, architecture)
            tmp = path.with_suffix(".partial")
            with tmp.open("wb") as stream:
                torch.save(dict(name=name, seed=seed, width=width,
                                state={k: v.cpu() for k, v in model.state_dict().items()}), stream)
            tmp.replace(path)
            print("Saved", path)
            del model
            gc.collect()
        del x
        torch.cuda.empty_cache()
    del idx, y
    torch.cuda.empty_cache()
    for path in (matrix_path, labels_path):
        if path.exists():
            path.unlink()


def predict_weights(frame, folder=OUT):
    """Score augmented candidate rows with the serialized final PairNet seeds."""
    check_gpu()
    folder = Path(folder)
    state = load_transform(folder/"transform.npz")
    matrix = encode(frame, state)
    idx = torch.from_numpy(groups(frame.search_id)).cuda()
    keys = frame[KEYS].copy()
    scores = {}
    for name, architecture in CONFIG.items():
        width = width_of(name, state)
        x = torch.from_numpy(np.ascontiguousarray(matrix[:, :width])).cuda()
        predictions = []
        for seed in SEEDS:
            save = torch.load(folder/f"{name}-{seed}.pt", map_location="cpu", weights_only=True)
            if (save["name"], save["seed"], save["width"]) != (name, seed, width):
                raise ValueError("Unexpected PairNet parameters")
            model = architecture(width)
            model.load_state_dict(save["state"], strict=True)
            model.cuda()
            predictions.append(score_model(model, x, idx))
            del model
        avg = np.mean(predictions, axis=0)
        if not np.isfinite(avg).all():
            raise ValueError("Invalid PairNet predictions")
        scores[name] = avg
        del x
        torch.cuda.empty_cache()
    return keys, scores


def score_test():
    check_gpu()
    frame = augment(pd.read_parquet(CACHE/"test.parquet"), "test", FEATURES)
    keys, scores = predict_weights(frame)
    for name, values in scores.items():
        path = WORK/name/"test.parquet"
        if path.exists():
            cached = pd.read_parquet(path)
            if cached[KEYS].equals(keys) and np.array_equal(cached.score.to_numpy(), values):
                print("cached", path)
                continue
        save_frame(keys.assign(score=values), path)
        print("saved", path)


def oof_scores(fold, data=None):
    """Train chronological onehot/piecewise ensembles for one validation day."""
    check_gpu()
    paths = {name: WORK/name/f"{fold}.parquet" for name in CONFIG}
    if all(path.exists() for path in paths.values()):
        return
    if data is None:
        data = augment(train_data(), "train", FEATURES)
    day = int(fold)
    train = data[data.day < day].reset_index(drop=True)
    valid = data[data.day == day].reset_index(drop=True)
    if not valid[KEYS].equals(reference(str(day))[KEYS]):
        raise ValueError("PairNet holdout mismatch")
    state = prepare_state(train)
    x_train = encode(train, state)
    x_valid = encode(valid, state)
    sizes = group_sizes(train.search_id)
    gain = normalized_gain(train.target.to_numpy(dtype=float), sizes)
    y = torch.tensor(gain, device="cuda", dtype=torch.float32)
    idx = torch.from_numpy(groups(np.repeat(np.arange(len(sizes)), sizes))).cuda()
    valid_idx = torch.from_numpy(groups(valid.search_id)).cuda()
    keys = valid[KEYS].copy()
    for name, architecture in CONFIG.items():
        path = paths[name]
        if path.exists():
            continue
        width = width_of(name, state)
        x = torch.from_numpy(np.ascontiguousarray(x_train[:, :width])).cuda()
        vx = torch.from_numpy(np.ascontiguousarray(x_valid[:, :width])).cuda()
        predictions = []
        for seed in SEEDS:
            check_space()
            model = fit_seed(x, y, idx, seed, architecture)
            predictions.append(score_model(model, vx, valid_idx))
            del model
        avg = np.mean(predictions, axis=0)
        save_frame(keys.assign(score=avg), path)
        print("PairNet OOF", fold, name, len(avg))
        del x, vx
        gc.collect()
        torch.cuda.empty_cache()
    del x_train, x_valid, idx, valid_idx, y
    gc.collect()
    torch.cuda.empty_cache()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("step", choices=["train", "test", "oof"])
    p.add_argument("--folds", nargs="+", default=["2", "3", "4"])
    p.add_argument("--seed", type=int)
    args = p.parse_args()
    if args.step == "train":
        train_final()
    elif args.step == "test":
        score_test()
    else:
        data = augment(train_data(), "train", FEATURES)
        for fold in args.folds:
            oof_scores(fold, data)
