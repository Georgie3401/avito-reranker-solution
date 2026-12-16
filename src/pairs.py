"""Stable mapping from the active training rows and all test rows to unique texts."""
import pandas as pd

from src.checkpoint import WORK, save_frame
from src.features import KEYS


def build():
    frames = []
    for split in ("train", "test"):
        columns = KEYS+["query", "title"]+(["target"] if split == "train" else [])
        frame = pd.read_csv(f"dataset/{split}.csv", usecols=columns,
                            dtype={k: "string" for k in KEYS})
        if split == "train":
            active = frame.groupby("search_id", sort=False).target.transform("max").gt(0)
            frame = frame.loc[active].drop(columns="target")
        for col in ("query", "title"):
            frame[col] = frame[col].fillna("").str.replace(r"\s+", " ", regex=True).str.strip()
        frames.append(frame)
    all_rows = pd.concat(frames, ignore_index=True)
    texts = all_rows[["query", "title"]].drop_duplicates(ignore_index=True)
    texts["pair"] = texts.index.astype("int32")
    for frame, split in zip(frames, ("train", "test")):
        mapped = frame.merge(texts, on=["query", "title"], how="left", validate="many_to_one")
        if mapped.pair.isna().any():
            raise ValueError("Missing query–title pair")
        save_frame(mapped[KEYS+["pair"]], WORK/f"{split}_map.parquet")
        print(split, len(mapped), mapped.pair.max()+1)
    save_frame(texts, WORK/"pairs.parquet")


if __name__ == "__main__":
    build()
