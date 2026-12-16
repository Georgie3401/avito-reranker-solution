from pathlib import Path
import shutil

from src.paths import WORK


PAUSE = WORK/"PAUSE"


def check_space(required=0):
    free = shutil.disk_usage(".").free
    if PAUSE.exists():
        raise SystemExit("Paused at checkpoint. Remove PAUSE and rerun to resume.")
    if free < required + 5*1024**3:
        raise SystemExit(f"Stopped to keep a 5 GiB reserve ({free/1024**3:.2f} GiB free)")


def save_frame(frame, path):
    check_space(frame.memory_usage(deep=True).sum())
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".partial")
    frame.to_parquet(tmp, index=False, compression="zstd")
    tmp.replace(path)
