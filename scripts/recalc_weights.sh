#!/usr/bin/env bash
# Recompute all trained weights (and dependent prediction caches) while keeping
# the existing deterministic feature/score caches under runtime/work/.
#
# Deletes weights/, submission/, and every model-derived cache, then retrains
# from the cached features. Much faster than train_from_scratch.sh (no frozen
# reranker scoring), but still needs the GPU for the model stages.
set -euo pipefail
cd "$(dirname "$0")/.."

echo "Removing weights and all model-derived caches"
rm -rf weights submission
rm -rf runtime/work/rerank/oof
rm -rf runtime/work/rerank/onehot runtime/work/rerank/piecewise
rm -rf runtime/work/rerank/test_predictions
rm -rf runtime/work/rerank/dec14/objectives
rm -rf runtime/work/rerank/dec14/sets runtime/work/rerank/dec14/title_sets
rm -rf runtime/work/rerank/dec14/tokens runtime/work/rerank/dec14/batch
rm -rf runtime/work/rerank/dec14/repeat_fit
rm -f  runtime/work/rerank/dec14/browse/correction_*.parquet
rm -f  runtime/work/rerank/calibration/1.parquet
rm -f  runtime/work/rerank/train_title.parquet runtime/work/rerank/test_title.parquet

echo "=== train all final weights ==="
bash ml.sh -m src.train_all

echo "=== rebuild validation caches and evaluate ==="
bash ml.sh -m src.set_rank 2 3 4
bash ml.sh -m src.set_rank 2 3 4 --modes plain residual --prefix title_ --extra title
bash ml.sh -m src.rank_objectives 2 3 4 --methods xendcg xendcg2 list
bash ml.sh -m src.token_adjust 2 3 4 --alpha 80
bash ml.sh -m src.batch_rank --methods list binary soft cat --seeds 0 123 731 2026
bash ml.sh -m src.page_rank
bash ml.sh - <<'PY'
from src.repeat_fit import run
run([4], "batch", parts=1, recent=True, valid_parts=3)
PY
bash ml.sh -m src.dec_release evaluate

echo "=== build test caches and export submission ==="
bash ml.sh -m src.predict

echo "Done: weights and prediction caches rebuilt from existing feature caches."
