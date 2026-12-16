#!/usr/bin/env bash
# Recompute all trained weights (and dependent prediction caches) while keeping
# the existing deterministic feature/score caches under runtime/work/.
#
# Check inputs before removing weights and derived caches. Keep the previous
# submission until both replacements have passed verification.
set -euo pipefail
cd "$(dirname "$0")/.."

python -m src.preflight cached

echo "Removing weights and model-derived caches"
rm -rf weights
rm -rf runtime/work/rerank/oof
rm -rf runtime/work/rerank/onehot runtime/work/rerank/piecewise
rm -rf runtime/work/rerank/test_predictions
rm -rf runtime/work/rerank/dec14/objectives
rm -rf runtime/work/rerank/dec14/sets runtime/work/rerank/dec14/title_sets
rm -rf runtime/work/rerank/dec14/tokens runtime/work/rerank/dec14/batch
rm -rf runtime/work/rerank/repeat_fit
rm -f  runtime/work/rerank/dec14/browse/correction_*.parquet
rm -f  runtime/work/rerank/calibration/1.parquet
rm -f  runtime/work/rerank/train_title.parquet runtime/work/rerank/test_title.parquet

echo "=== train all final weights ==="
python -u -m src.train_all

echo "=== rebuild validation caches and evaluate ==="
python -u -m src.set_rank 2 3 4
python -u -m src.set_rank 2 3 4 --modes plain residual --prefix title_ --extra title
python -u -m src.rank_objectives 2 3 4 --methods xendcg xendcg2 list
python -u -m src.token_adjust 2 3 4 --alpha 80
python -u -m src.batch_rank --methods list binary soft cat --seeds 0 123 731 2026
python -u -m src.page_rank
python -u -m src.repeat_fit batch 4 --parts 1 --recent --valid-parts 3
python -u -m src.dec_release evaluate

echo "=== build test caches and export submission ==="
python -u -m src.predict

echo "Done: weights and prediction caches rebuilt from existing feature caches."
