#!/usr/bin/env bash
# Full rebuild from raw CSVs: regenerate every feature/score cache and retrain
# all weights, then rebuild validation caches and export the submission.
#
# This deletes weights/, runtime/work/, and submission/ first. It takes many
# hours (dominated by frozen Qwen-8B NF4 scoring) and needs the GPU.
set -euo pipefail
cd "$(dirname "$0")/.."

echo "Removing trained weights, feature/prediction caches, and submission"
rm -rf weights runtime/work submission

echo "=== base features & context ==="
bash ml.sh -m src.features
bash ml.sh -m src.context

echo "=== pair mapping, lexical and market features ==="
bash ml.sh -m src.pairs
bash ml.sh -m src.lexical train
bash ml.sh -m src.lexical test
bash ml.sh -m src.competition train market
bash ml.sh -m src.competition test market

echo "=== frozen Qwen 0.6B scores ==="
bash ml.sh -m src.neural --model qwen --split train
bash ml.sh -m src.neural --model qwen --split test
bash ml.sh -m src.competition train qwen
bash ml.sh -m src.competition test qwen

echo "=== frozen BGE scores ==="
bash ml.sh -m src.neural --model bge --split train
bash ml.sh -m src.neural --model bge --split test
bash ml.sh -m src.competition train bge
bash ml.sh -m src.competition test bge

echo "=== Qwen 8B NF4 full-text features ==="
bash ml.sh -m src.fulltext qwen8 train --batch 32
bash ml.sh -m src.fulltext qwen8 test --batch 32

echo "=== band features ==="
bash ml.sh -m src.band train test

echo "=== repeat feature blocks ==="
bash ml.sh -m src.repeats train --parts 3
bash ml.sh -m src.repeats train --parts 1

echo "=== browsing / links features ==="
bash ml.sh -m src.browsing train --days 1 2 3 4 --parts 1 3
bash ml.sh -m src.browsing train --days 4 --parts 3 --seeds 123 731 2026
bash ml.sh -m src.browsing test --days 8 9 10 11 12 --parts 1
bash ml.sh -m src.impressions train --days 3 4 --parts 1
bash ml.sh -m src.impressions train --days 4 --parts 3
bash ml.sh -m src.impressions train --days 4 --parts 3 --seeds 123 731 2026
bash ml.sh -m src.impressions test --days 8 9 10 11 12 --parts 1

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

echo "Done: weights/, runtime/work/, and submission/ rebuilt from raw CSVs."
