#!/usr/bin/env bash
# Full rebuild from raw CSVs: regenerate every feature/score cache and retrain
# all weights, then rebuild validation caches and export the submission.
#
# After checking inputs, remove weights/ and runtime/work/. Keep the previous
# submission until both replacements have passed verification.
set -euo pipefail
cd "$(dirname "$0")/.."

python -m src.preflight scratch

echo "Removing trained weights and feature/prediction caches"
rm -rf weights runtime/work

echo "=== base features & context ==="
python -u -m src.features
python -u -m src.context

echo "=== pair mapping, lexical and market features ==="
python -u -m src.pairs
python -u -m src.lexical train
python -u -m src.lexical test
python -u -m src.competition train market
python -u -m src.competition test market

echo "=== frozen Qwen 0.6B scores ==="
python -u -m src.neural --model qwen --split train
python -u -m src.neural --model qwen --split test
python -u -m src.competition train qwen
python -u -m src.competition test qwen

echo "=== frozen BGE scores ==="
python -u -m src.neural --model bge --split train
python -u -m src.neural --model bge --split test
python -u -m src.competition train bge
python -u -m src.competition test bge

echo "=== Qwen 8B NF4 full-text features ==="
python -u -m src.fulltext qwen8 train --batch 32
python -u -m src.fulltext qwen8 test --batch 32

echo "=== band features ==="
python -u -m src.band train test

echo "=== repeat feature blocks ==="
python -u -m src.repeats train --parts 3
python -u -m src.repeats train --parts 1

echo "=== browsing / links features ==="
python -u -m src.browsing train --days 1 2 3 4 --parts 1 3
python -u -m src.browsing train --days 4 --parts 3 --seeds 123 731 2026
python -u -m src.browsing test --days 8 9 10 11 12 --parts 1
python -u -m src.impressions train --days 3 4 --parts 1
python -u -m src.impressions train --days 4 --parts 3
python -u -m src.impressions train --days 4 --parts 3 --seeds 123 731 2026
python -u -m src.impressions test --days 8 9 10 11 12 --parts 1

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

echo "Done: weights/, runtime/work/, and submission/ rebuilt from raw CSVs."
