#!/usr/bin/env bash
# Generate the submission. Rebuilds any missing test caches from the trained
# weights, then exports and verifies submission/offline and submission/query-time.
set -euo pipefail
cd "$(dirname "$0")/.."
bash ml.sh -m src.predict
