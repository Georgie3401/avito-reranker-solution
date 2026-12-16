#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")"
if [[ "${CONDA_DEFAULT_ENV:-}" == ML_env ]]; then
    py="$CONDA_PREFIX/bin/python"
else
    py="$HOME/miniconda3/envs/ML_env/bin/python"
fi
mkdir -p runtime/{tmp,cache,packages}
export TMPDIR="$PWD/runtime/tmp" XDG_CACHE_HOME="$PWD/runtime/cache"
export HF_HOME="$XDG_CACHE_HOME/huggingface" HF_HUB_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1
export CUDA_CACHE_PATH="$XDG_CACHE_HOME/cuda" TORCH_HOME="$XDG_CACHE_HOME/torch"
export TRITON_CACHE_DIR="$XDG_CACHE_HOME/triton" TORCHINDUCTOR_CACHE_DIR="$XDG_CACHE_HOME/inductor"
export TOKENIZERS_PARALLELISM=false
export MPLCONFIGDIR="$XDG_CACHE_HOME/matplotlib" PYTHONPATH="$PWD/runtime/packages:$PWD"
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=8
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1
exec "$py" -u "$@"
