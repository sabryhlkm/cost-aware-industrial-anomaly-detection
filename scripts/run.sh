#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p .runtime/{tmp,cache,logs}
export TMPDIR="$PWD/.runtime/tmp"
export XDG_CACHE_HOME="$PWD/.runtime/cache"
export HF_HOME="$PWD/.runtime/cache/huggingface"
export TORCH_HOME="$PWD/.runtime/cache/torch"
export MPLCONFIGDIR="$PWD/.runtime/cache/matplotlib"
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4
exec .venv/bin/python "$@"
