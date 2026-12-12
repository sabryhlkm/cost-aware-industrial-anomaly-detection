#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export XDG_CACHE_HOME="$PWD/.runtime/cache"
export HF_HOME="$XDG_CACHE_HOME/huggingface"
export TORCH_HOME="$XDG_CACHE_HOME/torch"
export TMPDIR="$PWD/.runtime/tmp"
export PIP_NO_CACHE_DIR=1
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4
python3 -m venv .runtime/clean-venv
python=.runtime/clean-venv/bin/python
"$python" -m pip install --extra-index-url https://download.pytorch.org/whl/cu128 -r research/requirements-research.txt
"$python" -m pip check
"$python" -m research.run_experiment --output .runtime/reproduction
"$python" - <<'PY'
import numpy as np
import pandas as pd
for category in ('bottle','metal_nut','leather'):
  for model in ('baseline','patchcore'):
    for split in ('validation','test'):
        name = f'{model}_{split}.csv'
        expected = pd.read_csv(f'results/{category}/{name}')
        fresh = pd.read_csv(f'.runtime/reproduction/{category}/{name}')
        assert expected.sample_id.equals(fresh.sample_id)
        np.testing.assert_allclose(expected.score, fresh.score, rtol=1e-4, atol=1e-4)
        print(category, model, split, 'max absolute score difference', max(abs(expected.score-fresh.score)))
PY
