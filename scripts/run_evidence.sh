#!/usr/bin/env bash
set -euo pipefail
bash scripts/run.sh analyze.py
bash scripts/run.sh evidence.py
bash scripts/run.sh -m pytest -q
bash scripts/run.sh -m scripts.validate_demo
