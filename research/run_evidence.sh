#!/usr/bin/env bash
set -euo pipefail
bash research/run.sh -m research.analyze
bash research/run.sh -m research.evidence
bash research/run.sh -m pytest -q
bash research/run.sh -m research.validate_demo
