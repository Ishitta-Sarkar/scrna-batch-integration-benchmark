#!/usr/bin/env bash
# Reproduce all results and figures from the public Figshare dataset.
set -euo pipefail
cd "$(dirname "$0")"
PYTHON="${PYTHON:-python3}"
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
export MPLBACKEND=Agg

"$PYTHON" scripts/01_download_data.py
"$PYTHON" scripts/02_dataset_qc.py
"$PYTHON" scripts/03_integration_benchmark.py
"$PYTHON" scripts/04_label_transfer.py
"$PYTHON" scripts/05_unseen_celltype_ablation.py
"$PYTHON" -m integration_bench.figures
