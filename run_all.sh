#!/usr/bin/env bash
# Reproduce every number, table and figure in the paper.
# Usage: bash run_all.sh /path/to/CICIoT2023/MERGED_CSV
# Takes about 70 minutes on a 2-core laptop CPU (two full runs of 35 experiments each).
set -euo pipefail
DATA_DIR="${1:?give the folder that holds Merged01.csv, Merged02.csv and Merged03.csv}"
python scripts/prepare_data.py --data-dir "$DATA_DIR" --out data/study.parquet
python scripts/check_window_features.py --study data/study.parquet \
    --out results/tables/window_check.json

# Main protocol: the 31 window-invariant features.
python scripts/run_lofo.py --study data/study.parquet --seeds 0 1 2 3 4 \
    --feature-set invariant --out results/raw
python scripts/aggregate.py --raw results/raw --out results/tables
python scripts/latency.py --study data/study.parquet --feature-set invariant \
    --out results/tables/latency.json
python scripts/unseen_attribution.py --study data/study.parquet --seed 0 --feature-set invariant \
    --out results/tables/unseen_attribution.csv
python scripts/make_figures.py --raw results/raw --out results/figures

# Comparison: all 37 features, including the six window-scaled ones.
python scripts/run_lofo.py --study data/study.parquet --seeds 0 1 2 3 4 \
    --feature-set full --out results/raw_full
python scripts/aggregate.py --raw results/raw_full --out results/tables_full

python scripts/export_latex.py --tables results/tables --raw results/raw \
    --latency results/tables/latency.json --window-check results/tables/window_check.json \
    --compare-tables results/tables_full --compare-raw results/raw_full --out paper_numbers
python -m pytest -q tests
