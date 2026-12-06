#!/usr/bin/env bash
# Reproduce every number, table and figure in the paper.
#
# Usage:
#   bash run_all.sh /path/to/CICIoT2023/MERGED_CSV \
#                   /path/to/TON_IoT/Train_Test_Network.csv \
#                   /path/to/UNSW-NB15/UNSW_NB15_training-set.csv
#
# Takes about 4 hours on a 2-core laptop CPU (125 leave-one-family-out runs with the
# deep encoder and the post-hoc baselines, 15 runs of CICIoT2023 with all features and
# 10 cross-data-set runs). See data/README.md for
# where to get the three data sets and the hashes of the files used in the paper.
set -euo pipefail
CIC="${1:?give the folder that holds Merged01.csv, Merged02.csv and Merged03.csv}"
TON="${2:?give the path of TON_IoT Train_Test_Network.csv}"
UNSW="${3:?give the path of the UNSW-NB15 training-set CSV}"

# 1. Leakage-controlled study tables and manifests (data/<dataset>.parquet, *_manifest.json)
python scripts/prepare_datasets.py --dataset ciciot2023 --raw "$CIC"
python scripts/prepare_datasets.py --dataset toniot --raw "$TON"
python scripts/prepare_datasets.py --dataset unswnb15 --raw "$UNSW"

# 2. Artefact audit: window-scaled CICIoT2023 columns and a single-feature probe per data set
python scripts/check_window_features.py --study data/ciciot2023.parquet \
    --out results/ciciot2023/tables/window_check.json
for ds in ciciot2023 toniot unswnb15; do
  python scripts/feature_probe.py --dataset "$ds" --out "results/$ds/tables/feature_probe.csv"
done

# 3. Leave-one-family-out experiments (5 seeds each), then the all-feature comparison run
bash run_experiments.sh

# 4. Tables, significance tests, figures, latency and the LaTeX numbers used in the paper
python scripts/aggregate_all.py --results results
python scripts/make_figures.py --results results --out results/figures
for ds in ciciot2023 toniot unswnb15; do
  XLA_FLAGS="--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1" \
    python scripts/latency.py --dataset "$ds" --out "results/$ds/tables/latency.json"
done
python scripts/export_latex.py --results results --data data --out paper_numbers
python -m pytest -q tests
