#!/usr/bin/env bash
# Run every experiment in the paper (about 4 hours on a 2-core CPU). Seeds 0 and 1 also
# train the encoder with cross-entropy alone (--ce-seeds, default 0 1) to isolate the
# supervised contrastive loss.
set -euo pipefail
SEEDS="0 1 2 3 4"
for ds in unswnb15 toniot ciciot2023; do
  python scripts/run_lofo.py --dataset "$ds" --seeds $SEEDS --out "results/$ds/raw"
done
# CICIoT2023 with the six window-scaled columns kept (comparison run without the deep
# encoder). Only the flood families are held out: the window columns separate floods
# from all other traffic, so they cannot help with the low-rate families.
python scripts/run_lofo.py --dataset ciciot2023 --feature-set full --no-deep --seeds $SEEDS \
    --only DDoS DoS Mirai --out results/ciciot2023/raw_full
# Cross-data-set check: fit on TON_IoT, test on UNSW-NB15 and the reverse (19 shared features)
python scripts/cross_dataset.py --seeds $SEEDS --out results/cross
