# COAT: a two-stage conformal framework for zero-day intrusion detection in IoT networks

![python](https://img.shields.io/badge/python-3.13-3776AB)
![license](https://img.shields.io/badge/license-MIT-green)
![datasets](https://img.shields.io/badge/datasets-CICIoT2023%20%7C%20TON__IoT%20%7C%20UNSW--NB15-orange)
![status](https://img.shields.io/badge/paper-ICCIDA%202027%20submission-lightgrey)

Code, per-run results and figures for the paper

> **COAT: A Two-Stage Conformal Framework for Zero-Day Intrusion Detection in IoT Networks**
> Nisarg K Chasmawala, Jatin Kumar and Santhakumar Parivallal (equal contribution), and
> Mohamed Ihmeida, Birmingham City University.
> Submitted to the 5th International Conference on Computing, IoT and Data Analytics (ICCIDA 2027).

When an IoT intrusion detector meets an attack family it was never trained on, each flow of
that family ends in one of three ways: it passes silently as benign, it raises an alert
under the wrong known family, or it is flagged as novel. COAT (conformal open-set triage)
is a two-stage detector with an error rate fixed in advance at each stage.

1. Stage 1, the alert gate: a flow raises an alert only when it fails a conformal test against benign
   traffic, so the expected benign false-alarm rate stays at or below `alpha`. The score is
   the larger of two tail ranks: one from a LightGBM classifier (`1 - p(benign | x)`) and one
   from the cosine distance to the `k` nearest benign flows in the embedding of a residual
   network trained with cross-entropy plus a supervised contrastive loss (JAX).
2. Stage 2, attribution among alerts: each alert is tested against every known family with
   label-conditional conformal p-values. Each family is calibrated only on its calibration
   flows that the gate alerts at the same `alpha`, so the bound holds among alerts: an
   alerted flow of a known family is called novel with probability at most `beta`. Per
   family, nearest-neighbour distances in the raw features and in the embedding are joined
   by the same max-of-tail-ranks rule before calibration. If no family has a p-value above
   `beta`, the alert is flagged as novel.

## Data and leakage control

Three public data sets, each attack family held out in turn, five seeds:
25 held-out families and 125 runs in all. The same rules apply to every data set:
identifiers and free text are dropped, exact copies (same feature vector and label) are
removed, attack labels are capped at 10,000 flows and benign traffic at 50,000, and
columns that separate classes by construction are excluded (the six window-scaled
CICIoT2023 columns; see `data/README.md`). A single-feature probe
(`scripts/feature_probe.py`) checks that no remaining column identifies the family alone.

| Data set | Raw rows | Exact copies removed | Study rows | Features | Attack families |
|---|---:|---:|---:|---:|---:|
| CICIoT2023 | 2,158,185 | 737,732 (34%) | 260,233 | 31 | 7 |
| TON_IoT | 461,043 | 274,041 (59%) | 102,945 | 88 | 9 |
| UNSW-NB15 | 175,341 | 68,547 (39%) | 89,224 | 73 | 9 |

## Main results

`alpha = 0.01`, `beta = 0.05`; means over held-out families and seeds.

| | CICIoT2023 | TON_IoT | UNSW-NB15 |
|---|---:|---:|---:|
| AUROC, benign vs unseen family: COAT | 0.920 | 0.984 | 0.984 |
| AUROC: LightGBM gate / deep kNN / LightGBM + raw kNN | 0.915 / 0.886 / 0.924 | 0.980 / 0.967 / 0.973 | 0.979 / 0.979 / 0.972 |
| AUROC: ODIN / ReAct / OpenMax on the encoder | 0.370 / 0.412 / 0.465 | 0.704 / 0.756 / 0.895 | 0.958 / 0.949 / 0.952 |
| Benign false-alarm rate of COAT (target 1%) | 0.95% | 0.94% | 1.04% |
| Benign false-alarm rate of the closed-set LightGBM | 13.2% | 1.2% | 13.1% |
| Unseen flows missed: COAT | 45.8% | 40.1% | 22.9% |
| Unseen flows missed: LightGBM gate / LightGBM + raw kNN | 47.3% / 43.0% | 43.1% / 57.5% | 29.7% / 30.2% |
| Unseen flows flagged as novel: COAT / LightGBM + raw kNN | 20.0% / 20.6% | 46.1% / 30.2% | 8.8% / 9.5% |
| Alerted known attacks called novel by COAT (bound 5%) | 2.8% | 3.7% | 0.8% |
| Stage 2 AUROC, alerted known attacks vs alerted unseen flows | 0.779 | 0.907 | 0.616 |

Over all 125 (data set, family, seed) blocks, COAT has the best mean AUROC rank of the
thirteen scores, 1.92 against 2.93 for the LightGBM gate. Friedman test: chi2 = 855.2,
p < 1e-174; Wilcoxon signed-rank tests with Holm correction, COAT against each other
score: every adjusted p < 1e-5. Full tables are in `results/<dataset>/tables/`,
the tests in `results/summary/stats.json`, per-run outputs in `results/<dataset>/raw/`.

![per-family outcomes](results/figures/fig_results.png)

What COAT does with the flows of each unseen family at `alpha = 1%`, `beta = 5%` on
(a) CICIoT2023, (b) TON_IoT and (c) UNSW-NB15 (blue: flagged as novel; orange: alerted with a
wrong known family; grey: missed). Where it fits, a label names the known family that received
most of the wrong-family alerts. The black tick marks the share of the family's flows that the
LightGBM gate alone alerts on.

![alpha and beta](results/figures/fig_alpha_beta.png)

Effect of the two levels: (a) unseen flows (solid) and benign flows (dotted) alerted against
`alpha` (`beta = 5%`), with the target `alpha` dashed; (b) unseen flows (solid) and alerted
known attacks (dotted) flagged novel against `beta` (`alpha = 1%`), with the bound dashed.

### Cross-data-set check

TON_IoT and UNSW-NB15 are mapped onto 19 shared connection features. Models are fitted on one
data set with every family known, and every attack of the other is unseen, with 5 seeds
per direction. With Stage 1 calibrated on source benign flows, COAT alerted at `alpha = 1%` on
71.1% of UNSW-NB15 benign flows (TON_IoT to UNSW-NB15) and 88.5% of
TON_IoT benign flows (UNSW-NB15 to TON_IoT); a classifier separated the two networks' benign
flows with an AUROC of 1.000. Recalibrating Stage 1 on target benign flows, without
retraining, brought false alarms back to 1.01% and 0.93%. Detection did
not carry over: target attacks scored an AUROC of 0.325 and 0.383 against
target benign flows, so a new network needs models trained on its own traffic.

![cross-data-set](results/figures/fig_cross.png)

### More graphs

Known family named by COAT's wrong-family alerts (share of each unseen family's flows):

![confusion](results/figures/fig_confusion.png)

Share of unseen flows alerted against the benign false-alarm rate (means over families and
seeds; markers at `alpha = 1%`):

![trade-off](results/figures/fig_tradeoff.png)

False-alarm rate divided by `alpha` for six of the eight calibrated gates (1 means exactly on target):

![validity](results/figures/fig_validity.png)

AUROC of every score on the three data sets, including ODIN, ReAct and OpenMax on the same
encoder, and the Stage-2 view (how well each attribution separates alerted known attacks
from alerted unseen flows, and how many unseen flows it flags as novel):

![auroc](results/figures/fig_auroc.png)

![stage 2](results/figures/fig_stage2.png)

Sensitivity to the number of neighbours `k`:

![k sensitivity](results/figures/fig_sensitivity.png)

## Model settings

The settings were fixed before any run and are the same for every data set (Section 4.2 of the
paper; defaults in `src/cotriage/`).

| Model | Settings |
|---|---|
| LightGBM (`scores.py`) | at most 400 trees, learning rate 0.1, 63 leaves, row and feature sampling 0.8, balanced class weights, early stopping after 30 rounds on the tuning split |
| Encoder (`deep.py`) | 256-unit input layer, two residual blocks of width 256, dropout 0.1, 64-dimensional embedding, linear head; AdamW, learning rate 1e-3 with cosine decay, weight decay 1e-4; 12 epochs of 60,000 flows in class-balanced batches of about 512; cross-entropy plus supervised contrastive loss with temperature 0.1 and equal weights |
| kNN scores | k = 10 |
| Isolation Forest | 200 trees |
| Autoencoder | hidden layers of 32, 12 and 32 units, batch 256, learning rate 1e-3, early stopping |
| ODIN / ReAct / OpenMax (`deep.py`, `ood.py`) | temperature 1000 with the input step chosen on known tuning flows / activations clipped at their 90th percentile on the fitting split / Weibull tail of 20 |

## Reproduce

```bash
git clone https://github.com/nishu2402/conformal-zeroday-iot.git
cd conformal-zeroday-iot
python3.13 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

bash run_all.sh /path/to/CICIoT2023/MERGED_CSV \
                /path/to/TON_IoT/Train_Test_Network.csv \
                /path/to/UNSW-NB15/UNSW_NB15_training-set.csv
```

`run_all.sh` rebuilds the three study tables, runs the artefact checks, the
125 leave-one-family-out runs (seeds 0 and 1 also train a cross-entropy-only encoder),
a CICIoT2023 comparison run with the window columns kept and the cross-data-set check
(about 4 hours on a 2-core CPU), aggregates the results with the significance tests, draws
the figures, measures latency and writes the LaTeX numbers and tables used in the paper
(`paper_numbers/`). `data/README.md` gives the sources, hashes and counts.

The pinned numpy needs Python 3.12 or newer; the paper used 3.13. On a Mac, the system
`python3` is often older, so install Python 3.13 first (python.org or `brew install python@3.13`).
In VS Code, run "Python: Select Interpreter" and pick `.venv/bin/python`; the repository's
`.vscode/settings.json` makes it the default for new workspaces. With another interpreter
selected, Pylance reports `numpy` and `pandas` as unresolved imports.

## Repository layout

```
src/cotriage/
  data.py          CICIoT2023 loading, family mapping, window-scaled columns, splits
  datasets.py      leakage-controlled study tables for the three data sets
  scores.py        benign-referenced scaling, kNN (FAISS), Isolation Forest, autoencoder, LightGBM
  deep.py          residual encoder (cross-entropy + supervised contrastive loss), deep kNN,
                   Mahalanobis, ODIN
  ood.py           ReAct and OpenMax
  conformal.py     conformal p-values and the tail-rank transform
  triage.py        closed-set, threshold open-set and two-stage conformal triage rules
  metrics.py       outcome shares, AUROC, macro-F1
scripts/
  prepare_datasets.py       build data/<dataset>.parquet and its manifest
  check_window_features.py  verify which CICIoT2023 columns scale with the packet window
  feature_probe.py          single-feature leakage probe for each data set
  run_lofo.py               leave-one-family-out experiments (all systems, alphas, betas)
  cross_dataset.py          TON_IoT to UNSW-NB15 and back on 19 shared features
  aggregate_all.py          tables per data set, Friedman and Wilcoxon-Holm tests
  make_figures.py           paper figures and the other graphs in results/figures/
  latency.py                inference cost per flow on one CPU core
  export_latex.py           numbers.tex and tables for the paper
run_experiments.sh          the experiment runs only
run_all.sh                  everything, from raw files to LaTeX numbers
tests/                      unit tests (p-values, triage rules, features, encoder, data rules,
                            post-hoc baselines, Stage 2 calibrated on alerts)
results/                    per-seed CSVs, aggregated tables, figures
```

## Notes

* Every gate is calibrated on the same 10,000 benign calibration flows per run, so their
  false-alarm rates are directly comparable.
* The bounds assume that calibration and test flows are exchangeable. Splits are random
  within each data set; a time-ordered split would be a stricter test. Under benign drift the
  calibration set has to be refreshed; the models need no retraining for the false-alarm
  bound, but the cross-data-set check shows that detection does not carry over to a new
  network.
* With `n` alerted calibration flows a family can be rejected only when `beta >= 1/(n+1)`
  (at least 19 flows at `beta = 5%`).
* Raw data is not redistributed; `data/*_manifest.json` lists hashes and counts.

## Citation

```bibtex
@inproceedings{chasmawala2027coat,
  author    = {Chasmawala, Nisarg K. and Kumar, Jatin and Parivallal, Santhakumar and Ihmeida, Mohamed},
  title     = {{COAT}: A Two-Stage Conformal Framework for Zero-Day Intrusion Detection in {IoT} Networks},
  booktitle = {5th International Conference on Computing, IoT and Data Analytics (ICCIDA 2027)},
  year      = {2027},
  note      = {Submitted. The first three authors contributed equally}
}
```

Please also cite the data sets:

* Neto, E.C.P., Dadkhah, S., Ferreira, R., et al.: 'CICIoT2023: A real-time dataset and
  benchmark for large-scale attacks in IoT environment', Sensors, 2023, 23, (13), 5941.
* Moustafa, N.: 'A new distributed architecture for evaluating AI-based security systems at
  the edge: Network TON_IoT datasets', Sustainable Cities and Society, 2021, 72, 102994.
* Moustafa, N., Slay, J.: 'UNSW-NB15: A comprehensive data set for network intrusion
  detection systems (UNSW-NB15 network data set)'. Proc. MilCIS, 2015, pp. 1-6.

## Licence

Code: MIT (see `LICENSE`). The data sets are distributed by their authors under their own
terms (CICIoT2023: Canadian Institute for Cybersecurity; TON_IoT and UNSW-NB15: UNSW
Canberra, free for academic research).
