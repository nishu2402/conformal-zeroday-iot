# Conformal open-set triage of zero-day attacks in IoT networks

![python](https://img.shields.io/badge/python-3.13-3776AB)
![license](https://img.shields.io/badge/license-MIT-green)
![datasets](https://img.shields.io/badge/datasets-CICIoT2023%20%7C%20TON__IoT%20%7C%20UNSW--NB15-orange)
![status](https://img.shields.io/badge/paper-ICCIDA%202027%20submission-lightgrey)

Code, per-run results and figures for the paper

> **Silent, Mislabelled or Novel? Conformal Open-Set Triage of Zero-Day Attacks in IoT Networks**
> Nisarg K Chasmawala and Jatin Kumar (equal contribution), Birmingham City University.
> Submitted to the 5th International Conference on Computing, IoT and Data Analytics (ICCIDA 2027).

When an IoT intrusion detector meets an attack family it was never trained on, each flow of
that family ends in one of three ways: it passes silently as benign, it raises an alert
under the wrong known family, or it is flagged as novel. COAT (conformal open-set
triage) is a two-stage detector with a bound fixed in advance at each stage.

1. **Alert gate.** A flow raises an alert only when it fails a conformal test against benign
   traffic, so the expected benign false-alarm rate stays at or below `alpha`. The score is
   the larger of two tail ranks: one from a LightGBM classifier (`1 - p(benign | x)`) and one
   from the cosine distance to the `k` nearest benign flows in the embedding of a residual
   network trained with cross-entropy plus a supervised contrastive loss (JAX).
2. **Attribution.** Each alert is tested against every known family with label-conditional
   (Mondrian) conformal p-values. Per family, the nearest-neighbour distances in the raw
   feature space and in the embedding are joined by the same max-of-tail-ranks rule before
   calibration. If no family has a p-value above `beta`, the alert is flagged as novel, so a
   flow of a known family is called novel at most a fraction `beta` of the time.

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
| AUROC: LightGBM alone / deep kNN alone / LightGBM + raw kNN | 0.915 / 0.886 / 0.924 | 0.980 / 0.967 / 0.973 | 0.979 / 0.979 / 0.972 |
| Benign false-alarm rate of COAT (target 1%) | 0.95% | 0.94% | 1.04% |
| Benign false-alarm rate of the closed-set LightGBM | 13.2% | 1.2% | 13.1% |
| Unseen flows left silent: COAT | 45.8% | 40.1% | 22.9% |
| Unseen flows left silent: LightGBM gate / raw variant | 47.3% / 43.0% | 43.1% / 57.5% | 29.7% / 30.2% |
| Unseen flows flagged as novel by COAT | 21.2% | 44.6% | 9.4% |
| Known attacks called novel by COAT (bound 5%) | 2.9% | 3.2% | 0.7% |

Over all 125 (data set, family, seed) blocks, COAT has the best mean AUROC rank of the
twelve scores (1.97; next LightGBM 3.00). Friedman test: chi2 = 768.1,
p = 1.3e-157; Wilcoxon signed-rank tests with Holm correction, COAT against each other
score: largest adjusted p = 5.6e-06. Full tables are in `results/<dataset>/tables/`,
the tests in `results/summary/stats.json`, per-run outputs in `results/<dataset>/raw/`.

![false alarms and per-family outcomes](results/figures/fig_results.png)

(a) The benign false-alarm rate of COAT in every run at `alpha = 1%` (grey dots; black
diamond: mean; dashed line: the target). (b) to (d) What COAT does with the flows of each unseen family at
`alpha = 1%`, `beta = 5%` (blue: flagged as novel; orange: alerted with a wrong known family;
grey: silent). The black tick marks the share of the family's flows that the LightGBM gate
alone alerts on.

### More graphs

Share of unseen flows alerted against the benign false-alarm rate (means over families and
seeds; markers at `alpha = 1%`):

![trade-off](results/figures/fig_tradeoff.png)

False-alarm rate divided by `alpha` for every calibrated gate (1 means exactly on target):

![validity](results/figures/fig_validity.png)

AUROC of all twelve scores on the three data sets, and the Stage-2 view (how well each
attribution separates known attacks from unseen flows, and how many unseen flows it flags as
novel):

![auroc](results/figures/fig_auroc.png)

![stage 2](results/figures/fig_stage2.png)

Sensitivity to the number of neighbours `k`:

![k sensitivity](results/figures/fig_sensitivity.png)

## Reproduce

```bash
git clone https://github.com/nishu2402/conformal-zeroday-iot.git
cd conformal-zeroday-iot
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

bash run_all.sh /path/to/CICIoT2023/MERGED_CSV \
                /path/to/TON_IoT/Train_Test_Network.csv \
                /path/to/UNSW-NB15/UNSW_NB15_training-set.csv
```

`run_all.sh` rebuilds the three study tables, runs the artefact checks, the
125 leave-one-family-out runs and a CICIoT2023 comparison run with the window
columns kept (about 3 hours on a 2-core CPU), aggregates the results with the significance
tests, draws the figures, measures latency and writes the LaTeX numbers and tables used in
the paper (`paper_numbers/`). `data/README.md` gives the sources, hashes and counts.

## Repository layout

```
src/cotriage/
  data.py          CICIoT2023 loading, family mapping, window-scaled columns, splits
  datasets.py      leakage-controlled study tables for the three data sets
  scores.py        benign-referenced scaling, kNN (FAISS), Isolation Forest, autoencoder, LightGBM
  deep.py          residual encoder (cross-entropy + supervised contrastive loss), deep kNN, Mahalanobis
  conformal.py     conformal p-values and the tail-rank transform
  triage.py        closed-set, threshold open-set and two-stage conformal triage rules
  metrics.py       outcome shares, AUROC, macro-F1
scripts/
  prepare_datasets.py       build data/<dataset>.parquet and its manifest
  check_window_features.py  verify which CICIoT2023 columns scale with the packet window
  feature_probe.py          single-feature leakage probe for each data set
  run_lofo.py               leave-one-family-out experiments (all systems, alphas, betas)
  aggregate_all.py          tables per data set, Friedman and Wilcoxon-Holm tests
  make_figures.py           paper figure and five more graphs in results/figures/
  latency.py                inference cost per flow on one CPU core
  export_latex.py           numbers.tex and tables for the paper
run_experiments.sh          the experiment runs only
run_all.sh                  everything, from raw files to LaTeX numbers
tests/                      unit tests (p-values, triage rules, features, encoder, data rules)
results/                    per-seed CSVs, aggregated tables, figure
```

## Notes

* Every gate is calibrated on the same 10,000 benign calibration flows per run, so their
  false-alarm rates are directly comparable.
* The bounds assume that benign test traffic is exchangeable with the calibration flows.
  Under benign drift the calibration set has to be refreshed; the models need no retraining.
* A family with `n` calibration flows can only be rejected when `beta >= 1/(n+1)`.
* Raw data is not redistributed; `data/*_manifest.json` lists hashes and counts.

## Citation

```bibtex
@inproceedings{chasmawala2027coat,
  author    = {Chasmawala, Nisarg K. and Kumar, Jatin},
  title     = {Silent, Mislabelled or Novel? Conformal Open-Set Triage of Zero-Day Attacks in IoT Networks},
  booktitle = {5th International Conference on Computing, IoT and Data Analytics (ICCIDA 2027)},
  year      = {2027},
  note      = {Submitted. Both authors contributed equally}
}
```

Please also cite the data sets:

* Neto, E.C.P., Dadkhah, S., Ferreira, R., et al.: 'CICIoT2023: A real-time dataset and
  benchmark for large-scale attacks in IoT environment', Sensors, 2023, 23, (13), 5941.
* Moustafa, N.: 'A new distributed architecture for evaluating AI-based security systems at
  the edge: Network TON_IoT datasets', Sustainable Cities and Society, 2021, 72, 102994.
* Moustafa, N., Slay, J.: 'UNSW-NB15: A comprehensive data set for network intrusion
  detection systems (UNSW-NB15 network data set)'. Proc. MilCIS, 2015, pp. 1-6.

## License

Code: MIT (see `LICENSE`). The data sets are distributed by their authors under their own
terms (CICIoT2023: Canadian Institute for Cybersecurity; TON_IoT and UNSW-NB15: UNSW
Canberra, free for academic research).
