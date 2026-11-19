# Conformal open-set triage of zero-day attacks in IoT networks

![python](https://img.shields.io/badge/python-3.10%2B-3776AB)
![license](https://img.shields.io/badge/license-MIT-green)
![dataset](https://img.shields.io/badge/dataset-CICIoT2023-orange)
![status](https://img.shields.io/badge/paper-ICCIDA%202027%20submission-lightgrey)

Code, per-run results and figures for the paper

> **Silent, Mislabelled or Novel? Conformal Open-Set Triage of Zero-Day Attacks in IoT Networks**
> Nisarg K Chasmawala and Jatin Kumar (equal contribution), Birmingham City University.
> Submitted to the 5th International Conference on Computing, IoT and Data Analytics (ICCIDA 2027).

When an IoT intrusion detector meets an attack family it was never trained on, each flow of
that family ends in one of three ways: it passes silently as benign, it raises an alert
under the wrong known family, or it is flagged as novel. COAT (conformal open-set
triage) is a two-stage detector that

1. raises an alert only when a flow fails a conformal test against benign traffic, which
   keeps the expected benign false-alarm rate at or below a level `alpha` chosen in advance;
   the score is the larger of two tail ranks, one from a LightGBM classifier
   (`1 - p(benign | x)`) and one from the distance to the `k` nearest benign flows;
2. compares each alert with every known family through label-conditional (Mondrian)
   conformal p-values on nearest-neighbour distances, and flags the flow as novel when no
   family has a p-value above `beta`, so known attacks are called novel at most a fraction
   `beta` of the time.

## Window-scaled columns in CICIoT2023

CICIoT2023 summarises each flow over 100 packets for DDoS, DoS and Mirai and over 10
packets for all other traffic. Six columns scale with that window: `Number` is the window
length (100 in at least 99.4% of flood flows, never above 10 elsewhere),
`Tot sum` equals `AVG * Number`, and the four flag counts equal the flag shares times
`Number`. They mark floods by construction, so the main experiments use the other
31 features. Keeping all 37 features makes unseen floods look easier than they are
(see the last row of the table below). Details: `data/README.md`.

## Main results

CICIoT2023 (Merged01 to Merged03, 261,070 flows after capping), 31 window-invariant
features, each of the seven attack families held out in turn, 5 seeds (35 runs),
`alpha = 0.01`, `beta = 0.05`.

| | Result |
|---|---|
| Benign false-alarm rate of COAT at `alpha = 0.01` | 1.04% on average (0.80% to 1.22% per run) |
| Closed-set LightGBM benign false-alarm rate | 13.3% on average (4.1% to 15.0% across held-out families) |
| Unseen flood families (DDoS, DoS, Mirai) | COAT alerts on at least 95.9% of each family's flows on average (85.93% in the worst run) and flags 38%, 5% and 66% of DDoS, DoS and Mirai flows as novel; MSP and energy baselines flag at most 18.8% |
| Unseen low-rate families (Recon, Spoofing, Web, Brute force) at `alpha = 0.01` | 64% to 86% of their flows pass COAT silently; no calibrated score falls below 64.1% |
| Known attacks called novel by COAT | at most 2.4% |
| Mean AUROC, benign vs unseen family | COAT 0.922; supervised 0.913; kNN 0.885; autoencoder 0.882; Isolation Forest 0.857; MSP 0.461; energy 0.499 |
| Unseen low-rate flows alerted at a 1% / 5% / 10% budget | COAT 24% / 45% / 59%; best single score 21% / 44% / 59% |
| Scoring cost (one CPU thread) | 453 microseconds per flow |
| Same protocol with all 37 features | flood AUROC of the supervised, autoencoder, kNN and COAT scores 1.000 to 1.000; COAT flags 19% to 68% of unseen flood flows as novel |

Full tables are in `results/tables/` (all-feature run: `results/tables_full/`), per-run
outputs in `results/raw/` (`results/raw_full/`), figures in `results/figures/`.

![results](results/figures/fig_results.png)

## Reproduce

```bash
git clone https://github.com/nishu2402/conformal-zeroday-iot.git
cd conformal-zeroday-iot
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# put Merged01.csv, Merged02.csv and Merged03.csv (CICIoT2023 MERGED_CSV) in one folder
bash run_all.sh /path/to/MERGED_CSV
```

`run_all.sh` rebuilds the study table, checks the window-scaled columns, runs the 35
experiments with the window-invariant features and again with all features (about 70
minutes on a 2-core CPU), aggregates the results, measures latency, draws the figures and
writes the LaTeX numbers and tables used in the paper (`paper_numbers/`). See
`data/README.md` for the data source, file hashes and label counts.

## Repository layout

```
src/cotriage/
  data.py          loading, cleaning, family mapping, feature sets, fit/tune/cal/test splits
  scores.py        benign-referenced scaling, kNN (FAISS), Isolation Forest, autoencoder, LightGBM
  conformal.py     conformal and label-conditional p-values, tail-rank transform
  triage.py        closed-set, threshold open-set and two-stage conformal triage rules
  metrics.py       outcome shares and AUROC
scripts/
  prepare_data.py           build data/study.parquet and its manifest
  check_window_features.py  verify which columns scale with the packet window
  run_lofo.py               leave-one-family-out experiments (all systems, alphas and betas)
  aggregate.py              tables in results/tables/
  make_figures.py           figures in results/figures/
  latency.py                inference cost per flow
  unseen_attribution.py     which known family unseen flood flows are assigned to
  export_latex.py           numbers.tex and tables for the paper
tests/                      unit tests for the p-values, triage rules and feature sets
results/                    raw per-seed CSVs, aggregated tables and figures
.github/workflows/          runs the unit tests on every push
```

## Notes

* All one-class models, the supervised score and the combined score are calibrated on the
  same benign calibration flows (10,135 per run), so their false-alarm rates are
  directly comparable.
* The guarantee assumes that benign test traffic is exchangeable with the calibration
  flows. Under benign drift the calibration set has to be refreshed.
* Raw data is not redistributed; `data/study_manifest.json` lists hashes and label counts.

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

Please also cite the dataset: Neto, E.C.P., Dadkhah, S., Ferreira, R., et al.: 'CICIoT2023: A
real-time dataset and benchmark for large-scale attacks in IoT environment', Sensors, 2023,
23, (13), 5941.

## License

Code: MIT (see `LICENSE`). CICIoT2023 is distributed by the Canadian Institute for
Cybersecurity under its own terms.
