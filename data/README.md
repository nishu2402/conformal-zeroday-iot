# Data

The experiments use **CICIoT2023** (Neto et al., *Sensors* 23(13):5941, 2023,
doi:10.3390/s23135941), released by the Canadian Institute for Cybersecurity at
the University of New Brunswick: <https://www.unb.ca/cic/datasets/iotdataset-2023.html>.

The raw data is **not** redistributed here. Rebuild the study table as follows.

## 1. Get the three MERGED_CSV files

From the dataset download area, folder `Dataset/CSV/MERGED_CSV/`, download

| File | Rows | Columns |
|---|---:|---:|
| `Merged01.csv` | 712,311 | 39 features + `Label` |
| `Merged02.csv` | 748,585 | 39 features + `Label` |
| `Merged03.csv` | 697,289 | 39 features + `Label` |
| **Total** | **2,158,185** | |

Put them in one folder. `scripts/prepare_data.py` also accepts copies that were
split into parts named `*Merged01_part1.csv`, `*Merged01_part2.csv`, and so on.

### Provenance of the copy used for the paper

The official download area was not reachable from the machine that ran the
experiments, so the three files were taken from a public copy that stores each
file in four parts:
`github.com/ericshen48763/CICIoT2023_NTPU_NDAPAI`, commit `a2536751`, folder `Data/`.

As an independent check, the per-class counts of `Merged01` computed from this copy
match, label for label, the counts published by a different project
(`github.com/Pranusha29/IoT-Intrusion-Detection-System`,
`results/class_distribution_Merged01.csv`). We could not compare the rows themselves
with the official files. SHA-256 hashes of the twelve part files:

```
551bdb4ac0fc23270eca4055a8270889c89aa70302a1d71273c34412f42766f1  Splited_Merged01_part1.csv
951a281b92780b8ffe58e0f86a727afd68499c34f336c590448ce751c2c7aca3  Splited_Merged01_part2.csv
c890290fd3d4541bca3bb5a6c17f8eb851cfb6086237f65849b1a07a883d3a24  Splited_Merged01_part3.csv
294677a921601eb371c8c03e769efa1307d8dfe983f73252e2bbd36ff5d89670  Splited_Merged01_part4.csv
2f0161dad296579a7afb6ca39a3715d0c1155008b20bf90db52c7f81f36534e7  Splited_Merged02_part1.csv
cd2d14f44fae1f67af35f427f99a635155cfffbb403de51173eb72cfdcde3079  Splited_Merged02_part2.csv
57c6b845c8749e804a4ecafaa97517ae97d53cfe4d9c655b67c958dc020bf30b  Splited_Merged02_part3.csv
1efc749fc770cd7f9d3cf75e8e10a07bbff440f2e32b8bb8f4c19914e7eb094c  Splited_Merged02_part4.csv
268409e9115cbef9b35c928864a7c8db7299771083e289a6f689a0030bb1c151  Splited_Merged03_part1.csv
9e356a6e1b00deb4a03bb18eaabe91f22a2dacf7622db54bda4fa9441a8c4c79  Splited_Merged03_part2.csv
883bf4128408034970a1b99a245c48beb903e5dc05e520a9e6c8c527f3703d80  Splited_Merged03_part3.csv
ad8989a0acb44d769d3f733d0a42feb60c545bc1d6205974d9fda1dae705d947  Splited_Merged03_part4.csv
```

If you download the original `MergedXX.csv` files instead, compare the per-label
counts with `raw_label_counts` in `study_manifest.json`; they should be identical.

## 2. Build the study table

```bash
python scripts/prepare_data.py --data-dir /path/to/MERGED_CSV --out data/study.parquet
```

This drops 44 rows with missing or infinite values and two columns that duplicate
another column in every row (`LLC` = `IPv`, `Tot size` = `AVG`), keeps at most
10,000 rows per attack label (fixed seed 2027) and all benign rows, and writes
`data/study.parquet` (261,070 rows, 37 features) plus `data/study_manifest.json`
(file hashes, raw and final label counts).

## 3. Window-scaled columns

The dataset authors summarise each flow over a window of packets: 100 packets for
DDoS, DoS and Mirai and 10 packets for benign, Recon, spoofing, web and brute-force
traffic (Neto et al., 2023, Section 4). Six columns of the study table depend on
that window:

| Column | Relation in every row of the study table |
|---|---|
| `Number` | the window length: 100 in at least 99.4% of flood flows, never above 10 in other flows |
| `Tot sum` | `AVG * Number` |
| `ack_count`, `syn_count`, `fin_count`, `rst_count` | `ack_flag_number * Number` and so on |

These columns separate floods from all other traffic by construction, and a sensor
that uses one window length would never see that difference. The main experiments
therefore drop them (`--feature-set invariant`, 31 features); `--feature-set full`
keeps all 37 for comparison. `scripts/check_window_features.py` recomputes the
table above and writes `results/tables/window_check.json`.

## Families

Labels are grouped into the seven attack families defined by the dataset authors:

| Family | Labels | Rows in study set |
|---|---|---:|
| DDoS | 12 `DDOS-*` labels | 102,399 |
| DoS | 4 `DOS-*` labels | 33,383 |
| Mirai | 3 `MIRAI-*` labels | 30,000 |
| Recon | 4 `RECON-*` labels and `VULNERABILITYSCAN` | 24,552 |
| Spoofing | `MITM-ARPSPOOFING`, `DNS_SPOOFING` | 18,323 |
| Web | `BROWSERHIJACKING`, `COMMANDINJECTION`, `SQLINJECTION`, `XSS`, `BACKDOOR_MALWARE`, `UPLOADING_ATTACK` | 1,136 |
| BruteForce | `DICTIONARYBRUTEFORCE` | 603 |
| Benign | `BENIGN` | 50,674 |
