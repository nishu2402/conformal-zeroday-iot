# Data

The experiments use three public data sets. Raw data is **not** redistributed here;
`scripts/prepare_datasets.py` rebuilds each study table and writes a manifest
(`data/<dataset>_manifest.json`) with the SHA-256 of every source file, the rows removed
at each step, the final label counts and a hash of the final table.

| Data set | Source file(s) | Raw rows | Attack families |
|---|---|---:|---|
| CICIoT2023 (Neto et al., *Sensors* 23(13):5941, 2023) | `Merged01.csv` to `Merged03.csv` of the MERGED_CSV release | 2,158,185 | 7 (DDoS, DoS, Mirai, Recon, Spoofing, Web, BruteForce) |
| TON_IoT network (Moustafa, *Sustainable Cities and Society* 72:102994, 2021) | `Train_Test_Network.csv` | 461,043 | 9 (DDoS, DoS, Scanning, Backdoor, Injection, Password, Ransomware, XSS, MITM) |
| UNSW-NB15 (Moustafa and Slay, MilCIS 2015) | training partition (`UNSW_NB15_training-set.csv`) | 175,341 | 9 (DoS, Exploits, Generic, Fuzzers, Reconnaissance, Analysis, Backdoor, Shellcode, Worms) |

```bash
python scripts/prepare_datasets.py --dataset ciciot2023 --raw /path/to/MERGED_CSV
python scripts/prepare_datasets.py --dataset toniot     --raw /path/to/Train_Test_Network.csv
python scripts/prepare_datasets.py --dataset unswnb15   --raw /path/to/UNSW_NB15_training-set.csv
```

## Leakage control (same rules for all three)

1. Identifiers and free text are dropped: addresses, ports, timestamps, row ids, URIs,
   user agents, certificate subjects and DNS names (TON_IoT: `ts`, `src_ip`, `src_port`,
   `dst_ip`, `dst_port`, `dns_query`, `ssl_subject`, `ssl_issuer`, `http_uri`,
   `http_user_agent`; UNSW-NB15: `id`). They tie a flow to a testbed host or capture
   session rather than to its behaviour. The label columns are, of course, not features.
2. Rows with missing or infinite values are dropped.
3. Exact copies (same learning feature vector **and** same label) are reduced to one.
   A vector that occurs under several labels keeps one copy per label, because the
   classes genuinely overlap there; the manifests report how many such vectors exist.
4. Each attack label is capped at 10,000 rows and benign traffic at 50,000 rows
   (random sample, seed 2027).
5. Columns that separate classes because of how the data set was built are excluded from
   learning (`cotriage.datasets.ARTEFACT_COLS`); see the CICIoT2023 section below.
6. `scripts/feature_probe.py` fits, for every column, a decision tree that sees only that
   column, and reports its family macro-F1 and benign-vs-attack AUROC, so that any column
   that identifies the class almost on its own can be checked by hand.

| | CICIoT2023 | TON_IoT | UNSW-NB15 |
|---|---:|---:|---:|
| Raw rows | 2,158,185 | 461,043 | 175,341 |
| Rows with missing or infinite values | 44 | 0 | 0 |
| Exact copies removed | 737,732 | 274,041 | 68,547 |
| Vectors labelled both benign and attack | 46 | 151 | 229 |
| Rows in the study table | 260,233 | 102,945 | 89,224 |
| Learning features | 31 | 88 | 73 |

Categorical columns (TON_IoT: protocol, service, connection state, DNS, SSL and HTTP
fields; UNSW-NB15: `proto`, `service`, `state`) are one-hot encoded, keeping levels seen
at least 50 times (at most 15 per column) and pooling the rest as `other`.

## Provenance of the copies used for the paper

The official download areas were not reachable from the machine that ran the
experiments, so the files were taken from public copies and checked against published
counts.

* **CICIoT2023**: `github.com/ericshen48763/CICIoT2023_NTPU_NDAPAI`, commit `a2536751`,
  folder `Data/`, which stores each Merged file in four parts. The per-class counts of
  `Merged01` match, label for label, the counts published by a different project
  (`github.com/Pranusha29/IoT-Intrusion-Detection-System`,
  `results/class_distribution_Merged01.csv`). SHA-256 of the twelve parts are in
  `ciciot2023_manifest.json`. `prepare_datasets.py` accepts the original `MergedXX.csv`
  files or the split parts.
* **TON_IoT**: `github.com/PatrickYanZihui/TON_IOT_Intrusion_Detection`, commit `b95dbc38`,
  `rawDataSet/Train_Test_Network.csv` (SHA-256 `4c582e07...59b7`). A second, independent
  copy (`github.com/NedasN/AI-IoT-Intrusion-Detection-Model`, commit `5c768ed2`) parses to
  exactly the same 461,043 rows and 45 columns. Type counts: normal 300,000; backdoor, DDoS,
  DoS, injection, password, ransomware, scanning and XSS 20,000 each; MITM 1,043.
* **UNSW-NB15**: `github.com/notsodubeyous/IoT-Network-Intrusion-Detection-System-UNSW-NB15`,
  commit `1a5f864d`, `datasets/UNSW_NB15.csv` (SHA-256 `bec7dd5e...48fa`). Its 175,341 rows
  and category counts (Normal 56,000; Generic 40,000; Exploits 33,393; Fuzzers 18,184;
  DoS 12,264; Reconnaissance 10,491; Analysis 2,000; Backdoor 1,746; Shellcode 1,133;
  Worms 130) are those of the official training partition.

If you download the original files instead, compare the raw label counts with
`label_counts_raw` in the manifests; they should be identical.

## CICIoT2023: window-scaled columns

The dataset authors summarise each flow over a window of packets: 100 packets for DDoS,
DoS and Mirai and 10 packets for benign, Recon, spoofing, web and brute-force traffic
(Neto et al., 2023, Section 4). Six columns depend on that window:

| Column | Relation in every row of the study table |
|---|---|
| `Number` | the window length: 100 in at least 99.4% of each flood family's flows, never above 10 in other flows |
| `Tot sum` | `AVG * Number` |
| `ack_count`, `syn_count`, `fin_count`, `rst_count` | `ack_flag_number * Number` and so on |

These columns separate floods from all other traffic by construction, and a sensor that
uses one window length would never see that difference. They stay in the study table so
the effect can be measured, but the main experiments do not learn from them
(`--feature-set invariant`); `--feature-set full` keeps them. `LLC` (equal to `IPv`) and
`Tot size` (equal to `AVG`) duplicate another column in every row and are dropped.
`scripts/check_window_features.py` recomputes the table above.

Aziz et al. (*Electronics* 15(22):5421, 2026) exclude the inter-arrival time (`IAT`) of
the CICIoT2023 six-class release because it behaves like a capture timestamp. In the
MERGED_CSV files used here `IAT` takes small, flow-like values (benign median 0.0067)
rather than timestamp-like ones, and a tree that sees only `IAT` reaches a family
macro-F1 of 0.19 (see
`results/ciciot2023/tables/feature_probe.csv`), so it is kept.

## Final family counts

| CICIoT2023 | | TON_IoT | | UNSW-NB15 | |
|---|---:|---|---:|---|---:|
| Benign | 50,000 | Benign | 50,000 | Benign | 50,000 |
| DDoS | 102,399 | Injection | 10,000 | Fuzzers | 10,000 |
| DoS | 33,379 | DDoS | 10,000 | Exploits | 10,000 |
| Mirai | 30,000 | Password | 10,000 | Reconnaissance | 7,365 |
| Recon | 24,500 | XSS | 8,740 | Generic | 4,163 |
| Spoofing | 18,216 | DoS | 6,447 | DoS | 3,649 |
| Web | 1,136 | Scanning | 4,493 | Analysis | 1,437 |
| BruteForce | 603 | Backdoor | 1,966 | Backdoor | 1,392 |
| | | MITM | 1,039 | Shellcode | 1,091 |
| | | Ransomware | 260 | Worms | 127 |
