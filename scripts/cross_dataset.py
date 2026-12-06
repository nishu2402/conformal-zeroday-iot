"""Cross-data-set check: train COAT on one network, test it on another.

TON_IoT and UNSW-NB15 both describe connections with comparable counters, so they can
share one feature space (CICIoT2023 summarises packet windows and has no per-direction
byte counts, so it cannot be mapped onto the other two without invented features):

  duration (s), packets and IP-level bytes in each direction, mean packet size in each
  direction, packet rate, protocol (tcp, udp, other), service (dns, http, ssl, ftp,
  none, other), HTTP transaction depth and response body length.

Every attack family of the source data set is known; every attack in the target data
set is unseen. Models are fitted on the source only. Stage 1 is then calibrated either
on source benign flows (no change) or on a fresh sample of target benign flows (the
models are not retrained), and Stage 2 on the source families' gated calibration flows.

Output: results/cross/cross_seed{S}.csv and cross_family_seed{S}.csv

Usage:
    python scripts/cross_dataset.py --seeds 0 1 2 3 4 --out results/cross
"""

import argparse
import os
import sys
import time

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from cotriage.conformal import TailRank, conformal_pvalues  # noqa: E402
from cotriage.data import LABEL_COL, assign_splits  # noqa: E402
from cotriage.deep import ContrastiveEncoder, DeepKNN  # noqa: E402
from cotriage.metrics import auroc  # noqa: E402
from cotriage.scores import BenignScaler, ClosedSetLGBM, KNNScore  # noqa: E402
from cotriage.triage import BENIGN, NOVEL, gated  # noqa: E402

ALPHAS = [0.005, 0.01, 0.02, 0.05]
MAIN_ALPHA, MAIN_BETA = 0.01, 0.05
FEATS = ["duration", "src_pkts", "dst_pkts", "src_bytes", "dst_bytes", "src_mean", "dst_mean",
         "rate", "proto_tcp", "proto_udp", "proto_other", "svc_dns", "svc_http", "svc_ssl",
         "svc_ftp", "svc_none", "svc_other", "trans_depth", "resp_body_len"]


def _common(dur, sp, dp, sb, db, tcp, udp, svc, depth, body):
    out = pd.DataFrame({"duration": dur, "src_pkts": sp, "dst_pkts": dp, "src_bytes": sb, "dst_bytes": db})
    out["src_mean"] = np.where(sp > 0, sb / np.maximum(sp, 1), 0.0)
    out["dst_mean"] = np.where(dp > 0, db / np.maximum(dp, 1), 0.0)
    out["rate"] = np.where(dur > 0, np.maximum(sp + dp - 1, 0) / np.where(dur > 0, dur, 1), 0.0)
    out["proto_tcp"], out["proto_udp"] = tcp, udp
    out["proto_other"] = 1.0 - tcp - udp
    for k, v in svc.items():
        out[f"svc_{k}"] = v
    out["svc_other"] = 1.0 - sum(svc.values())
    out["trans_depth"], out["resp_body_len"] = depth, body
    return out


def harmonise(ds: str) -> pd.DataFrame:
    df = pd.read_parquet(os.path.join("data", f"{ds}.parquet"))
    g = lambda c: df[c].to_numpy(dtype=np.float64) if c in df else np.zeros(len(df))  # noqa: E731
    if ds == "toniot":
        svc = {"dns": g("service=dns"), "http": g("service=http"), "ssl": g("service=ssl"),
               "ftp": g("service=ftp"), "none": g("service=-")}
        out = _common(g("duration"), g("src_pkts"), g("dst_pkts"), g("src_ip_bytes"), g("dst_ip_bytes"),
                      g("proto=tcp"), g("proto=udp"), svc, g("http_trans_depth"), g("http_response_body_len"))
    elif ds == "unswnb15":
        svc = {"dns": g("service=dns"), "http": g("service=http"), "ssl": g("service=ssl"),
               "ftp": g("service=ftp") + g("service=ftp-data"), "none": g("service=-")}
        out = _common(g("dur"), g("spkts"), g("dpkts"), g("sbytes"), g("dbytes"),
                      g("proto=tcp"), g("proto=udp"), svc, g("trans_depth"), g("response_body_len"))
    else:
        raise ValueError(ds)
    out["family"] = df["family"].to_numpy()
    out[LABEL_COL] = df[LABEL_COL].to_numpy()
    return out


def run(src: str, tgt: str, S: pd.DataFrame, T: pd.DataFrame, seed: int, k: int = 10):
    t0 = time.time()
    XS, XT = S[FEATS].to_numpy(np.float32), T[FEATS].to_numpy(np.float32)
    famS, famT = S["family"].to_numpy(), T["family"].to_numpy()
    spS, spT = assign_splits(S[LABEL_COL].to_numpy(), seed), assign_splits(T[LABEL_COL].to_numpy(), seed)
    benS, benT = famS == "Benign", famT == "Benign"
    fit, tune, cal, test = (spS == s for s in ("fit", "tune", "cal", "test"))
    attacks = [f for f in sorted(set(famS)) if f != "Benign"]

    scaler = BenignScaler().fit(XS[benS & fit])
    ZS, ZT = scaler.transform(XS), scaler.transform(XT)
    clf = ClosedSetLGBM(seed).fit(XS[fit], famS[fit], XS[tune], famS[tune])
    classes = list(clf.classes_)
    b_idx = classes.index("Benign")
    probS = ClosedSetLGBM.softmax(clf.raw(XS))
    probT = ClosedSetLGBM.softmax(clf.raw(XT))
    enc = ContrastiveEncoder(seed=seed).fit(ZS[fit], famS[fit])
    ES, ET = enc.transform(ZS), enc.transform(ZT)
    dk = DeepKNN(k).fit(ES[benS & fit])
    sdS, sdT = dk.score(ES), dk.score(ET)
    tb = benS & tune
    g_sup, g_dk = TailRank(1.0 - probS[tb, b_idx]), TailRank(sdS[tb])
    coatS = np.maximum(g_sup(1.0 - probS[:, b_idx]), g_dk(sdS))
    coatT = np.maximum(g_sup(1.0 - probT[:, b_idx]), g_dk(sdT))

    # Stage-2 scores of every source family (raw and embedding kNN joined by tail ranks)
    s2S, s2T = {}, {}
    for f in attacks:
        rk = KNNScore(k).fit(ZS[(famS == f) & fit])
        dkf = DeepKNN(k).fit(ES[(famS == f) & fit])
        rS, rT, eS, eT = rk.score(ZS), rk.score(ZT), dkf.score(ES), dkf.score(ET)
        tf = (famS == f) & tune
        tr, te = TailRank(rS[tf]), TailRank(eS[tf])
        s2S[f], s2T[f] = np.maximum(tr(rS), te(eS)), np.maximum(tr(rT), te(eT))

    # How far apart are the two networks? A classifier that tells source benign flows from
    # target benign flows (trained on the fit splits, scored on the test splits)
    from sklearn.ensemble import HistGradientBoostingClassifier
    dom = HistGradientBoostingClassifier(random_state=seed, max_iter=200)
    Xd = np.vstack([ZS[benS & fit], ZT[benT & (spT == "fit")]])
    yd = np.r_[np.zeros((benS & fit).sum()), np.ones((benT & (spT == "fit")).sum())]
    dom.fit(Xd, yd)
    domain_auroc = auroc(dom.predict_proba(ZS[benS & test])[:, 1], dom.predict_proba(ZT[benT & (spT == "test")])[:, 1])

    tgt_test, tgt_cal = spT == "test", spT == "cal"
    Tb, Ta = benT & tgt_test, (~benT) & tgt_test
    rows, fam_rows = [], []
    aur = auroc(coatT[Tb], coatT[Ta])
    pred_T = probT.argmax(axis=1)
    cs_fpr, cs_alert = float((pred_T[Tb] != b_idx).mean()), float((pred_T[Ta] != b_idx).mean())
    src_fpr_in = None
    for calname, cal_scores in (("source", coatS[benS & cal]), ("target", coatT[benT & tgt_cal])):
        pT = conformal_pvalues(cal_scores, coatT)
        pS = conformal_pvalues(cal_scores, coatS)
        for alpha in ALPHAS:
            row = dict(src=src, tgt=tgt, seed=seed, calibration=calname, alpha=alpha,
                       benign_fpr=float((pT[Tb] <= alpha).mean()),
                       attack_alert=float((pT[Ta] <= alpha).mean()), auroc=aur,
                       closedset_fpr=cs_fpr, closedset_alert=cs_alert, domain_auroc=domain_auroc,
                       n_target_cal_benign=int((benT & tgt_cal).sum()))
            if calname == "source":
                row["source_benign_fpr"] = float((pS[benS & test] <= alpha).mean())
            if alpha == MAIN_ALPHA:
                # Stage 2 on target attacks: source families calibrated on their gated cal flows
                alertS = pS <= alpha
                P = np.ones((len(XT), len(attacks)))
                for j, f in enumerate(attacks):
                    cf = (famS == f) & cal & alertS
                    if cf.any():
                        P[:, j] = conformal_pvalues(s2S[f][cf], s2T[f])
                out = gated(pT, alpha, P, MAIN_BETA)
                row["attack_novel"] = float((out[Ta] == NOVEL).mean())
                row["attack_novel_given_alert"] = float((out[Ta] == NOVEL).sum() / max((out[Ta] != BENIGN).sum(), 1))
                if calname == "target":
                    for tf_ in sorted(set(famT[Ta])):
                        sel = Ta & (famT == tf_)
                        fam_rows.append(dict(src=src, tgt=tgt, seed=seed, target_family=tf_, n=int(sel.sum()),
                                             alerted=float((out[sel] != BENIGN).mean()),
                                             novel=float((out[sel] == NOVEL).mean()),
                                             auroc=auroc(coatT[Tb], coatT[sel])))
            rows.append(row)
    print(f"{src}->{tgt} seed {seed} auroc={aur:.3f} {time.time() - t0:.1f}s", flush=True)
    return rows, fam_rows


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    ap.add_argument("--out", default="results/cross")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    data = {ds: harmonise(ds) for ds in ("toniot", "unswnb15")}
    for seed in args.seeds:
        rows, fams = [], []
        for src, tgt in (("toniot", "unswnb15"), ("unswnb15", "toniot")):
            r, f = run(src, tgt, data[src], data[tgt], seed)
            rows += r
            fams += f
        pd.DataFrame(rows).to_csv(os.path.join(args.out, f"cross_seed{seed}.csv"), index=False)
        pd.DataFrame(fams).to_csv(os.path.join(args.out, f"cross_family_seed{seed}.csv"), index=False)


if __name__ == "__main__":
    main()
