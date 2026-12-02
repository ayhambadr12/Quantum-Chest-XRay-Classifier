#!/usr/bin/env python3
"""
Sanity baseline: STANDARDIZED logistic regression on the raw 1024-D CheXNet
features, trained on Pool B only, evaluated once on Pool C (5 seeds).

Run (project root):
    python scripts/raw_feature_baseline.py
Outputs: results/raw_baseline_per_seed.csv, results/raw_baseline_summary.csv
"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.metrics import (accuracy_score, roc_auc_score, brier_score_loss,
                             confusion_matrix, recall_score)

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from src.patient_split import get_patient_disjoint_3pool_split

FEAT = ROOT / "features"
OUT = ROOT / "results" / "final"
OUT.mkdir(parents=True, exist_ok=True)
SEEDS = [42, 101, 202, 303, 404]
C_GRID = [1e-4, 3e-4, 1e-3, 3e-3, 1e-2, 3e-2, 1e-1, 3e-1, 1.0, 3.0, 10.0]   # wide; check edges


def ece(y, p, n_bins=5):
    bins = np.linspace(0, 1, n_bins + 1)
    idx = np.clip(np.digitize(p, bins) - 1, 0, n_bins - 1)
    e = 0.0
    for b in range(n_bins):
        m = idx == b
        if m.any():
            e += m.mean() * abs(y[m].mean() - p[m].mean())
    return float(e)


def metrics(y, p):
    pred = (p >= 0.5).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred).ravel()
    return dict(accuracy=accuracy_score(y, pred), sensitivity=recall_score(y, pred),
                specificity=tn / (tn + fp), auc=roc_auc_score(y, p),
                brier=brier_score_loss(y, p), ece=ece(y, p))


def main():
    X = np.load(FEAT / "X_features.npy")
    y = np.load(FEAT / "y_labels.npy")
    g = np.load(FEAT / "patient_groups.npy", allow_pickle=True)
    print(f"{len(y)} images, {len(set(g))} patient ids (expect 3118)")

    rows = []
    for seed in SEEDS:
        a, b, c, meta = get_patient_disjoint_3pool_split(y, g, seed=seed)  # asserts zero patient overlap
        XB, yB, gB, XC, yC = X[b], y[b], g[b], X[c], y[c]
        sc = StandardScaler().fit(XB)
        ZB, ZC = sc.transform(XB), sc.transform(XC)

        cv = list(StratifiedGroupKFold(5, shuffle=True, random_state=seed).split(ZB, yB, gB))
        best = (-1, None, None)
        for C in C_GRID:
            oof = np.zeros(len(yB))
            for tr, va in cv:
                m = LogisticRegression(C=C, max_iter=5000).fit(ZB[tr], yB[tr])
                oof[va] = m.decision_function(ZB[va])
            s = roc_auc_score(yB, oof)
            if s > best[0]:
                best = (s, C, oof.copy())
        cv_auc, C_best, oof = best
        edge = C_best in (C_GRID[0], C_GRID[-1])

        clf = LogisticRegression(C=C_best, max_iter=5000).fit(ZB, yB)
        d = clf.decision_function(ZC)
        p_raw = clf.predict_proba(ZC)[:, 1]
        platt = LogisticRegression().fit(oof.reshape(-1, 1), yB)
        p_cal = platt.predict_proba(d.reshape(-1, 1))[:, 1]

        for name, p in [("RawLR_uncalibrated", p_raw), ("RawLR_Platt", p_cal)]:
            r = dict(seed=seed, model=name, C=C_best, C_on_grid_edge=edge, cv_auc_poolB=cv_auc)
            r.update(metrics(yC, p))
            rows.append(r)
        print(f"seed {seed}: C={C_best} (edge={edge}) CV-AUC {cv_auc:.4f} | "
              f"Pool C acc {rows[-1]['accuracy']:.4f} AUC {rows[-1]['auc']:.4f} "
              f"ECE {rows[-2]['ece']:.3f}->{rows[-1]['ece']:.3f}")

    df = pd.DataFrame(rows)
    df.to_csv(OUT / "raw_baseline_per_seed.csv", index=False)
    cols = ["accuracy", "sensitivity", "specificity", "auc", "brier", "ece"]
    summ = df.groupby("model")[cols].agg(["mean", "std"]).round(4)
    summ.to_csv(OUT / "raw_baseline_summary.csv")
    print("\n=== Mean / SD over 5 seeds (Pool C, n=400 each) ===")
    print(summ.to_string())


if __name__ == "__main__":
    main()