#!/usr/bin/env python3
"""
run_extra_baselines.py -- the two baselines a reviewer will ask for
===================================================================
(1) PCA-8 (UNSUPERVISED compression): PCA(8) fitted on Pool A (standardised features), rescaled to [0, pi], then the same
    tuned downstream models: RBF SVM, logistic regression and the quantum ZZ kernel SVM.
    -> Does the SUPERVISED bottleneck matter, or does any 8-D compression work?
(2) BOTTLENECK_HEAD: the bottleneck network's own 2-class linear head, trained on Pool A only, used directly (no SVM stage),
    Platt-calibrated on Pool B.
    -> If this already matches the SVMs, the SVM stage (quantum or classical) adds nothing.

Same pools, seeds, tuning protocol, calibration and metrics as run_final_evaluation.py (its helpers are imported).
Run AFTER run_final_evaluation.py (pooled comparisons use its saved predictions).

Usage (project root):  python scripts/run_extra_baselines.py [--quick] [--skip-head] [--skip-quantum-pca]
Outputs (results/final): extra_baselines_{per_seed,summary,predictions,paired,pooled_ci}.csv
"""
import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
import run_final_evaluation as rfe  # noqa: E402
from src.patient_split import get_patient_disjoint_3pool_split  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--seeds", type=int, nargs="+", default=rfe.DEFAULT_SEEDS)
ap.add_argument("--quick", action="store_true")
ap.add_argument("--skip-head", action="store_true", help="skip the bottleneck-head baseline (needs torch)")
ap.add_argument("--skip-quantum-pca", action="store_true", help="skip the quantum ZZ kernel on PCA features")
ap.add_argument("--epochs", type=int, default=40)
ap.add_argument("--n-boot", type=int, default=1000)
ap.add_argument("--out", default=str(ROOT / "results" / "final"))
args = ap.parse_args()
out = Path(args.out)
if args.quick:
    args.seeds = args.seeds[:1]
grids = rfe.get_grids(args.quick)
cache = out / "cache_pca8"                       # separate cache: same file names, different features
cache.mkdir(parents=True, exist_ok=True)

X = np.load(ROOT / "features" / "X_features.npy")
y = np.load(ROOT / "features" / "y_labels.npy")
g = np.load(ROOT / "features" / "patient_groups.npy", allow_pickle=True)
fn = np.load(ROOT / "features" / "image_filenames.npy", allow_pickle=True)

met_rows, pred_rows = [], []
for seed in args.seeds:
    t0 = time.time()
    a, b, c, _ = get_patient_disjoint_3pool_split(y, g, seed=seed)
    if len(a) % 32 == 1:
        a = a[:-1]
    yA, yB, yC, gB = y[a], y[b], y[c], g[b]
    sc = StandardScaler().fit(X[a])
    XA_s, XB_s, XC_s = sc.transform(X[a]), sc.transform(X[b]), sc.transform(X[c])
    specs = []

    # ---- (1) PCA-8 features, fitted on Pool A only
    pca = PCA(8, random_state=seed).fit(XA_s)
    PA = pca.transform(XA_s)
    lo, hi = PA.min(0), PA.max(0)
    ang = lambda P: np.clip((P - lo) / (hi - lo), 0, 1) * np.pi
    PB, PC = ang(pca.transform(XB_s)), ang(pca.transform(XC_s))
    folds = list(StratifiedGroupKFold(5, shuffle=True, random_state=seed).split(PB, yB, gB))
    specs.append(rfe.spec_rbf("RBF_PCA8", PB, yB, PC, rfe.grid_of(C=grids["C_rbf"], gamma=grids["gamma_rbf8"])))
    specs.append(rfe.spec_lr("LR_PCA8", PB, yB, PC, rfe.grid_of(C=grids["C_lr"])))
    if not args.skip_quantum_pca:
        diag = []
        specs.append(rfe.spec_qsvm("QSVM_ZZ_PCA8", "ZZ", PB, yB, PC, grids, seed, rfe.md5_array(np.vstack([PB, PC])), cache, diag))

    results = []
    for spec in specs:
        r = rfe.tune_and_calibrate(spec, yB, folds)
        results.append((spec["name"], r["d"], r["p"], r["best"], r["cv_auc"]))

    # ---- (2) bottleneck head (Pool A only; Platt on Pool B; no SVM stage)
    if not args.skip_head:
        import torch
        from src.bottleneck import fit_bottleneck
        bn = fit_bottleneck(XA_s, yA, bottleneck_dim=8, epochs=args.epochs, batch_size=32, lr=1e-3, seed=seed,
                            verbose=False, class_weights=rfe.class_weights_tensor(yA))
        dev = next(bn.parameters()).device
        bn.eval()
        with torch.no_grad():
            _, lB = bn(torch.tensor(XB_s, dtype=torch.float32).to(dev))
            _, lC = bn(torch.tensor(XC_s, dtype=torch.float32).to(dev))
        dB = (lB[:, 1] - lB[:, 0]).cpu().numpy()
        dC = (lC[:, 1] - lC[:, 0]).cpu().numpy()
        platt = LogisticRegression(C=1e6, max_iter=1000).fit(dB.reshape(-1, 1), yB)   # the head never saw Pool B
        results.append(("BOTTLENECK_HEAD", dC, platt.predict_proba(dC.reshape(-1, 1))[:, 1], {}, float("nan")))

    for name, d, p, best, cv in results:
        m = rfe.metrics_from(yC, d, p)
        met_rows.append(dict(seed=seed, model=name, cv_auc_poolB=cv, best_params=str(best), **m))
        for i, gi in enumerate(c):
            pred_rows.append(dict(seed=seed, model=name, idx=int(gi), patient_id=str(g[gi]), filename=str(fn[gi]),
                                  source=rfe.source_of(fn[gi]), y_true=int(yC[i]), decision=float(d[i]),
                                  p_raw=float(rfe.sigmoid(d[i])), p_platt=float(p[i])))
        print(f"seed {seed} {name:<16} acc {m['accuracy']:.4f} auc {m['auc']:.4f} ece {m['ece']:.3f} {best}")
    print(f"seed {seed} done in {(time.time()-t0)/60:.1f} min")

met = pd.DataFrame(met_rows)
pred_new = pd.DataFrame(pred_rows)
met.to_csv(out / "extra_baselines_per_seed.csv", index=False)
pred_new.to_csv(out / "extra_baselines_predictions.csv", index=False)
cols = ["accuracy", "sensitivity", "specificity", "auc", "brier", "ece"]
summ = met.groupby("model")[cols].agg(["mean", "std"])
summ.columns = [f"{a_}_{b_}" for a_, b_ in summ.columns]
summ.to_csv(out / "extra_baselines_summary.csv")

main = pd.read_csv(out / "summary_main_table.csv", index_col=0)
print("\n=== Extra baselines vs main models (Pool C, mean +/- SD over seeds; Platt-calibrated) ===")
ref = main.loc[[m for m in ["QSVM_ZZ", "RBF_8D", "LR_8D"] if m in main.index], list(summ.columns)]
for m, r in pd.concat([summ, ref]).iterrows():
    print(f"{m:<16} acc {r.accuracy_mean*100:6.2f} ± {r.accuracy_std*100:4.2f} | auc {r.auc_mean:.4f} ± {r.auc_std:.4f} | "
          f"sens {r.sensitivity_mean*100:5.1f} spec {r.specificity_mean*100:5.1f} | brier {r.brier_mean:.4f} | ece {r.ece_mean:.4f}")

ps = [pd.read_csv(out / "per_seed" / f"predictions_seed{s}.csv") for s in args.seeds if (out / "per_seed" / f"predictions_seed{s}.csv").exists()]
if ps:
    pred_all = pd.concat(ps + [pred_new], ignore_index=True)
    models = [m for m in ["QSVM_ZZ", "RBF_8D", "LR_8D", "RBF_PCA8", "LR_PCA8", "QSVM_ZZ_PCA8", "BOTTLENECK_HEAD"] if m in set(pred_all.model)]
    pairs = [("RBF_8D", "RBF_PCA8"), ("LR_8D", "LR_PCA8"), ("QSVM_ZZ", "QSVM_ZZ_PCA8"), ("BOTTLENECK_HEAD", "RBF_8D"),
             ("BOTTLENECK_HEAD", "QSVM_ZZ"), ("BOTTLENECK_HEAD", "LR_8D")]
    single, paired = rfe.cluster_bootstrap(pred_all, models, pairs, args.n_boot, np.random.RandomState(12345))
    single.to_csv(out / "extra_baselines_pooled_ci.csv", index=False)
    paired.to_csv(out / "extra_baselines_paired.csv", index=False)
    print("\n=== Paired differences (A - B), patient-level bootstrap on pooled predictions ===")
    print(paired.round(4).to_string(index=False))
print(f"\nSaved to {out}")
