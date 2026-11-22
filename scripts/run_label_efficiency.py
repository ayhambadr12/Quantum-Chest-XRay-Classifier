#!/usr/bin/env python3
"""
run_label_efficiency.py -- how many labelled Pool B patients does each downstream model need?
==============================================================================================
Run AFTER run_final_evaluation.py (re-uses its cached bottleneck features, cached quantum kernels and tuned
hyper-parameters; no new quantum circuits are simulated).

For each seed and each training size N in {10, 20, 50, 100, 200, 400, 800}: draw N/2 Normal + N/2 Pneumonia
patients from Pool B (R random draws per N; one draw at N = 800), fit each model with the hyper-parameters tuned on the
full Pool B for that seed (FIXED - not re-tuned per N), and evaluate on the whole Pool C (400 patients, never used
for any choice).  Metrics: accuracy at the model's native threshold (decision value >= 0) and AUC.
Everything downstream of the bottleneck is compared; the bottleneck itself (trained on Pool A) is the same for all N.

Outputs (results/final): label_efficiency_per_run.csv, label_efficiency_summary.csv,
label_efficiency_paired_quantum_vs_rbf.csv, figures/fig7_label_efficiency.png

Usage (project root):  python scripts/run_label_efficiency.py [--repeats 20] [--seeds 42 101 ...]
"""
import argparse
import json
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from src.patient_split import get_patient_disjoint_3pool_split  # noqa: E402

MODELS = ["QSVM_ZZ", "QSVM_Z", "QSVM_PauliZX", "RBF_8D", "LR_8D", "LR_raw1024", "RBF_raw1024"]
KMAP = {"QSVM_ZZ": "ZZ", "QSVM_Z": "Z", "QSVM_PauliZX": "PauliZX"}
NAMES = {"QSVM_ZZ": "Quantum ZZ", "QSVM_Z": "Quantum Z (no entanglement)", "QSVM_PauliZX": "Quantum Pauli-ZX",
         "RBF_8D": "RBF SVM (8-D)", "LR_8D": "Logistic reg. (8-D)", "LR_raw1024": "Logistic reg. (raw 1024-D)",
         "RBF_raw1024": "RBF SVM (raw 1024-D)"}

ap = argparse.ArgumentParser()
ap.add_argument("--seeds", type=int, nargs="+", default=[42, 101, 202, 303, 404])
ap.add_argument("--sizes", type=int, nargs="+", default=[10, 20, 50, 100, 200, 400, 800])
ap.add_argument("--repeats", type=int, default=20, help="random training subsets per (seed, N); 1 at N=800")
ap.add_argument("--out", default=str(ROOT / "results" / "final"))
args = ap.parse_args()
out = Path(args.out)
(out / "figures").mkdir(parents=True, exist_ok=True)

X = np.load(ROOT / "features" / "X_features.npy")
y = np.load(ROOT / "features" / "y_labels.npy")
g = np.load(ROOT / "features" / "patient_groups.npy", allow_pickle=True)

rows = []
t0 = time.time()
for seed in args.seeds:
    a, b, c, _ = get_patient_disjoint_3pool_split(y, g, seed=seed)
    yB, yC = y[b], y[c]
    z = np.load(out / "cache" / f"bn_seed{seed}.npz", allow_pickle=True)
    ZB, ZC = z["ZB"], z["ZC"]
    XB, XC = X[b], X[c]
    tun = pd.read_csv(out / "per_seed" / f"tuning_seed{seed}.csv").set_index("model")
    best = {m: json.loads(tun.loc[m, "best_params"]) for m in MODELS}
    kern = {}
    for m, km in KMAP.items():
        p_ = best[m]
        zk = np.load(out / "cache" / f"K_seed{seed}_{km}_r{int(p_['reps'])}_a{float(p_['alpha'])}.npz", allow_pickle=True)
        kern[m] = (zk["KBB"].astype(float), zk["KCB"].astype(float))
    i0, i1 = np.where(yB == 0)[0], np.where(yB == 1)[0]

    for N in args.sizes:
        reps = 1 if N >= len(yB) else args.repeats
        for r in range(reps):
            if N >= len(yB):
                idx = np.arange(len(yB))
            else:
                rng = np.random.RandomState(seed * 100003 + N * 101 + r)
                idx = np.concatenate([rng.choice(i0, N // 2, replace=False), rng.choice(i1, N // 2, replace=False)])
            yt = yB[idx]
            dec = {}
            for m in KMAP:
                KBB, KCB = kern[m]
                svm = SVC(kernel="precomputed", C=best[m]["C"]).fit(KBB[np.ix_(idx, idx)], yt)
                dec[m] = svm.decision_function(KCB[:, idx])
            dec["RBF_8D"] = SVC(kernel="rbf", C=best["RBF_8D"]["C"], gamma=best["RBF_8D"]["gamma"]).fit(ZB[idx], yt).decision_function(ZC)
            dec["LR_8D"] = LogisticRegression(C=best["LR_8D"]["C"], max_iter=5000).fit(ZB[idx], yt).decision_function(ZC)
            sc = StandardScaler().fit(XB[idx])
            RT, RC = sc.transform(XB[idx]), sc.transform(XC)
            dec["LR_raw1024"] = LogisticRegression(C=best["LR_raw1024"]["C"], max_iter=5000).fit(RT, yt).decision_function(RC)
            dec["RBF_raw1024"] = SVC(kernel="rbf", C=best["RBF_raw1024"]["C"], gamma=best["RBF_raw1024"]["gamma"]).fit(RT, yt).decision_function(RC)
            for m in MODELS:
                d = dec[m]
                rows.append(dict(seed=seed, N=N, rep=r, model=m, accuracy=float(((d >= 0).astype(int) == yC).mean()),
                                 auc=float(roc_auc_score(yC, d))))
    print(f"seed {seed} done ({(time.time()-t0)/60:.1f} min)")

df = pd.DataFrame(rows)
df.to_csv(out / "label_efficiency_per_run.csv", index=False)
per_seed = df.groupby(["model", "N", "seed"])[["accuracy", "auc"]].mean().reset_index()     # average repeats within a seed
summ = per_seed.groupby(["model", "N"])[["accuracy", "auc"]].agg(["mean", "std"])
summ.columns = [f"{a}_{b}" for a, b in summ.columns]
summ = summ.reset_index()
summ.to_csv(out / "label_efficiency_summary.csv", index=False)

pairs = []
for other in ["RBF_8D", "LR_8D", "QSVM_Z"]:
    for N in sorted(df.N.unique()):
        A = per_seed[(per_seed.model == "QSVM_ZZ") & (per_seed.N == N)].set_index("seed")
        B = per_seed[(per_seed.model == other) & (per_seed.N == N)].set_index("seed")
        da, du = (A.accuracy - B.accuracy), (A.auc - B.auc)
        pairs.append(dict(quantum="QSVM_ZZ", other=other, N=N, acc_diff_mean=da.mean(), acc_diff_sd=da.std(), seeds_zz_better_acc=int((da > 0).sum()),
                          auc_diff_mean=du.mean(), auc_diff_sd=du.std(), seeds_zz_better_auc=int((du > 0).sum()), n_seeds=len(da)))
pd.DataFrame(pairs).to_csv(out / "label_efficiency_paired_quantum_vs_rbf.csv", index=False)

print("\n=== Accuracy at native threshold, mean +/- SD over seeds (each seed = mean of random subsets) ===")
tab = summ.assign(v=lambda d: d.accuracy_mean.map("{:.3f}".format) + " ± " + d.accuracy_std.map("{:.3f}".format)).pivot(index="model", columns="N", values="v")
print(tab.loc[MODELS].to_string())
print("\n=== AUC ===")
tab = summ.assign(v=lambda d: d.auc_mean.map("{:.3f}".format) + " ± " + d.auc_std.map("{:.3f}".format)).pivot(index="model", columns="N", values="v")
print(tab.loc[MODELS].to_string())
print("\n=== Quantum ZZ minus RBF_8D (mean over seeds) ===")
print(pd.DataFrame(pairs).query("other == 'RBF_8D'")[["N", "acc_diff_mean", "acc_diff_sd", "seeds_zz_better_acc", "auc_diff_mean", "auc_diff_sd", "n_seeds"]].round(4).to_string(index=False))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
plt.rcParams.update({"font.size": 11, "axes.grid": True, "grid.alpha": 0.3, "axes.spines.top": False, "axes.spines.right": False})
COL = {"QSVM_ZZ": "#6c3483", "QSVM_Z": "#a569bd", "QSVM_PauliZX": "#d2b4de", "RBF_8D": "#1f77b4", "LR_8D": "#5dade2",
       "LR_raw1024": "#7f8c8d", "RBF_raw1024": "#34495e"}
fig, axs = plt.subplots(1, 2, figsize=(13, 4.8))
for ax, (col, lab) in zip(axs, [("accuracy", "Accuracy on Pool C (400 held-out patients)"), ("auc", "AUC on Pool C")]):
    for m in MODELS:
        s = summ[summ.model == m].sort_values("N")
        ax.plot(s.N, s[col + "_mean"], marker="o", ms=4, color=COL[m], label=NAMES[m], ls="-" if m in ("QSVM_ZZ", "RBF_8D") else "--")
        if m in ("QSVM_ZZ", "RBF_8D"):
            ax.fill_between(s.N, s[col + "_mean"] - s[col + "_std"], s[col + "_mean"] + s[col + "_std"], color=COL[m], alpha=0.15)
    ax.set_xscale("log"); ax.set_xlabel("Labelled Pool B patients used to train the downstream model (N)"); ax.set_ylabel(lab)
axs[0].legend(fontsize=8, loc="lower right")
fig.suptitle("Label efficiency (hyper-parameters fixed from full tuning; shaded = ±SD over seeds for Quantum ZZ and RBF 8-D)", fontweight="bold", fontsize=11)
fig.tight_layout(); fig.savefig(out / "figures" / "fig7_label_efficiency.png", dpi=150, bbox_inches="tight")
print(f"\nSaved results to {out} and figure to {out / 'figures' / 'fig7_label_efficiency.png'}")
