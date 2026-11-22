#!/usr/bin/env python3
"""
generate_final_figures.py -- paper figures from the FINAL (patient-disjoint) results only.
Reads results/final/*.csv|json (written by run_final_evaluation.py / run_noisy_simulation.py).
Run from the project root:   python scripts/generate_final_figures.py [--results results/final]
Axes are never truncated misleadingly: accuracy/AUC are drawn as dot-and-whisker plots (no bars).
"""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import roc_curve

ap = argparse.ArgumentParser()
ap.add_argument("--results", default=str(Path(__file__).resolve().parent.parent / "results" / "final"))
ap.add_argument("--figures", default=None)
args = ap.parse_args()
R = Path(args.results)
F = Path(args.figures) if args.figures else R / "figures"
F.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({"font.size": 11, "axes.grid": True, "grid.alpha": 0.3, "figure.dpi": 150,
                     "axes.spines.top": False, "axes.spines.right": False})
NAMES = {"QSVM_ZZ": "Quantum ZZ", "QSVM_Z": "Quantum Z (no entanglement)", "QSVM_PauliZX": "Quantum Pauli-ZX",
         "RBF_8D": "RBF SVM (8-D)", "LR_8D": "Logistic reg. (8-D)", "LR_raw1024": "Logistic reg. (raw 1024-D)",
         "RBF_raw1024": "RBF SVM (raw 1024-D)", "RBF_randomBN": "RBF SVM (untrained bottleneck)"}
COL = {m: ("#6c3483" if m.startswith("QSVM") else "#1f77b4" if "8D" in m else "#7f8c8d") for m in NAMES}
COL["RBF_randomBN"] = "#c0392b"
nm = lambda m: NAMES.get(m, m)

pred = pd.read_csv(R / "predictions_poolC_all_seeds.csv")
cis = pd.read_csv(R / "pooled_model_cis.csv")
order = [m for m in ["QSVM_ZZ", "QSVM_Z", "QSVM_PauliZX", "RBF_8D", "LR_8D", "LR_raw1024", "RBF_raw1024", "RBF_randomBN"]
         if m in set(cis.model)]
cis = cis.set_index("model").loc[order]

# 1. accuracy and AUC, pooled over seeds with patient-level bootstrap 95% CIs
fig, axs = plt.subplots(1, 2, figsize=(12, 4.6), sharey=True)
y = np.arange(len(order))[::-1]
for ax, (col, lab) in zip(axs, [("acc", "Accuracy"), ("auc", "AUC")]):
    for yi, m in zip(y, order):
        r = cis.loc[m]
        ax.errorbar(r[f"{col}_pooled"], yi, xerr=[[r[f"{col}_pooled"] - r[f"{col}_ci_lo"]], [r[f"{col}_ci_hi"] - r[f"{col}_pooled"]]],
                    fmt="o", color=COL[m], capsize=4)
        ax.text(r[f"{col}_ci_hi"] + (0.004 if col == "acc" else 0.003), yi, f"{r[f'{col}_pooled']:.3f}", va="center", fontsize=9)
    ax.set_xlabel(f"{lab} (pooled over 5 seeds, 95% patient-level bootstrap CI)")
    lo = cis[f"{col}_ci_lo"].min()
    ax.set_xlim(max(0, lo - 0.03), 1.0 if col == "auc" else min(1.0, cis[f"{col}_ci_hi"].max() + 0.04))
axs[0].set_yticks(y)
axs[0].set_yticklabels([nm(m) for m in order])
fig.suptitle("Pool C (held-out patients): quantum and classical models on identical features", fontweight="bold")
fig.text(0.5, -0.02, "Note: x-axes do not start at 0; points with CIs, not bars.", ha="center", fontsize=9)
fig.tight_layout(); fig.savefig(F / "fig1_accuracy_auc_ci.png", bbox_inches="tight"); plt.close(fig)

# 2. paired differences (forest plot)
pp = pd.read_csv(R / "paired_stats_cluster_bootstrap.csv")
fig, axs = plt.subplots(1, 2, figsize=(12, 4.2), sharey=True)
yy = np.arange(len(pp))[::-1]
lbl = [f"{nm(a)}  vs  {nm(b)}" for a, b in zip(pp.model_a, pp.model_b)]
for ax, (col, lab) in zip(axs, [("acc_diff", "Accuracy difference (A − B)"), ("auc_diff", "AUC difference (A − B)")]):
    for yi, (_, r) in zip(yy, pp.iterrows()):
        ax.errorbar(r[col], yi, xerr=[[r[col] - r[col + "_ci_lo"]], [r[col + "_ci_hi"] - r[col]]], fmt="s", color="#2c3e50", capsize=4)
    ax.axvline(0, color="crimson", lw=1)
    ax.set_xlabel(lab + ", patient-level bootstrap 95% CI")
axs[0].set_yticks(yy); axs[0].set_yticklabels(lbl, fontsize=9)
fig.suptitle("Paired comparisons (CI crossing 0 = no detectable difference)", fontweight="bold")
fig.tight_layout(); fig.savefig(F / "fig2_paired_differences.png", bbox_inches="tight"); plt.close(fig)

# 3. reliability diagram (5 equal-width bins) + counts, before/after Platt
def reliability(p, y, n_bins=5):
    b = np.clip((p * n_bins).astype(int), 0, n_bins - 1)
    rows = [(p[b == k].mean(), y[b == k].mean(), int((b == k).sum())) for k in range(n_bins) if (b == k).any()]
    return np.array(rows)
fig, axs = plt.subplots(2, 2, figsize=(10, 7), gridspec_kw={"height_ratios": [3, 1]})
for j, m in enumerate(["QSVM_ZZ", "RBF_8D"]):
    d = pred[pred.model == m]
    ax, axc = axs[0, j], axs[1, j]
    ax.plot([0, 1], [0, 1], "k--", lw=1)
    for col, lab, c in [("p_raw", "uncalibrated sigmoid", "#e67e22"), ("p_platt", "Platt-calibrated", "#6c3483")]:
        r = reliability(d[col].values, d.y_true.values)
        ax.plot(r[:, 0], r[:, 1], "o-", color=c, label=lab)
        for x_, y_, n_ in r:
            if n_ < 10:
                ax.annotate(f"n={int(n_)}", (x_, y_), fontsize=7, xytext=(3, 3), textcoords="offset points")
        axc.bar(r[:, 0] + (0.015 if col == "p_platt" else -0.015), r[:, 2], width=0.03, color=c)
    ax.set_title(nm(m)); ax.set_ylabel("Observed frequency (pneumonia)"); ax.legend(loc="upper left")
    axc.set_xlabel("Mean predicted probability"); axc.set_ylabel("Count"); axc.set_yscale("log")
fig.suptitle("Reliability (5 bins, 2000 test predictions pooled over seeds; bins with n<10 labelled)", fontweight="bold")
fig.tight_layout(); fig.savefig(F / "fig3_reliability.png", bbox_inches="tight"); plt.close(fig)

# 4. ROC curves (pooled calibrated probabilities)
fig, ax = plt.subplots(figsize=(6.5, 6))
for m in ["QSVM_ZZ", "RBF_8D", "LR_8D", "LR_raw1024"]:
    d = pred[pred.model == m]
    fpr, tpr, _ = roc_curve(d.y_true, d.p_platt)
    ax.plot(fpr, tpr, color=COL[m], label=f"{nm(m)} (AUC {cis.loc[m, 'auc_pooled']:.3f})")
ax.plot([0, 1], [0, 1], "k--", lw=1)
ax.set_xlabel("False positive rate"); ax.set_ylabel("True positive rate"); ax.set_title("ROC (pooled over seeds)", fontweight="bold")
ax.legend(loc="lower right"); fig.tight_layout(); fig.savefig(F / "fig4_roc.png", bbox_inches="tight"); plt.close(fig)

# 5. kernel diagnostics
kd = pd.read_csv(R / "kernel_diagnostics_mean_over_seeds.csv")
fig, axs = plt.subplots(1, 3, figsize=(14, 4))
for ax, (col, lab) in zip(axs, [("mean_offdiag", "Mean off-diagonal kernel value"), ("kta", "Kernel-target alignment"), ("eff_rank", "Effective rank")]):
    for (mp, rp), g in kd.groupby(["map", "reps"]):
        ax.plot(g.alpha, g[col], marker="o", ls="-" if rp == 1 else "--", label=f"{mp}, reps={rp}")
    ax.set_xscale("log"); ax.set_xlabel("Feature scale α"); ax.set_ylabel(lab)
    if col == "eff_rank": ax.set_yscale("log")
axs[0].legend(fontsize=7)
fig.suptitle("Quantum-kernel diagnostics on Pool B (mean over seeds)", fontweight="bold")
fig.tight_layout(); fig.savefig(F / "fig5_kernel_diagnostics.png", bbox_inches="tight"); plt.close(fig)

# 6. noise sweep (seed 42, 200 train / 100 test subset)
runs = [("ideal", None, 0)] + [("noisy_diag1", f, s) for f, s in [("noisy_results.json", 1), ("noisy_results_x3.json", 3), ("noisy_results_x10.json", 10)] if (R / f).exists()]
if len(runs) > 1:
    xs, accn, accp, aucs = [], [], [], []
    for key, f, s in runs:
        j = json.load(open(R / (f or "noisy_results.json")))[key]
        xs.append(s); accn.append(j["native_threshold"]["accuracy"]); accp.append(j["platt_recalibrated"]["accuracy"]); aucs.append(j["auc"])
    fig, axs = plt.subplots(1, 2, figsize=(10, 4))
    pos = np.arange(len(xs)); labs = ["ideal"] + [f"{int(s)}× noise\n({s}%/{2*s}%)" for s in xs[1:]]
    axs[0].plot(pos, accn, "o-", label="native threshold"); axs[0].plot(pos, accp, "s--", label="after Platt refit")
    axs[0].set_ylabel("Accuracy (n=100 test patients)"); axs[0].set_ylim(0.5, 1.0); axs[0].legend()
    axs[1].plot(pos, aucs, "o-", color="#6c3483"); axs[1].set_ylabel("AUC"); axs[1].set_ylim(0.5, 1.0)
    for ax in axs:
        ax.set_xticks(pos); ax.set_xticklabels(labs)
    fig.suptitle("Depolarizing-noise sweep, tuned ZZ kernel SVM (single seed; y-axis starts at 0.5)", fontweight="bold")
    fig.tight_layout(); fig.savefig(F / "fig6_noise_sweep.png", bbox_inches="tight"); plt.close(fig)

print(f"Figures written to {F}")
for p in sorted(F.glob("fig*.png")):
    print("  ", p.name)
