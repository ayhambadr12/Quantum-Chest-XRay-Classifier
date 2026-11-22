#!/usr/bin/env python3
"""
save_models.py -- train and serialize the DEPLOYMENT models for the demo app
============================================================================
Serves exactly the two models highlighted in the paper, built with the evaluated pipeline:
  * Quantum ZZ kernel SVM  (tuned alpha / reps / C from results/final, exact statevector kernel)
  * RBF SVM on the same 8-D bottleneck features (tuned C / gamma)
each with its own Platt calibrator (fitted on out-of-fold decision values of Pool B).

Pipeline (same split logic as run_final_evaluation.py, default seed 42):
  Pool A  -> StandardScaler + supervised bottleneck (1024 -> 8)        [bottleneck sees ONLY Pool A]
  Pool B  -> kernel / RBF SVM fit + 5-fold grouped OOF Platt calibration [800 patients]
  Pool C  -> evaluated once, written to deployment_report.json         [400 patients, never used for any choice]

Needs: results/final/per_seed/tuning_seed<seed>.csv (run run_final_evaluation.py first).
NOTE: the evaluation scripts cached bottleneck *features*, not weights, so the bottleneck is retrained here with the
same seed; GPU non-determinism can make it differ slightly from the evaluated one, which is why the deployed models are
re-evaluated on Pool C and reported separately.

Usage (project root):  python scripts/save_models.py [--seed 42] [--results results/final] [--out deploy/models]
"""
import argparse
import json
import sys
import time
from datetime import datetime, timezone
from importlib import metadata
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, confusion_matrix, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from src.patient_split import get_patient_disjoint_3pool_split  # noqa: E402
from src.bottleneck import fit_bottleneck, transform_bottleneck  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--seed", type=int, default=42)
ap.add_argument("--epochs", type=int, default=40)
ap.add_argument("--results", default=str(ROOT / "results" / "final"))
ap.add_argument("--out", default=str(ROOT / "deploy" / "models"))
args = ap.parse_args()
res_dir, out = Path(args.results), Path(args.out)
out.mkdir(parents=True, exist_ok=True)


def ver(p):
    try:
        return metadata.version(p)
    except Exception:
        return "not installed"


def ece_score(y, p, n_bins=5):
    idx = np.clip((p * n_bins).astype(int), 0, n_bins - 1)
    return float(sum((idx == b).mean() * abs(y[idx == b].mean() - p[idx == b].mean()) for b in range(n_bins) if (idx == b).any()))


def class_weights(yv):
    try:
        import torch
    except ImportError:
        return None
    n, n0, n1 = len(yv), int((yv == 0).sum()), int((yv == 1).sum())
    return torch.tensor([n / (2.0 * n0), n / (2.0 * n1)], dtype=torch.float32)


def save_bottleneck(model):
    try:
        import torch
        if isinstance(model, torch.nn.Module):
            torch.save(model.state_dict(), out / "bottleneck.pth")
            return "torch"
    except ImportError:
        pass
    joblib.dump(model, out / "bottleneck.joblib")
    return "joblib"


# ---------------------------------------------------------------- tuned hyper-parameters (from the evaluation)
tun = pd.read_csv(res_dir / "per_seed" / f"tuning_seed{args.seed}.csv").set_index("model")
hp_q = json.loads(tun.loc["QSVM_ZZ", "best_params"])
hp_r = json.loads(tun.loc["RBF_8D", "best_params"])
print(f"Tuned ZZ : {hp_q}\nTuned RBF: {hp_r}")

# ---------------------------------------------------------------- data and pools
X = np.load(ROOT / "features" / "X_features.npy")
y = np.load(ROOT / "features" / "y_labels.npy")
g = np.load(ROOT / "features" / "patient_groups.npy", allow_pickle=True)
assert len(set(g)) < 3200, "patient ids look un-fixed"
a, b, c, meta = get_patient_disjoint_3pool_split(y, g, seed=args.seed)
if len(a) % 32 == 1:
    a = a[:-1]
print(f"Pool A {len(a)} images / {meta['pool_a_patients']} patients | Pool B {len(b)} | Pool C {len(c)} (patient-disjoint)")
yA, yB, yC, gB = y[a], y[b], y[c], g[b]

# ---------------------------------------------------------------- bottleneck on Pool A only
scaler = StandardScaler().fit(X[a])
t = time.time()
bn = fit_bottleneck(scaler.transform(X[a]), yA, bottleneck_dim=8, epochs=args.epochs, batch_size=32, lr=1e-3,
                    seed=args.seed, verbose=False, class_weights=class_weights(yA))
print(f"bottleneck trained on Pool A in {time.time()-t:.0f}s")
ZB, ZC = transform_bottleneck(bn, scaler.transform(X[b])), transform_bottleneck(bn, scaler.transform(X[c]))

# ---------------------------------------------------------------- quantum kernel (exact statevectors)
from qiskit.circuit.library import zz_feature_map  # noqa: E402
from qiskit.quantum_info import Statevector  # noqa: E402

fmap = zz_feature_map(feature_dimension=8, reps=int(hp_q["reps"]), entanglement="linear")
sv = lambda Z: np.array([Statevector(fmap.assign_parameters(z)).data for z in Z])
psiB, psiC = sv(hp_q["alpha"] * ZB), sv(hp_q["alpha"] * ZC)
KBB, KCB = np.abs(psiB @ psiB.conj().T) ** 2, np.abs(psiC @ psiB.conj().T) ** 2

# ---------------------------------------------------------------- OOF Platt calibration (same recipe as the evaluation)
folds = list(StratifiedGroupKFold(5, shuffle=True, random_state=args.seed).split(ZB, yB, gB))
oof_q, oof_r = np.zeros(len(yB)), np.zeros(len(yB))
for tr, va in folds:
    oof_q[va] = SVC(kernel="precomputed", C=hp_q["C"]).fit(KBB[np.ix_(tr, tr)], yB[tr]).decision_function(KBB[np.ix_(va, tr)])
    oof_r[va] = SVC(kernel="rbf", C=hp_r["C"], gamma=hp_r["gamma"]).fit(ZB[tr], yB[tr]).decision_function(ZB[va])
platt_q = LogisticRegression(C=1e6, max_iter=1000).fit(oof_q.reshape(-1, 1), yB)
platt_r = LogisticRegression(C=1e6, max_iter=1000).fit(oof_r.reshape(-1, 1), yB)

# ---------------------------------------------------------------- final fits on all of Pool B
svm_q = SVC(kernel="precomputed", C=hp_q["C"]).fit(KBB, yB)
svm_r = SVC(kernel="rbf", C=hp_r["C"], gamma=hp_r["gamma"]).fit(ZB, yB)

# ---------------------------------------------------------------- one-time evaluation on Pool C
dq, dr = svm_q.decision_function(KCB), svm_r.decision_function(ZC)
pq = platt_q.predict_proba(dq.reshape(-1, 1))[:, 1]
pr = platt_r.predict_proba(dr.reshape(-1, 1))[:, 1]


def summarize(p, d):
    pred = (p >= 0.5).astype(int)
    tn, fp, fn, tp = confusion_matrix(yC, pred, labels=[0, 1]).ravel()
    return dict(accuracy=float((pred == yC).mean()), sensitivity=float(tp / (tp + fn)), specificity=float(tn / (tn + fp)),
                auc=float(roc_auc_score(yC, d)), brier=float(brier_score_loss(yC, p)), ece=float(ece_score(yC, p)))


report = dict(seed=args.seed, n_poolC=len(yC), quantum_zz=summarize(pq, dq), rbf_8d=summarize(pr, dr),
              agreement_rate=float(((pq >= 0.5) == (pr >= 0.5)).mean()),
              note="single Pool C split (400 patients); see results/final for the 5-seed benchmark")
json.dump(report, open(out / "deployment_report.json", "w"), indent=2)
pd.DataFrame(dict(patient_id=g[c], y_true=yC, p_quantum=pq, p_rbf=pr)).to_csv(out / "poolC_predictions_deployed.csv", index=False)
print("\nDeployed models on Pool C (never used for any choice):")
for k in ("quantum_zz", "rbf_8d"):
    r = report[k]
    print(f"  {k:10s} acc {r['accuracy']:.4f} sens {r['sensitivity']:.3f} spec {r['specificity']:.3f} auc {r['auc']:.4f} brier {r['brier']:.4f} ece {r['ece']:.4f}")
print(f"  agreement between the two models: {report['agreement_rate']:.1%}")

# ---------------------------------------------------------------- save artifacts
bn_format = save_bottleneck(bn)
joblib.dump(scaler, out / "input_scaler.joblib")
joblib.dump(svm_q, out / "quantum_svm.joblib")
joblib.dump(svm_r, out / "rbf_svm.joblib")
joblib.dump(platt_q, out / "platt_quantum.joblib")
joblib.dump(platt_r, out / "platt_rbf.joblib")
np.save(out / "quantum_train_features.npy", ZB)
np.save(out / "quantum_train_states.npy", psiB)
json.dump(dict(
    created_utc=datetime.now(timezone.utc).isoformat(), seed=args.seed, bottleneck_format=bn_format, bottleneck_dim=8,
    quantum=dict(map="ZZ", entanglement="linear", reps=int(hp_q["reps"]), alpha=float(hp_q["alpha"]), C=float(hp_q["C"]),
                 platt_A=float(platt_q.coef_[0, 0]), platt_B=float(platt_q.intercept_[0]), n_train=int(len(yB))),
    rbf=dict(C=float(hp_r["C"]), gamma=hp_r["gamma"], platt_A=float(platt_r.coef_[0, 0]), platt_B=float(platt_r.intercept_[0])),
    pools=dict(pool_a_images=int(len(a)), pool_a_patients=int(meta["pool_a_patients"]), pool_b=int(len(b)), pool_c=int(len(c))),
    versions={p: ver(p) for p in ["numpy", "scikit-learn", "torch", "torchxrayvision", "qiskit", "qiskit-aer"]},
    disclaimer="Research prototype. Trained on balanced pediatric chest X-ray data from one public dataset; probabilities are valid "
               "for 50% prevalence only and the models are not validated for clinical use."),
    open(out / "model_info.json", "w"), indent=2)
print(f"\nArtifacts saved to {out}")

# ---------------------------------------------------------------- round-trip check: reload from disk and compare
sys.path.insert(0, str(ROOT / "deploy"))
from inference import Predictor  # noqa: E402

pred = Predictor(out, load_extractor=False)
n = min(20, len(c))
chk = pred.predict_features(X[c][:n])
dq_p = max(abs(chk[i]["quantum"]["probability_pneumonia"] - pq[i]) for i in range(n))
dr_p = max(abs(chk[i]["rbf"]["probability_pneumonia"] - pr[i]) for i in range(n))
print(f"Round-trip check on {n} Pool C samples: max |p_loaded - p_trained| quantum {dq_p:.2e}, rbf {dr_p:.2e}")
assert dq_p < 1e-5 and dr_p < 1e-5, "serialized predictor does not reproduce the trained models!"
print("Round-trip OK.")
