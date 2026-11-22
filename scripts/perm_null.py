#!/usr/bin/env python3
"""
Permutation null for the ideal ZZ kernel (exact statevectors, no noisy circuits; takes seconds).
Question: is the real accuracy (e.g. 95%) clearly outside what shuffled training labels produce?
Run from the project root:  python scripts/perm_null.py --n-b 200 --n-c 100 --n-perm 1000
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from qiskit.circuit.library import zz_feature_map
from qiskit.quantum_info import Statevector
from sklearn.svm import SVC

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from src.patient_split import get_patient_disjoint_3pool_split

ap = argparse.ArgumentParser()
ap.add_argument("--seed", type=int, default=42)
ap.add_argument("--n-b", type=int, default=200)
ap.add_argument("--n-c", type=int, default=100)
ap.add_argument("--n-perm", type=int, default=1000)
ap.add_argument("--out", default=str(ROOT / "results" / "final"))
args = ap.parse_args()
out = Path(args.out)

tun = pd.read_csv(out / "per_seed" / f"tuning_seed{args.seed}.csv")
best = json.loads(tun[tun.model == "QSVM_ZZ"].iloc[0].best_params)
alpha, reps, C = best["alpha"], best["reps"], best["C"]
print(f"Tuned ZZ config (seed {args.seed}): alpha={alpha}, reps={reps}, C={C}")

y = np.load(ROOT / "features" / "y_labels.npy")
g = np.load(ROOT / "features" / "patient_groups.npy", allow_pickle=True)
a, b, c, _ = get_patient_disjoint_3pool_split(y, g, seed=args.seed)
z = np.load(out / "cache" / f"bn_seed{args.seed}.npz", allow_pickle=True)
ZB, ZC, yB, yC = z["ZB"], z["ZC"], y[b], y[c]


def balanced(yv, n):
    return np.sort(np.concatenate([np.where(yv == 0)[0][: n // 2], np.where(yv == 1)[0][: n // 2]]))


sb, sc = balanced(yB, args.n_b), balanced(yC, args.n_c)
fmap = zz_feature_map(feature_dimension=8, reps=reps, entanglement="linear")
sv = lambda X: np.array([Statevector(fmap.assign_parameters(x)).data for x in X])
pB, pC = sv(alpha * ZB[sb]), sv(alpha * ZC[sc])
KBB, KCB = np.abs(pB @ pB.conj().T) ** 2, np.abs(pC @ pB.conj().T) ** 2
yBs, yCs = yB[sb], yC[sc]

real = float((SVC(kernel="precomputed", C=C).fit(KBB, yBs).predict(KCB) == yCs).mean())
rng = np.random.RandomState(0)
null = np.array([(SVC(kernel="precomputed", C=C).fit(KBB, rng.permutation(yBs)).predict(KCB) == yCs).mean()
                 for _ in range(args.n_perm)])
p = (np.sum(null >= real) + 1) / (args.n_perm + 1)
res = dict(real_accuracy=real, n_perm=args.n_perm, null_mean=float(null.mean()), null_sd=float(null.std()),
           null_p05=float(np.percentile(null, 5)), null_p95=float(np.percentile(null, 95)),
           share_ge_0p73=float((null >= 0.73).mean()), share_le_0p27=float((null <= 0.27).mean()), p_value=float(p))
json.dump(res, open(out / "permutation_null_ideal.json", "w"), indent=2)
print(f"Real labels: accuracy {real:.3f}")
print(f"Shuffled-label null ({args.n_perm} permutations): mean {res['null_mean']:.3f}, SD {res['null_sd']:.3f}, "
      f"5-95% [{res['null_p05']:.2f}, {res['null_p95']:.2f}]")
print(f"Share of permutations >= 0.73: {res['share_ge_0p73']:.1%} | <= 0.27: {res['share_le_0p27']:.1%}")
print(f"Permutation p-value for the real accuracy: {p:.4f}")
print(f"Saved {out / 'permutation_null_ideal.json'}")
