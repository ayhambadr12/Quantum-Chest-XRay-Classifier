#!/usr/bin/env python3
"""
run_noisy_simulation.py -- controlled noise experiment (run AFTER run_final_evaluation.py)
==========================================================================================
Question: how much does hardware-like noise hurt the quantum-kernel SVM, and is it noise,
shot sampling, or the small training set that causes the drop?

Same pipeline, same patients, same tuned hyper-parameters (alpha, reps, C) for the ZZ feature
map, evaluated on a balanced SUBSET of Pool B (train) and Pool C (test) because noisy
kernels need one circuit per kernel entry. FOUR variants on the identical subset:
  ideal            exact statevector kernel
  shots_only       Aer, no noise model, finite shots           (isolates shot-sampling noise)
  noisy_diag1      Aer + depolarizing noise, train-kernel diagonal forced to 1
                   (what qiskit-machine-learning's FidelityQuantumKernel does)
  noisy_diag_sim   Aer + depolarizing noise, diagonal also simulated (<1 under noise)
Each variant is reported with the native SVM threshold AND after Platt re-calibration on the
noisy training kernel (OOF), so threshold shift is separated from loss of ranking quality (AUC).

Kernel entry = P(all-zeros) of  U(x) then U(z)^dagger, estimated from `shots` shots.
Circuits are transpiled to {u3, cx}; the noise model (src/noise_model.py: 1% 1-qubit,
2% 2-qubit depolarizing) is attached to those gates.

USAGE:  python scripts/run_noisy_simulation.py --n-b 200 --n-c 100 --shots 1024
        (try --n-b 16 --n-c 8 --shots 128 first to check it runs; it prints a time estimate)
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, confusion_matrix, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.svm import SVC

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from src.patient_split import get_patient_disjoint_3pool_split  # noqa: E402

D = 8


def scaled_noise_model(scale):
    """Depolarizing noise: 1% (1-qubit) and 2% (2-qubit) times `scale` (scale=1 reproduces src/noise_model.py)."""
    from qiskit_aer.noise import NoiseModel, depolarizing_error
    nm = NoiseModel()
    p1, p2 = min(0.01 * scale, 0.75), min(0.02 * scale, 0.9375)
    nm.add_all_qubit_quantum_error(depolarizing_error(p1, 1), ["u1", "u2", "u3", "rx", "ry", "rz", "h", "x", "y", "z", "sx", "sxdg", "s", "sdg", "t", "tdg", "id"])
    nm.add_all_qubit_quantum_error(depolarizing_error(p2, 2), ["cx", "cz", "cp", "ecr", "swap"])
    return nm


def ece_score(y, p, n_bins=5):
    bins = np.linspace(0, 1, n_bins + 1)
    idx = np.clip(np.digitize(p, bins) - 1, 0, n_bins - 1)
    return float(sum((idx == b).mean() * abs(y[idx == b].mean() - p[idx == b].mean()) for b in range(n_bins) if (idx == b).any()))


def make_fmap(reps):
    from qiskit.circuit.library import zz_feature_map
    return zz_feature_map(feature_dimension=D, reps=reps, entanglement="linear")


def exact_kernels(fmap, XB, XC):
    from qiskit.quantum_info import Statevector
    sv = lambda X: np.array([Statevector(fmap.assign_parameters(x)).data for x in X])
    pB, pC = sv(XB), sv(XC)
    return np.abs(pB @ pB.conj().T) ** 2, np.abs(pC @ pB.conj().T) ** 2


def build_template(fmap):
    from qiskit import transpile
    from qiskit.circuit import Parameter
    a = [Parameter(f"a{i}") for i in range(D)]
    b = [Parameter(f"b{i}") for i in range(D)]
    fx = fmap.assign_parameters(dict(zip(fmap.parameters, a)))
    fz = fmap.assign_parameters(dict(zip(fmap.parameters, b)))
    qc = fx.compose(fz.inverse())
    qc.measure_all()
    return transpile(qc, basis_gates=["u3", "cx"], optimization_level=0), a, b


def pair_probs(tqc, pa, pb, Xa, Xb, pairs, backend, shots, chunk, label, seed0):
    probs = np.empty(len(pairs))
    t0 = time.time()
    zero = "0" * D
    for s in range(0, len(pairs), chunk):
        sub = pairs[s:s + chunk]
        circs = [tqc.assign_parameters({**dict(zip(pa, Xa[i])), **dict(zip(pb, Xb[j]))}) for i, j in sub]
        # Aer seeds circuit k of a batch with seed+k; offsetting by the chunk start makes every circuit's seed unique
        res = backend.run(circs, shots=shots, seed_simulator=seed0 + s).result()
        for k in range(len(sub)):
            probs[s + k] = res.get_counts(k).get(zero, 0) / shots
        done = s + len(sub)
        if s == 0 or done == len(pairs) or (s // chunk) % 10 == 0:
            el = time.time() - t0
            print(f"    [{label}] {done}/{len(pairs)} circuits, {el:.0f}s elapsed, ~{el / done * (len(pairs) - done):.0f}s left")
    return probs


def sim_kernels(fmap, XB, XC, backend, shots, chunk, label, with_diag, seed0=0):
    tqc, pa, pb = build_template(fmap)
    nB, nC = len(XB), len(XC)
    iu = [(i, j) for i in range(nB) for j in range(i + 1, nB)]
    cross = [(i, j) for i in range(nC) for j in range(nB)]
    diag = [(i, i) for i in range(nB)] if with_diag else []
    pr = pair_probs(tqc, pa, pb, XB, XB, iu + diag, backend, shots, chunk, label + " B-B", seed0)
    KBB = np.eye(nB)
    for (i, j), v in zip(iu, pr[:len(iu)]):
        KBB[i, j] = KBB[j, i] = v
    if with_diag:
        KBB[np.arange(nB), np.arange(nB)] = pr[len(iu):]
    pc = pair_probs(tqc, pa, pb, XC, XB, cross, backend, shots, chunk, label + " C-B", seed0 + 5_000_000)
    KCB = pc.reshape(nC, nB)
    return KBB, KCB


def evaluate_variant(KBB, KCB, yB, gB, yC, C, seed, ideal=None):
    out = {}
    folds = list(StratifiedGroupKFold(5, shuffle=True, random_state=seed).split(KBB, yB, gB))
    oof = np.zeros(len(yB))
    for tr, va in folds:
        oof[va] = SVC(kernel="precomputed", C=C).fit(KBB[np.ix_(tr, tr)], yB[tr]).decision_function(KBB[np.ix_(va, tr)])
    svm = SVC(kernel="precomputed", C=C).fit(KBB, yB)
    d = svm.decision_function(KCB)
    platt = LogisticRegression(C=1e6, max_iter=1000).fit(oof.reshape(-1, 1), yB)
    p = platt.predict_proba(d.reshape(-1, 1))[:, 1]

    def block(pred, prob):
        tn, fp, fn, tp = confusion_matrix(yC, pred, labels=[0, 1]).ravel()
        r = dict(accuracy=float((pred == yC).mean()), sensitivity=float(tp / max(tp + fn, 1)),
                 specificity=float(tn / max(tn + fp, 1)), confusion=[[int(tn), int(fp)], [int(fn), int(tp)]])
        if prob is not None:
            r.update(brier=float(brier_score_loss(yC, prob)), ece=float(ece_score(yC, prob)))
        return r
    out["native_threshold"] = block((d >= 0).astype(int), 1 / (1 + np.exp(-d)))
    out["platt_recalibrated"] = block((p >= 0.5).astype(int), p)
    out["auc"] = float(roc_auc_score(yC, d))
    out["platt_A"], out["platt_B"] = float(platt.coef_[0, 0]), float(platt.intercept_[0])
    dual = np.abs(svm.dual_coef_[0])
    out["svm"] = dict(n_support=int(len(dual)), frac_support_at_C_bound=float(np.mean(dual >= C * (1 - 1e-6))),
                      decision_std_test=float(d.std()))
    if ideal is not None:      # how close is this kernel to a scaled copy of the ideal kernel?
        iu = ~np.eye(len(KBB), dtype=bool)
        x, yv = ideal[0][iu], KBB[iu]
        slope, icpt = np.polyfit(x, yv, 1)
        out["kernel_vs_ideal"] = dict(pearson_r_offdiag=float(np.corrcoef(x, yv)[0, 1]), slope=float(slope),
                                      intercept=float(icpt),
                                      pearson_r_test_train=float(np.corrcoef(ideal[1].ravel(), KCB.ravel())[0, 1]))
    off = KBB[~np.eye(len(KBB), dtype=bool)]
    out["kernel_stats"] = dict(mean_offdiag_train=float(off.mean()), mean_test_train=float(KCB.mean()),
                               mean_diag_train=float(np.diag(KBB).mean()))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--n-b", type=int, default=200)
    ap.add_argument("--n-c", type=int, default=100)
    ap.add_argument("--shots", type=int, default=1024)
    ap.add_argument("--chunk", type=int, default=250)
    ap.add_argument("--out", default=str(ROOT / "results" / "final"))
    ap.add_argument("--skip-shots-only", action="store_true")
    ap.add_argument("--perm-only", action="store_true",
                    help="no circuits: permutation null (shuffled training labels) for the IDEAL kernel, takes seconds")
    ap.add_argument("--n-perm", type=int, default=500)
    ap.add_argument("--noise-scale", type=float, default=1.0,
                    help="multiply the 1%%/2%% depolarizing rates (e.g. 3 or 10) for a noise sweep")
    args = ap.parse_args()
    out = Path(args.out)

    from qiskit_aer import AerSimulator
    from src.noise_model import get_noise_model

    tun = pd.read_csv(out / "per_seed" / f"tuning_seed{args.seed}.csv")
    best = json.loads(tun[tun.model == "QSVM_ZZ"].iloc[0].best_params)
    alpha, reps, C = best["alpha"], best["reps"], best["C"]
    print(f"Using tuned ZZ config from seed {args.seed}: alpha={alpha}, reps={reps}, C={C}")

    y = np.load(ROOT / "features" / "y_labels.npy")
    g = np.load(ROOT / "features" / "patient_groups.npy", allow_pickle=True)
    a, b, c, _ = get_patient_disjoint_3pool_split(y, g, seed=args.seed)
    z = np.load(out / "cache" / f"bn_seed{args.seed}.npz", allow_pickle=True)
    ZB, ZC = z["ZB"], z["ZC"]
    yB, yC, gB = y[b], y[c], g[b]

    def balanced(yv, n):
        i0, i1 = np.where(yv == 0)[0][: n // 2], np.where(yv == 1)[0][: n // 2]
        return np.sort(np.concatenate([i0, i1]))
    sb, sc = balanced(yB, args.n_b), balanced(yC, args.n_c)
    XB, XC = alpha * ZB[sb], alpha * ZC[sc]
    yBs, gBs, yCs = yB[sb], gB[sb], yC[sc]
    print(f"Subset: train {len(sb)} ({int((yBs == 1).sum())} pneumonia), test {len(sc)} ({int((yCs == 1).sum())} pneumonia), shots {args.shots}")

    fmap = make_fmap(reps)
    results = dict(config=dict(seed=args.seed, alpha=alpha, reps=reps, C=C, n_train=len(sb), n_test=len(sc),
                               shots=args.shots, noise="depolarizing 1% 1q / 2% 2q, circuits transpiled to {u3,cx}"))

    KBB, KCB = exact_kernels(fmap, XB, XC)
    if args.perm_only:
        real = SVC(kernel="precomputed", C=C).fit(KBB, yBs).predict(KCB)
        real_acc = float((real == yCs).mean())
        rng = np.random.RandomState(0)
        null = np.array([(SVC(kernel="precomputed", C=C).fit(KBB, rng.permutation(yBs)).predict(KCB) == yCs).mean()
                         for _ in range(args.n_perm)])
        res = dict(real_accuracy=real_acc, n_perm=args.n_perm, null_mean=float(null.mean()), null_sd=float(null.std()),
                   null_p05=float(np.percentile(null, 5)), null_p95=float(np.percentile(null, 95)),
                   p_value_ge_real=float((np.sum(null >= real_acc) + 1) / (args.n_perm + 1)),
                   share_ge_0p73=float((null >= 0.73).mean()), share_le_0p27=float((null <= 0.27).mean()))
        json.dump(res, open(out / "permutation_null_ideal.json", "w"), indent=2)
        print(f"Ideal kernel, real labels: accuracy {real_acc:.3f}")
        print(f"Shuffled-label null over {args.n_perm} permutations: mean {res['null_mean']:.3f}, SD {res['null_sd']:.3f}, "
              f"5-95% [{res['null_p05']:.2f}, {res['null_p95']:.2f}]")
        print(f"Share of permutations with accuracy >= 0.73: {res['share_ge_0p73']:.1%}; <= 0.27: {res['share_le_0p27']:.1%}")
        print(f"Permutation p-value for the real accuracy: {res['p_value_ge_real']:.4f}")
        print(f"Saved {out / 'permutation_null_ideal.json'}")
        return
    ideal_K = (KBB, KCB)
    results["ideal"] = evaluate_variant(KBB, KCB, yBs, gBs, yCs, C, args.seed)

    if not args.skip_shots_only:
        be = AerSimulator(seed_simulator=args.seed)
        KBB, KCB = sim_kernels(fmap, XB, XC, be, args.shots, args.chunk, "shots_only", with_diag=False, seed0=1000 * args.seed)
        results["shots_only"] = evaluate_variant(KBB, KCB, yBs, gBs, yCs, C, args.seed, ideal=ideal_K)

    be = AerSimulator(noise_model=scaled_noise_model(args.noise_scale), seed_simulator=args.seed)
    KBBn, KCBn = sim_kernels(fmap, XB, XC, be, args.shots, args.chunk, "noisy", with_diag=True, seed0=1000 * args.seed + 20_000_000)
    d1 = KBBn.copy()
    np.fill_diagonal(d1, 1.0)
    results["noisy_diag1"] = evaluate_variant(d1, KCBn, yBs, gBs, yCs, C, args.seed, ideal=ideal_K)
    results["noisy_diag_sim"] = evaluate_variant(KBBn, KCBn, yBs, gBs, yCs, C, args.seed, ideal=ideal_K)

    fname = "noisy_results.json" if args.noise_scale == 1.0 else f"noisy_results_x{args.noise_scale:g}.json"
    # single-shuffle sanity check (WEAK: a kernel-vote classifier can amplify one chance label alignment;
    # use --perm-only for the proper permutation null)
    perm = np.random.RandomState(0).permutation(len(yBs))
    for k, (KB_, KC_) in {"ideal": ideal_K, "noisy_diag1": (d1, KCBn)}.items():
        ctl = evaluate_variant(KB_, KC_, yBs[perm], gBs, yCs, C, args.seed)
        results[k]["shuffled_label_control"] = dict(accuracy_native=ctl["native_threshold"]["accuracy"], auc=ctl["auc"])
    json.dump(results, open(out / fname, "w"), indent=2)
    print("\n=== Pool-C subset results (native threshold -> after Platt recalibration) ===")
    print(f"{'variant':<16}{'acc nat':>9}{'sens nat':>10}{'spec nat':>10}{'acc platt':>11}{'sens platt':>11}{'spec platt':>11}{'AUC':>8}")
    for k in ["ideal", "shots_only", "noisy_diag1", "noisy_diag_sim"]:
        if k in results:
            r = results[k]
            n, p = r["native_threshold"], r["platt_recalibrated"]
            print(f"{k:<16}{n['accuracy']:>9.3f}{n['sensitivity']:>10.3f}{n['specificity']:>10.3f}"
                  f"{p['accuracy']:>11.3f}{p['sensitivity']:>11.3f}{p['specificity']:>11.3f}{r['auc']:>8.3f}")
    print("\nKernel scale (hypothesis: noise shrinks test-vs-train values):")
    for k in ["ideal", "shots_only", "noisy_diag1", "noisy_diag_sim"]:
        if k in results:
            s = results[k]["kernel_stats"]
            print(f"  {k:<16} mean train off-diag {s['mean_offdiag_train']:.4f} | mean test-train {s['mean_test_train']:.4f} | mean train diag {s['mean_diag_train']:.3f}")
    print("\nHow close is each kernel to a scaled copy of the ideal one (off-diagonal train entries)?")
    for k in ["shots_only", "noisy_diag1"]:
        if k in results and "kernel_vs_ideal" in results[k]:
            v = results[k]["kernel_vs_ideal"]
            print(f"  {k:<14} Pearson r {v['pearson_r_offdiag']:.4f} | slope {v['slope']:.3f} | intercept {v['intercept']:.3f}")
    print("Single-shuffle check (weak; one random label draw can land far from 50% -- see --perm-only for the real null):")
    for k in ["ideal", "noisy_diag1"]:
        c_ = results[k]["shuffled_label_control"]
        print(f"  {k:<14} accuracy {c_['accuracy_native']:.3f} | AUC {c_['auc']:.3f}")
    print("Support vectors at the C bound (hypothesis: small C -> most are):")
    for k in ["ideal", "noisy_diag1"]:
        v = results[k]["svm"]
        print(f"  {k:<14} {v['frac_support_at_C_bound']:.0%} of {v['n_support']} support vectors at the bound")
    print(f"\nSaved {out / fname}")


if __name__ == "__main__":
    main()