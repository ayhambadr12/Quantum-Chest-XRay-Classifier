#!/usr/bin/env python3
"""
run_final_evaluation.py  --  leakage-free, equal-effort benchmark
=================================================================
Quantum-kernel SVMs vs classical baselines on CheXNet features.

PROTOCOL (per seed)
  Pool A : trains ONLY the supervised bottleneck (1024 -> 8).  No quantum.
  Pool B : 800 patients (1 image each, balanced).  ALL tuning, SVM fitting and
           Platt calibration happen here, via 5-fold StratifiedGroupKFold.
  Pool C : 400 patients (1 image each, balanced).  Evaluated ONCE.
  A, B, C are patient-disjoint (src/patient_split.py asserts this; patient ids
  come from the corrected extract_patient_id in src/data_loader.py).

MODELS (identical tuning effort, identical Platt calibration for all)
  QSVM_ZZ, QSVM_Z (no entanglement), QSVM_PauliZX   -- ideal statevector kernels
  RBF_8D, LR_8D                                      -- classical on bottleneck features
  LR_raw1024, RBF_raw1024                            -- classical on raw CheXNet features
  RBF_randomBN                                       -- ablation: UNTRAINED bottleneck

Tuning criterion: mean 5-fold CV AUC on Pool B.  Then OOF decision values at the
chosen setting -> Platt scaling (A, B) -> applied to Pool C.  Grid edges are flagged.

USAGE (project root)
  python scripts/run_final_evaluation.py --quick          # 1 seed, small grids: test run
  python scripts/run_final_evaluation.py                  # full: 5 seeds
  python scripts/run_final_evaluation.py --aggregate-only # rebuild tables from saved seeds
Re-running skips seeds already finished (use --force to redo).
Outputs: results/final/  (see bottom of this docstring's printout at the end of a run)
"""
import argparse
import hashlib
import json
import platform
import sys
import time
from importlib import metadata
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, brier_score_loss, confusion_matrix, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from src.patient_split import get_patient_disjoint_3pool_split  # noqa: E402

FEAT = ROOT / "features"
DEFAULT_SEEDS = [42, 101, 202, 303, 404]
BOTTLENECK_DIM = 8


# --------------------------------------------------------------------------- grids
def get_grids(quick: bool) -> dict:
    if quick:
        return dict(alpha=[0.25, 0.5], reps=[1], C_kernel=[0.1, 1.0, 10.0],
                    C_rbf=[1.0, 10.0], gamma_rbf8=[0.1, 1.0],
                    C_lr=[0.01, 0.1, 1.0], C_rbf_raw=[1.0, 10.0], gamma_rbf_raw=[1e-4, 1e-3])
    return dict(
        alpha=[0.025, 0.05, 0.1, 0.25, 0.5, 1.0],
        reps=[1, 2],
        C_kernel=[0.01, 0.03, 0.1, 0.3, 1.0, 3.0, 10.0, 30.0, 100.0, 300.0, 1000.0],
        C_rbf=[0.01, 0.03, 0.1, 0.3, 1.0, 3.0, 10.0, 30.0, 100.0, 300.0, 1000.0],
        gamma_rbf8=[1e-3, 3e-3, 1e-2, 3e-2, 0.1, 0.3, 1.0, 3.0],
        C_lr=[1e-4, 3e-4, 1e-3, 3e-3, 1e-2, 3e-2, 0.1, 0.3, 1.0, 3.0, 10.0, 100.0],
        C_rbf_raw=[0.1, 1.0, 3.0, 10.0, 30.0, 100.0],
        gamma_rbf_raw=[1e-5, 3e-5, 1e-4, 3e-4, 1e-3, 3e-3],
    )


# --------------------------------------------------------------------------- helpers
def sigmoid(d):
    return 1.0 / (1.0 + np.exp(-np.clip(d, -50, 50)))


def ece_score(y, p, n_bins=5):
    bins = np.linspace(0, 1, n_bins + 1)
    idx = np.clip(np.digitize(p, bins) - 1, 0, n_bins - 1)
    e = 0.0
    for b in range(n_bins):
        m = idx == b
        if m.any():
            e += m.mean() * abs(y[m].mean() - p[m].mean())
    return float(e)


def source_of(fname) -> str:
    f = str(fname)
    if f.startswith("NORMAL2-IM"):
        return "NORMAL2-IM"
    if f.startswith("IM-"):
        return "IM"
    if f.startswith("person"):
        return "person"
    return "other"


def metrics_from(y, d, p):
    """d = SVM/LR decision values on Pool C, p = Platt-calibrated probabilities."""
    d = np.asarray(d)
    pred = (p >= 0.5).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    sens = tp / (tp + fn)
    spec = tn / (tn + fp)
    prec = tp / (tp + fp) if (tp + fp) else 0.0
    f1 = 2 * prec * sens / (prec + sens) if (prec + sens) else 0.0
    p_raw = sigmoid(d)
    return dict(
        accuracy=accuracy_score(y, pred), sensitivity=sens, specificity=spec, precision=prec, f1=f1,
        auc=roc_auc_score(y, d), brier=brier_score_loss(y, p), ece=ece_score(y, p),
        acc_native_threshold=accuracy_score(y, (d >= 0).astype(int)),
        brier_uncal=brier_score_loss(y, p_raw), ece_uncal=ece_score(y, p_raw),
        tn=int(tn), fp=int(fp), fn=int(fn), tp=int(tp),
    )


def md5_array(a) -> str:
    return hashlib.md5(np.ascontiguousarray(a).tobytes()).hexdigest()[:12]


def pkg_version(name):
    try:
        return metadata.version(name)
    except Exception:
        return "not installed"


# --------------------------------------------------------------------------- bottleneck
def class_weights_tensor(y):
    try:
        import torch
    except ImportError:
        return None
    n = len(y)
    n0, n1 = int((y == 0).sum()), int((y == 1).sum())
    return torch.tensor([n / (2.0 * n0), n / (2.0 * n1)], dtype=torch.float32)


def bottleneck_features(seed, XA_s, yA, XB_s, XC_s, idx_A, xhash, epochs, cache_dir):
    key = f"{xhash}|{seed}|{epochs}|{md5_array(idx_A)}"
    path = cache_dir / f"bn_seed{seed}.npz"
    if path.exists():
        z = np.load(path, allow_pickle=True)
        if str(z["key"]) == key:
            print("  bottleneck: loaded from cache")
            return z["ZB"], z["ZC"]
    from src.bottleneck import fit_bottleneck, transform_bottleneck
    t = time.time()
    bn = fit_bottleneck(XA_s, yA, bottleneck_dim=BOTTLENECK_DIM, epochs=epochs, batch_size=32,
                        lr=1e-3, seed=seed, verbose=False, class_weights=class_weights_tensor(yA))
    ZB, ZC = transform_bottleneck(bn, XB_s), transform_bottleneck(bn, XC_s)
    print(f"  bottleneck trained on Pool A ({len(yA)} images) in {time.time()-t:.0f}s")
    np.savez_compressed(path, key=key, ZB=ZB, ZC=ZC)
    return ZB, ZC


def random_bottleneck_features(seed, XB_s, XC_s):
    """UNTRAINED bottleneck (random weights) -> shows how much supervised training matters."""
    try:
        import torch
        from src.bottleneck import QuantumFeatureBottleneck, transform_bottleneck
    except Exception as e:
        print(f"  (random-bottleneck ablation skipped: {type(e).__name__})")
        return None
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(seed)
    m = QuantumFeatureBottleneck(in_features=XB_s.shape[1], bottleneck_dim=BOTTLENECK_DIM).to(dev)
    m.eval()
    return transform_bottleneck(m, XB_s, device=dev), transform_bottleneck(m, XC_s, device=dev)


# --------------------------------------------------------------------------- quantum kernels
def make_fmap(name, reps):
    from qiskit.circuit.library import pauli_feature_map, z_feature_map, zz_feature_map
    if name == "ZZ":
        return zz_feature_map(feature_dimension=BOTTLENECK_DIM, reps=reps, entanglement="linear")
    if name == "Z":
        return z_feature_map(feature_dimension=BOTTLENECK_DIM, reps=reps)
    if name == "PauliZX":
        return pauli_feature_map(feature_dimension=BOTTLENECK_DIM, reps=reps, paulis=["Z", "X"],
                                 entanglement="linear")
    raise ValueError(name)


def statevectors(fmap, X):
    from qiskit.quantum_info import Statevector
    return np.array([Statevector(fmap.assign_parameters(x)).data for x in X])


def get_kernel(name, reps, alpha, ZB, ZC, seed, zhash, cache_dir):
    """Exact (noiseless) fidelity kernel K(x,z)=|<psi(x)|psi(z)>|^2 on alpha-scaled features."""
    path = cache_dir / f"K_seed{seed}_{name}_r{reps}_a{alpha}.npz"
    if path.exists():
        z = np.load(path, allow_pickle=True)
        if str(z["key"]) == zhash:
            return z["KBB"].astype(np.float64), z["KCB"].astype(np.float64)
    fmap = make_fmap(name, reps)
    psiB, psiC = statevectors(fmap, alpha * ZB), statevectors(fmap, alpha * ZC)
    KBB = (np.abs(psiB @ psiB.conj().T) ** 2).astype(np.float32)
    KCB = (np.abs(psiC @ psiB.conj().T) ** 2).astype(np.float32)
    np.savez_compressed(path, key=zhash, KBB=KBB, KCB=KCB)
    return KBB.astype(np.float64), KCB.astype(np.float64)


def kernel_diagnostics(KBB, yB):
    n = len(yB)
    off = KBB[~np.eye(n, dtype=bool)]
    ypm = 2.0 * yB - 1.0
    kta = float(ypm @ KBB @ ypm / (n * np.linalg.norm(KBB)))
    ev = np.linalg.eigvalsh(KBB)
    ev = ev[ev > 1e-12]
    pr = ev / ev.sum()
    return dict(mean_offdiag=float(off.mean()), var_offdiag=float(off.var()), kta=kta,
                eff_rank=float(np.exp(-(pr * np.log(pr)).sum())))


# --------------------------------------------------------------------------- model specs
def grid_of(**axes):
    keys = list(axes)
    out = [{}]
    for k in keys:
        out = [{**o, k: v} for o in out for v in axes[k]]
    return out


def spec_lr(name, ZB, yB, ZC, grid):
    def cv(p, tr, va):
        return LogisticRegression(C=p["C"], max_iter=5000).fit(ZB[tr], yB[tr]).decision_function(ZB[va])

    def test(p):
        return LogisticRegression(C=p["C"], max_iter=5000).fit(ZB, yB).decision_function(ZC)
    return dict(name=name, grid=grid, cv=cv, test=test)


def spec_rbf(name, ZB, yB, ZC, grid):
    def cv(p, tr, va):
        return SVC(kernel="rbf", C=p["C"], gamma=p["gamma"]).fit(ZB[tr], yB[tr]).decision_function(ZB[va])

    def test(p):
        return SVC(kernel="rbf", C=p["C"], gamma=p["gamma"]).fit(ZB, yB).decision_function(ZC)
    return dict(name=name, grid=grid, cv=cv, test=test)


def spec_qsvm(name, kmap, ZB, yB, ZC, grids, seed, zhash, cache_dir, diag_rows):
    mem = {}

    def kern(p):
        k = (p["alpha"], p["reps"])
        if k not in mem:
            mem[k] = get_kernel(kmap, p["reps"], p["alpha"], ZB, ZC, seed, zhash, cache_dir)
            d = kernel_diagnostics(mem[k][0], yB)
            diag_rows.append(dict(seed=seed, map=kmap, reps=p["reps"], alpha=p["alpha"], **d))
        return mem[k]

    def cv(p, tr, va):
        KBB, _ = kern(p)
        return SVC(kernel="precomputed", C=p["C"]).fit(KBB[np.ix_(tr, tr)], yB[tr]).decision_function(KBB[np.ix_(va, tr)])

    def test(p):
        KBB, KCB = kern(p)
        return SVC(kernel="precomputed", C=p["C"]).fit(KBB, yB).decision_function(KCB)
    return dict(name=name,
                grid=grid_of(alpha=grids["alpha"], reps=grids["reps"], C=grids["C_kernel"]),
                cv=cv, test=test)


def edge_flags(best, grid):
    flags = []
    for k in grid[0]:
        vals = sorted(set(p[k] for p in grid))
        if len(vals) > 2 and best[k] in (vals[0], vals[-1]):
            flags.append(k)
    return ",".join(flags)


def tune_and_calibrate(spec, yB, folds):
    best, best_s = None, -1.0
    for params in spec["grid"]:
        s = float(np.mean([roc_auc_score(yB[va], spec["cv"](params, tr, va)) for tr, va in folds]))
        if s > best_s + 1e-12:
            best, best_s = params, s
    oof = np.zeros(len(yB))
    for tr, va in folds:
        oof[va] = spec["cv"](best, tr, va)
    platt = LogisticRegression(C=1e6, max_iter=1000).fit(oof.reshape(-1, 1), yB)
    dC = spec["test"](best)
    pC = platt.predict_proba(dC.reshape(-1, 1))[:, 1]
    return dict(best=best, cv_auc=best_s, edge=edge_flags(best, spec["grid"]),
                platt_A=float(platt.coef_[0, 0]), platt_B=float(platt.intercept_[0]), d=dC, p=pC)


# --------------------------------------------------------------------------- one seed
def run_seed(seed, X, y, g, fnames, args, grids, out, xhash):
    per_seed = out / "per_seed"
    cache = out / "cache"
    if (per_seed / f"metrics_seed{seed}.csv").exists() and (cache / f"bn_seed{seed}.npz").exists() and not args.force:
        print(f"seed {seed}: already done (use --force to redo)")
        return
    t0 = time.time()
    print(f"\n=== seed {seed} ===")
    a, b, c, meta = get_patient_disjoint_3pool_split(y, g, seed=seed)
    if len(a) % 32 == 1:      # a final batch of size 1 would crash BatchNorm in the bottleneck
        a = a[:-1]            # Pool A order is already shuffled, so this drops one random image
    print(f"  pools: A {len(a)} imgs/{meta['pool_a_patients']} pts | "
          f"B {len(b)}/{meta['pool_b_patients']} | C {len(c)}/{meta['pool_c_patients']} | zero overlap asserted")
    src_counts = {pool: pd.Series([source_of(fnames[i]) for i in idx]).value_counts().to_dict()
                  for pool, idx in [("A", a), ("B", b), ("C", c)]}
    meta["source_counts"] = src_counts
    (out / "splits").mkdir(exist_ok=True)
    json.dump({"seed": seed, "meta": meta,
               "pool_A_patients": sorted(set(map(str, g[a]))),
               "pool_B_patients": sorted(set(map(str, g[b]))),
               "pool_C_patients": sorted(set(map(str, g[c])))},
              open(out / "splits" / f"patient_ids_seed{seed}.json", "w"))

    yA, yB, yC, gB = y[a], y[b], y[c], g[b]
    scA = StandardScaler().fit(X[a])                      # bottleneck input scaling: fit on Pool A only
    XA_s, XB_s, XC_s = scA.transform(X[a]), scA.transform(X[b]), scA.transform(X[c])
    ZB, ZC = bottleneck_features(seed, XA_s, yA, XB_s, XC_s, a, xhash, args.epochs, cache)
    zhash = md5_array(np.vstack([ZB, ZC]))

    folds = list(StratifiedGroupKFold(5, shuffle=True, random_state=seed).split(ZB, yB, gB))
    specs = []

    # classical on the raw 1024-D features (standardised on Pool B)
    scB = StandardScaler().fit(X[b])
    RB, RC = scB.transform(X[b]), scB.transform(X[c])
    specs.append(spec_lr("LR_raw1024", RB, yB, RC, grid_of(C=grids["C_lr"])))
    specs.append(spec_rbf("RBF_raw1024", RB, yB, RC, grid_of(C=grids["C_rbf_raw"], gamma=grids["gamma_rbf_raw"])))
    # classical on the 8-D bottleneck features
    specs.append(spec_lr("LR_8D", ZB, yB, ZC, grid_of(C=grids["C_lr"])))
    specs.append(spec_rbf("RBF_8D", ZB, yB, ZC, grid_of(C=grids["C_rbf"], gamma=grids["gamma_rbf8"])))
    # untrained-bottleneck ablation
    if not args.no_random_bn:
        rb = random_bottleneck_features(seed, XB_s, XC_s)
        if rb is not None:
            specs.append(spec_rbf("RBF_randomBN", rb[0], yB, rb[1],
                                  grid_of(C=grids["C_rbf"], gamma=grids["gamma_rbf8"])))
    # quantum kernels
    diag_rows = []
    for kmap in args.maps:
        specs.append(spec_qsvm(f"QSVM_{kmap}", kmap, ZB, yB, ZC, grids, seed, zhash, cache, diag_rows))

    met_rows, tune_rows, pred_rows = [], [], []
    for spec in specs:
        t = time.time()
        r = tune_and_calibrate(spec, yB, folds)
        m = metrics_from(yC, r["d"], r["p"])
        met_rows.append(dict(seed=seed, model=spec["name"], cv_auc_poolB=r["cv_auc"],
                             platt_A=r["platt_A"], platt_B=r["platt_B"], **m))
        tune_rows.append(dict(seed=seed, model=spec["name"], best_params=json.dumps(r["best"]),
                              cv_auc_poolB=r["cv_auc"], on_grid_edge=r["edge"], n_configs=len(spec["grid"])))
        for i, gi in enumerate(c):
            pred_rows.append(dict(seed=seed, model=spec["name"], idx=int(gi), patient_id=str(g[gi]),
                                  filename=str(fnames[gi]), source=source_of(fnames[gi]), y_true=int(yC[i]),
                                  decision=float(r["d"][i]), p_raw=float(sigmoid(r["d"][i])), p_platt=float(r["p"][i])))
        print(f"  {spec['name']:<13} acc {m['accuracy']:.4f} auc {m['auc']:.4f} ece {m['ece']:.3f} "
              f"| best {r['best']} edge[{r['edge']}] ({time.time()-t:.0f}s)")

    per_seed.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(pred_rows).to_csv(per_seed / f"predictions_seed{seed}.csv", index=False)
    pd.DataFrame(tune_rows).to_csv(per_seed / f"tuning_seed{seed}.csv", index=False)
    pd.DataFrame(diag_rows).to_csv(per_seed / f"kernel_diag_seed{seed}.csv", index=False)
    json.dump(meta, open(per_seed / f"meta_seed{seed}.json", "w"), default=str)
    pd.DataFrame(met_rows).to_csv(per_seed / f"metrics_seed{seed}.csv", index=False)   # written LAST = "done" marker
    print(f"  seed {seed} finished in {(time.time()-t0)/60:.1f} min")


# --------------------------------------------------------------------------- aggregation
def load_all(out, seeds):
    ps = out / "per_seed"
    files = [s for s in seeds if (ps / f"metrics_seed{s}.csv").exists()]
    cat = lambda pat: pd.concat([pd.read_csv(ps / pat.format(s)) for s in files], ignore_index=True)
    return files, cat("metrics_seed{}.csv"), cat("predictions_seed{}.csv"), cat("tuning_seed{}.csv"), cat("kernel_diag_seed{}.csv")


def cluster_bootstrap(pred, models, pairs, n_boot, rng):
    """Resample PATIENTS (all their rows across seeds) with replacement; pooled calibrated probabilities."""
    base = None
    cols = {}
    for m in models:
        d = pred[pred.model == m].sort_values(["seed", "idx"]).reset_index(drop=True)
        if base is None:
            base = d
        assert (d.idx.values == base.idx.values).all() and (d.seed.values == base.seed.values).all()
        cols[m] = d.p_platt.values
    y = base.y_true.values
    uniq, inv = np.unique(base.patient_id.values, return_inverse=True)
    n = len(uniq)
    corr = {m: ((cols[m] >= 0.5).astype(int) == y).astype(float) for m in models}
    acc = {m: np.empty(n_boot) for m in models}
    auc = {m: np.empty(n_boot) for m in models}
    for i in range(n_boot):
        w = rng.multinomial(n, np.ones(n) / n)[inv].astype(float)
        for m in models:
            acc[m][i] = (w * corr[m]).sum() / w.sum()
            auc[m][i] = roc_auc_score(y, cols[m], sample_weight=w)
    ci = lambda v: [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]
    single = [dict(model=m, n_rows=len(y), n_patients=int(n),
                   acc_pooled=float(corr[m].mean()), acc_ci_lo=ci(acc[m])[0], acc_ci_hi=ci(acc[m])[1],
                   auc_pooled=float(roc_auc_score(y, cols[m])), auc_ci_lo=ci(auc[m])[0], auc_ci_hi=ci(auc[m])[1])
              for m in models]
    paired = []
    for a, b in pairs:
        if a not in cols or b not in cols:
            continue
        bb = int(((corr[a] == 1) & (corr[b] == 0)).sum())
        cc = int(((corr[a] == 0) & (corr[b] == 1)).sum())
        p_mc = float(stats.binomtest(min(bb, cc), bb + cc, 0.5).pvalue) if bb + cc else 1.0
        da, dd = acc[a] - acc[b], auc[a] - auc[b]
        paired.append(dict(model_a=a, model_b=b,
                           acc_diff=float(corr[a].mean() - corr[b].mean()), acc_diff_ci_lo=ci(da)[0], acc_diff_ci_hi=ci(da)[1],
                           auc_diff=float(roc_auc_score(y, cols[a]) - roc_auc_score(y, cols[b])),
                           auc_diff_ci_lo=ci(dd)[0], auc_diff_ci_hi=ci(dd)[1],
                           a_right_b_wrong=bb, a_wrong_b_right=cc, mcnemar_exact_p=p_mc))
    return pd.DataFrame(single), pd.DataFrame(paired)


def aggregate(out, seeds, n_boot):
    files, met, pred, tun, diag = load_all(out, seeds)
    if not files:
        print("no finished seeds found")
        return
    print(f"\nAggregating seeds: {files}")
    cols = ["accuracy", "sensitivity", "specificity", "precision", "f1", "auc", "brier", "ece",
            "acc_native_threshold", "brier_uncal", "ece_uncal"]
    summ = met.groupby("model")[cols].agg(["mean", "std"])
    summ.columns = [f"{a}_{b}" for a, b in summ.columns]
    summ.to_csv(out / "summary_main_table.csv")
    fmt = pd.DataFrame({c: [f"{met[met.model == m][c].mean():.4f} ± {met[met.model == m][c].std():.4f}"
                            for m in summ.index] for c in cols}, index=summ.index)
    fmt.to_csv(out / "summary_main_table_formatted.csv")
    print("\n=== Pool C, mean ± SD over seeds (Platt-calibrated, n=400 per seed) ===")
    print(fmt[["accuracy", "sensitivity", "specificity", "auc", "brier", "ece"]].to_string())

    tun.to_csv(out / "tuning_selected_all_seeds.csv", index=False)
    diag_s = diag.groupby(["map", "reps", "alpha"])[["mean_offdiag", "var_offdiag", "kta", "eff_rank"]].mean().reset_index()
    diag.to_csv(out / "kernel_diagnostics_all.csv", index=False)
    diag_s.to_csv(out / "kernel_diagnostics_mean_over_seeds.csv", index=False)
    edge = tun[tun.on_grid_edge.fillna("") != ""]
    print(f"\nGrid-edge warnings: {len(edge)} of {len(tun)} tuned models have a best value on the grid boundary.")
    if len(edge):
        print(edge.groupby("model").size().to_string())

    pred.to_csv(out / "predictions_poolC_all_seeds.csv", index=False)

    models = list(summ.index)
    pairs = [("QSVM_ZZ", "RBF_8D"), ("QSVM_ZZ", "LR_8D"), ("QSVM_ZZ", "LR_raw1024"), ("QSVM_ZZ", "RBF_raw1024"),
             ("QSVM_ZZ", "QSVM_Z"), ("QSVM_ZZ", "QSVM_PauliZX"), ("LR_raw1024", "LR_8D"), ("LR_raw1024", "RBF_8D")]
    rng = np.random.RandomState(12345)
    single, paired = cluster_bootstrap(pred, models, pairs, n_boot, rng)
    single.to_csv(out / "pooled_model_cis.csv", index=False)
    # per-seed paired differences (mean +- SD over seeds)
    ps_rows = []
    for a, b in pairs:
        A, B = met[met.model == a].set_index("seed"), met[met.model == b].set_index("seed")
        if A.empty or B.empty:
            continue
        for metric in ["accuracy", "auc", "sensitivity", "specificity"]:
            diff = (A[metric] - B[metric]).dropna()
            ps_rows.append(dict(model_a=a, model_b=b, metric=metric, mean_diff=diff.mean(), sd_diff=diff.std(),
                                n_seeds=len(diff), seeds_a_better=int((diff > 0).sum())))
    paired.to_csv(out / "paired_stats_cluster_bootstrap.csv", index=False)
    pd.DataFrame(ps_rows).to_csv(out / "paired_stats_per_seed.csv", index=False)
    print("\n=== Paired comparisons (patient-level bootstrap, pooled over seeds) ===")
    print(paired.round(4).to_string(index=False))

    # confident errors
    ce_rows = []
    for m in ["QSVM_ZZ", "LR_raw1024", "RBF_8D"]:
        d = pred[pred.model == m]
        wrong = (d.p_platt >= 0.5).astype(int) != d.y_true
        conf = wrong & ((d.p_platt > 0.9) | (d.p_platt < 0.1))
        ce_rows.append(d[conf].assign(model=m))
        print(f"{m}: {int(wrong.sum())} errors, {int(conf.sum())} confident (p>0.9 or p<0.1) "
              f"= {conf.sum() / max(wrong.sum(), 1):.0%} of errors")
    pd.concat(ce_rows).to_csv(out / "confident_errors.csv", index=False)

    # accuracy by image source
    sb = (pred.assign(correct=((pred.p_platt >= 0.5).astype(int) == pred.y_true))
          .groupby(["model", "y_true", "source"]).agg(n=("correct", "size"), accuracy=("correct", "mean")).reset_index())
    sb.to_csv(out / "source_breakdown_poolC.csv", index=False)

    meta = dict(timestamp_utc=time.strftime("%Y-%m-%d %H:%M:%S", time.gmtime()), seeds_finished=files,
                n_bootstrap=n_boot, python=sys.version.split()[0], platform=platform.platform(),
                versions={p: pkg_version(p) for p in ["numpy", "scipy", "scikit-learn", "pandas", "torch",
                                                      "qiskit", "qiskit-aer", "torchxrayvision"]})
    json.dump(meta, open(out / "run_metadata.json", "w"), indent=2)
    print(f"\nAll outputs in {out}")


# --------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=DEFAULT_SEEDS)
    ap.add_argument("--quick", action="store_true", help="1 seed, tiny grids (smoke test)")
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--maps", nargs="+", default=["ZZ", "Z", "PauliZX"])
    ap.add_argument("--no-random-bn", action="store_true")
    ap.add_argument("--n-boot", type=int, default=1000)
    ap.add_argument("--out", default=str(ROOT / "results" / "final"))
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--aggregate-only", action="store_true")
    args = ap.parse_args()
    out = Path(args.out)
    if args.quick:
        out = out.parent / (out.name + "_quick")
        args.seeds = args.seeds[:1]
    (out / "cache").mkdir(parents=True, exist_ok=True)
    (out / "per_seed").mkdir(parents=True, exist_ok=True)

    if not args.aggregate_only:
        X = np.load(FEAT / "X_features.npy")
        y = np.load(FEAT / "y_labels.npy")
        g = np.load(FEAT / "patient_groups.npy", allow_pickle=True)
        fn = np.load(FEAT / "image_filenames.npy", allow_pickle=True)
        assert len(X) == len(y) == len(g) == len(fn)
        n_const = int((X.std(0) == 0).sum())
        print(f"{len(y)} images, {len(set(g))} patient ids (expect 3118), {n_const} constant features (expect ~121)")
        if len(set(g)) > 3200 or n_const > 500:
            sys.exit("STOP: features/patient ids look un-fixed. Re-run `python -m src.feature_extractor` first.")
        grids = get_grids(args.quick)
        json.dump(dict(grids=grids, args={k: str(v) for k, v in vars(args).items()}),
                  open(out / "run_config.json", "w"), indent=2)
        xhash = md5_array(X)
        for seed in args.seeds:
            run_seed(seed, X, y, g, fn, args, grids, out, xhash)
    aggregate(out, args.seeds, args.n_boot)


if __name__ == "__main__":
    main()
