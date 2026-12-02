#!/usr/bin/env python3
"""
Comprehensive Rigorous Evaluation Suite for Hybrid Quantum-Classical Pipeline.
Fulfills all 9 requirements:
1. Per-sample Pool C predictions saved (with patient_id, filename, y_true, scores, probs).
2. Symmetrical tuning on Pool B only (32 quantum configs, 32 RBF configs, CV AUC selection).
3. Full metrics on Pool C (Acc, Sens, Spec, Prec, F1, AUC, Brier, ECE, CM) with mean +/- SD.
4. Paired bootstrap statistics and McNemar's test with effect sizes.
5. Quantum kernel diagnostics (off-diagonal mean/var, KTA, effective rank, eigenvalues, heatmap).
6. Ablations: ZFeatureMap, PauliFeatureMap_ZX, random-weights bottleneck, raw 1024-D baseline.
7. Error analysis of confident misclassifications (P > 0.9 or P < 0.1).
8. Noisy simulation on the final chosen quantum configuration.
9. Housekeeping: metadata/version logging and untruncated sample X-ray generation.
"""

import os
import sys
import time
import json
import logging
from pathlib import Path
from collections import defaultdict
from typing import Dict, List, Tuple, Any

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
from PIL import Image

import torch
import torch.nn as nn
from sklearn.svm import SVC
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.metrics import (
    accuracy_score, roc_auc_score, brier_score_loss, confusion_matrix,
    precision_score, recall_score, f1_score
)
from scipy import stats

# Project Root setup
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import FEATURES_DIR, RESULTS_DIR, FIGURES_DIR, DATA_DIR, CLASSES
from src.patient_split import get_patient_disjoint_3pool_split
from src.bottleneck import QuantumFeatureBottleneck, fit_bottleneck, transform_bottleneck

# Qiskit 2.x
from qiskit.circuit.library import z_feature_map, zz_feature_map, pauli_feature_map
from qiskit.quantum_info import Statevector

SEEDS = [42, 101, 202, 303, 404]
ALPHA_GRID = [0.1, 0.25, 0.5, 1.0]
REPS_GRID = [1, 2]
C_GRID_QUANTUM = [0.1, 1.0, 10.0, 100.0]  # 4 * 2 * 4 = 32 configs

# Classical RBF Grid: 4 C * 8 gamma = 32 configs
C_GRID_RBF = [0.1, 1.0, 10.0, 100.0]
GAMMA_GRID_RBF = [0.001, 0.01, 0.05, 0.1, 0.5, 1.0, 'scale', 'auto']

# Logistic Regression Grid
C_GRID_LR = [0.001, 0.005, 0.01, 0.05, 0.1, 0.25, 0.5, 1.0, 2.0, 5.0, 10.0, 50.0, 100.0, 500.0, 1000.0, 5000.0]

logging.basicConfig(level=logging.INFO, format='%(asctime)s - [%(levelname)s] - %(message)s')
logger = logging.getLogger(__name__)


# =============================================================================
# Helper Metric Computations
# =============================================================================
def compute_ece(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 5) -> Tuple[float, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Computes Expected Calibration Error with uniform bins."""
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    bin_indices = np.clip(np.digitize(y_prob, bins) - 1, 0, n_bins - 1)
    ece = 0.0
    bin_centers, bin_accs, bin_confs, bin_counts = [], [], [], []
    for i in range(n_bins):
        idx = np.where(bin_indices == i)[0]
        count = len(idx)
        bin_counts.append(count)
        center = (bins[i] + bins[i + 1]) / 2.0
        bin_centers.append(center)
        if count > 0:
            acc = float(np.mean(y_true[idx]))
            conf = float(np.mean(y_prob[idx]))
            bin_accs.append(acc)
            bin_confs.append(conf)
            ece += (count / len(y_true)) * np.abs(acc - conf)
        else:
            bin_accs.append(np.nan)
            bin_confs.append(np.nan)
    return ece, np.array(bin_centers), np.array(bin_accs), np.array(bin_confs), np.array(bin_counts), bins


def compute_all_metrics(y_true: np.ndarray, y_pred: np.ndarray, y_prob: np.ndarray) -> Dict[str, Any]:
    """Computes full suite of classification metrics."""
    cm = confusion_matrix(y_true, y_pred)
    tn, fp, fn, tp = cm.ravel()
    acc = accuracy_score(y_true, y_pred)
    sens = recall_score(y_true, y_pred, zero_division=0)
    spec = float(tn / (tn + fp)) if (tn + fp) > 0 else 0.0
    prec = precision_score(y_true, y_pred, zero_division=0)
    f1 = f1_score(y_true, y_pred, zero_division=0)
    auc_val = roc_auc_score(y_true, y_prob)
    brier = brier_score_loss(y_true, y_prob)
    ece_val, _, _, _, _, _ = compute_ece(y_true, y_prob, n_bins=5)

    return {
        'accuracy': float(acc),
        'sensitivity': float(sens),
        'specificity': float(spec),
        'precision': float(prec),
        'f1': float(f1),
        'auc': float(auc_val),
        'brier': float(brier),
        'ece': float(ece_val),
        'confusion_matrix': [[int(tn), int(fp)], [int(fn), int(tp)]],
    }


def compute_statevector_kernel(fmap, X_1: np.ndarray, X_2: np.ndarray, alpha: float = 1.0) -> np.ndarray:
    """Computes exact quantum statevector fidelity kernel matrix with feature scale alpha."""
    psi_1 = np.array([Statevector(fmap.assign_parameters(alpha * x)).data for x in X_1])
    if X_1 is X_2:
        return np.abs(psi_1 @ psi_1.conj().T) ** 2
    psi_2 = np.array([Statevector(fmap.assign_parameters(alpha * x)).data for x in X_2])
    return np.abs(psi_1 @ psi_2.conj().T) ** 2


# =============================================================================
# Housekeeping: Sample X-Ray Figure Generation (Untruncated)
# =============================================================================
def generate_untruncated_sample_xrays(output_path: Path):
    """Regenerates sample X-rays for both Normal and Pneumonia without truncated axes."""
    norm_dir = DATA_DIR / 'train' / 'NORMAL'
    pneum_dir = DATA_DIR / 'train' / 'PNEUMONIA'
    norm_files = sorted(list(norm_dir.glob('*.jpeg')))[:4]
    pneum_files = sorted(list(pneum_dir.glob('*.jpeg')))[:4]

    fig, axes = plt.subplots(2, 4, figsize=(14, 7))
    for i, f in enumerate(norm_files):
        img = Image.open(f).convert('L')
        axes[0, i].imshow(img, cmap='gray')
        axes[0, i].set_title(f"Normal Sample {i+1}\n({f.name})", fontsize=10, fontweight='bold')
        axes[0, i].axis('on')
        axes[0, i].set_xlabel("Width (px)", fontsize=9)
        if i == 0:
            axes[0, i].set_ylabel("NORMAL\nHeight (px)", fontsize=11, fontweight='bold')
        else:
            axes[0, i].set_ylabel("Height (px)", fontsize=9)

    for i, f in enumerate(pneum_files):
        img = Image.open(f).convert('L')
        axes[1, i].imshow(img, cmap='gray')
        axes[1, i].set_title(f"Pneumonia Sample {i+1}\n({f.name})", fontsize=10, fontweight='bold')
        axes[1, i].axis('on')
        axes[1, i].set_xlabel("Width (px)", fontsize=9)
        if i == 0:
            axes[1, i].set_ylabel("PNEUMONIA\nHeight (px)", fontsize=11, fontweight='bold')
        else:
            axes[1, i].set_ylabel("Height (px)", fontsize=9)

    plt.suptitle("Chest X-Ray Dataset Samples (Full Untruncated Coordinate Axes)", fontsize=14, fontweight='bold')
    plt.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    plt.close()
    logger.info("Saved regenerated sample X-ray figure to %s", output_path)


# =============================================================================
# Quantum Tuning on Pool B Only (StratifiedGroupKFold, CV AUC)
# =============================================================================
def tune_quantum_on_pool_b(X_B_8d: np.ndarray, y_B: np.ndarray, groups_B: np.ndarray, seed: int):
    """
    Evaluates 32 configurations on Pool B via 5-fold StratifiedGroupKFold,
    selecting the optimal configuration based purely on CV AUC.
    """
    sgkf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=seed)
    cv_splits = list(sgkf.split(X_B_8d, y_B, groups=groups_B))

    best_score = -1.0
    best_config = None
    all_grid_results = []

    # Precompute the 8 kernel matrices for Pool B (4 alphas x 2 reps)
    kernel_cache = {}
    for reps in REPS_GRID:
        fmap = zz_feature_map(feature_dimension=8, reps=reps, entanglement='linear')
        for alpha in ALPHA_GRID:
            K = compute_statevector_kernel(fmap, X_B_8d, X_B_8d, alpha=alpha)
            kernel_cache[(alpha, reps)] = K

    # Evaluate all 32 combinations (4 alpha x 2 reps x 4 C)
    for reps in REPS_GRID:
        for alpha in ALPHA_GRID:
            K = kernel_cache[(alpha, reps)]
            for C_val in C_GRID_QUANTUM:
                oof_scores = np.zeros(len(y_B))
                for tr_i, val_i in cv_splits:
                    clf = SVC(kernel='precomputed', C=C_val, random_state=seed)
                    clf.fit(K[tr_i][:, tr_i], y_B[tr_i])
                    oof_scores[val_i] = clf.decision_function(K[val_i][:, tr_i])

                cv_auc = roc_auc_score(y_B, oof_scores)
                all_grid_results.append({
                    'alpha': alpha,
                    'reps': reps,
                    'C': C_val,
                    'cv_auc': cv_auc,
                })
                if cv_auc > best_score:
                    best_score = cv_auc
                    best_config = {'alpha': alpha, 'reps': reps, 'C': C_val, 'cv_auc': cv_auc}

    return best_config, all_grid_results, kernel_cache


# =============================================================================
# Classical RBF SVM Tuning on Pool B Only (StratifiedGroupKFold, CV AUC, 32 Configs)
# =============================================================================
def tune_rbf_svm_on_pool_b(X_B_8d: np.ndarray, y_B: np.ndarray, groups_B: np.ndarray, seed: int):
    """
    Evaluates 32 configurations on Pool B via 5-fold StratifiedGroupKFold,
    selecting the optimal (C, gamma) based purely on CV AUC.
    """
    sgkf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=seed)
    cv_splits = list(sgkf.split(X_B_8d, y_B, groups=groups_B))

    best_score = -1.0
    best_config = None
    all_grid_results = []

    for C_val in C_GRID_RBF:
        for gamma_val in GAMMA_GRID_RBF:
            oof_scores = np.zeros(len(y_B))
            for tr_i, val_i in cv_splits:
                clf = SVC(kernel='rbf', C=C_val, gamma=gamma_val, class_weight='balanced', random_state=seed)
                clf.fit(X_B_8d[tr_i], y_B[tr_i])
                oof_scores[val_i] = clf.decision_function(X_B_8d[val_i])

            cv_auc = roc_auc_score(y_B, oof_scores)
            all_grid_results.append({'C': C_val, 'gamma': str(gamma_val), 'cv_auc': cv_auc})
            if cv_auc > best_score:
                best_score = cv_auc
                best_config = {'C': C_val, 'gamma': gamma_val, 'cv_auc': cv_auc}

    return best_config, all_grid_results


# =============================================================================
# Classical Logistic Regression Tuning on Pool B Only (StratifiedGroupKFold, CV AUC)
# =============================================================================
def tune_logreg_on_pool_b(X_B_8d: np.ndarray, y_B: np.ndarray, groups_B: np.ndarray, seed: int):
    """
    Evaluates C grid on Pool B via 5-fold StratifiedGroupKFold,
    selecting the optimal C based purely on CV AUC.
    """
    sgkf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=seed)
    cv_splits = list(sgkf.split(X_B_8d, y_B, groups=groups_B))

    best_score = -1.0
    best_config = None
    all_grid_results = []

    for C_val in C_GRID_LR:
        oof_scores = np.zeros(len(y_B))
        for tr_i, val_i in cv_splits:
            clf = LogisticRegression(C=C_val, solver='lbfgs', random_state=seed, max_iter=1000)
            clf.fit(X_B_8d[tr_i], y_B[tr_i])
            oof_scores[val_i] = clf.decision_function(X_B_8d[val_i])

        cv_auc = roc_auc_score(y_B, oof_scores)
        all_grid_results.append({'C': C_val, 'cv_auc': cv_auc})
        if cv_auc > best_score:
            best_score = cv_auc
            best_config = {'C': C_val, 'cv_auc': cv_auc}

    return best_config, all_grid_results


# =============================================================================
# Quantum Kernel Diagnostics
# =============================================================================
def compute_kernel_diagnostics(X_B_8d: np.ndarray, y_B: np.ndarray, seed: int) -> List[Dict[str, Any]]:
    """
    Calculates off-diagonal mean/variance, KTA, effective rank, and eigenvalues
    for each alpha in ALPHA_GRID on Pool B.
    """
    fmap = zz_feature_map(feature_dimension=8, reps=2, entanglement='linear')
    y_target = np.where(y_B == 1, 1.0, -1.0)
    N = len(y_B)
    diag_results = []

    for alpha in ALPHA_GRID:
        K = compute_statevector_kernel(fmap, X_B_8d, X_B_8d, alpha=alpha)

        # Off-diagonal elements
        mask = ~np.eye(N, dtype=bool)
        off_diag = K[mask]
        mean_off = float(np.mean(off_diag))
        var_off = float(np.var(off_diag))

        # Kernel-Target Alignment (KTA)
        numerator = np.sum(K * np.outer(y_target, y_target))
        denominator = np.sqrt(np.sum(K ** 2)) * N
        kta = float(numerator / denominator) if denominator > 0 else 0.0

        # Eigenvalues and effective rank
        eigvals = np.linalg.eigvalsh(K)
        eigvals = np.sort(np.maximum(eigvals, 0.0))[::-1]
        sum_eig = np.sum(eigvals)
        if sum_eig > 0:
            p_eig = eigvals / sum_eig
            p_nonzero = p_eig[p_eig > 1e-12]
            eff_rank = float(np.exp(-np.sum(p_nonzero * np.log(p_nonzero))))
        else:
            eff_rank = 0.0

        diag_results.append({
            'seed': seed,
            'alpha': alpha,
            'mean_off_diagonal': mean_off,
            'variance_off_diagonal': var_off,
            'kernel_target_alignment': kta,
            'effective_rank': eff_rank,
            'top_5_eigenvalues': [float(round(v, 4)) for v in eigvals[:5]],
        })

    return diag_results


# =============================================================================
# Ablations on Pool B -> Pool C
# =============================================================================
def run_ablations(
    X_A: np.ndarray, y_A: np.ndarray,
    X_B: np.ndarray, y_B: np.ndarray,
    X_C: np.ndarray, y_C: np.ndarray,
    X_B_8d: np.ndarray, X_C_8d: np.ndarray,
    seed: int, device: torch.device
) -> Dict[str, Any]:
    """Runs ZFeatureMap, PauliFeatureMap_ZX, random-weights bottleneck, and raw 1024-D baseline."""
    ablation_res = {}

    # 1. ZFeatureMap (No entanglement)
    fmap_z = z_feature_map(feature_dimension=8, reps=2)
    K_BB_z = compute_statevector_kernel(fmap_z, X_B_8d, X_B_8d, alpha=1.0)
    K_CB_z = compute_statevector_kernel(fmap_z, X_C_8d, X_B_8d, alpha=1.0)
    svm_z = SVC(kernel='precomputed', C=1.0, random_state=seed)
    svm_z.fit(K_BB_z, y_B)
    d_z = svm_z.decision_function(K_CB_z)
    p_z = 1.0 / (1.0 + np.exp(-d_z))
    y_pred_z = (p_z >= 0.5).astype(int)
    ablation_res['ZFeatureMap_no_entanglement'] = compute_all_metrics(y_C, y_pred_z, p_z)

    # 2. PauliFeatureMap_ZX
    fmap_zx = pauli_feature_map(feature_dimension=8, reps=2, paulis=['Z', 'X'], entanglement='linear')
    K_BB_zx = compute_statevector_kernel(fmap_zx, X_B_8d, X_B_8d, alpha=1.0)
    K_CB_zx = compute_statevector_kernel(fmap_zx, X_C_8d, X_B_8d, alpha=1.0)
    svm_zx = SVC(kernel='precomputed', C=1.0, random_state=seed)
    svm_zx.fit(K_BB_zx, y_B)
    d_zx = svm_zx.decision_function(K_CB_zx)
    p_zx = 1.0 / (1.0 + np.exp(-d_zx))
    y_pred_zx = (p_zx >= 0.5).astype(int)
    ablation_res['PauliFeatureMap_ZX'] = compute_all_metrics(y_C, y_pred_zx, p_zx)

    # 3. Random-Weights (Untrained) Bottleneck
    torch.manual_seed(seed + 999)
    random_bn = QuantumFeatureBottleneck(in_features=1024, bottleneck_dim=8).to(device)
    random_bn.eval()
    X_B_random_8d = transform_bottleneck(random_bn, X_B, device=device)
    X_C_random_8d = transform_bottleneck(random_bn, X_C, device=device)

    fmap_zz = zz_feature_map(feature_dimension=8, reps=2, entanglement='linear')
    K_BB_rand = compute_statevector_kernel(fmap_zz, X_B_random_8d, X_B_random_8d, alpha=1.0)
    K_CB_rand = compute_statevector_kernel(fmap_zz, X_C_random_8d, X_B_random_8d, alpha=1.0)
    svm_rand = SVC(kernel='precomputed', C=1.0, random_state=seed)
    svm_rand.fit(K_BB_rand, y_B)
    d_rand = svm_rand.decision_function(K_CB_rand)
    p_rand = 1.0 / (1.0 + np.exp(-d_rand))
    y_pred_rand = (p_rand >= 0.5).astype(int)
    ablation_res['Random_Bottleneck_QuantumSVM'] = compute_all_metrics(y_C, y_pred_rand, p_rand)

    # 4. Raw 1024-D CheXNet baseline (Logistic Regression trained on Pool B)
    lr_raw = LogisticRegression(C=1.0, solver='lbfgs', max_iter=1000, random_state=seed)
    lr_raw.fit(X_B, y_B)
    p_raw = lr_raw.predict_proba(X_C)[:, 1]
    y_pred_raw = (p_raw >= 0.5).astype(int)
    ablation_res['Raw_1024D_LogisticRegression'] = compute_all_metrics(y_C, y_pred_raw, p_raw)

    return ablation_res


# =============================================================================
# Noisy Simulation Evaluation
# =============================================================================
def run_noisy_simulation(
    X_B_8d: np.ndarray, y_B: np.ndarray,
    X_C_8d: np.ndarray, y_C: np.ndarray,
    best_config: Dict[str, Any], seed: int
) -> Dict[str, Any]:
    """Runs Aer noisy simulation on subsample (100 Pool B, 100 Pool C) for the final config."""
    try:
        from qiskit_aer.primitives import SamplerV2 as AerSampler
        from qiskit_machine_learning.state_fidelities import ComputeUncompute
        from qiskit_machine_learning.kernels import FidelityQuantumKernel
        from src.noise_model import get_noise_model

        noise_model = get_noise_model()
        noisy_sampler = AerSampler(options={"backend_options": {"noise_model": noise_model, "shots": 1024}})
        fidelity = ComputeUncompute(sampler=noisy_sampler)

        fmap = zz_feature_map(feature_dimension=8, reps=best_config['reps'], entanglement='linear')
        qkernel = FidelityQuantumKernel(feature_map=fmap, fidelity=fidelity)

        # 100 samples from B, 100 from C for runtime sanity
        rng = np.random.RandomState(seed)
        idx_b = rng.choice(len(y_B), size=min(100, len(y_B)), replace=False)
        idx_c = rng.choice(len(y_C), size=min(100, len(y_C)), replace=False)

        alpha = best_config['alpha']
        X_B_sub = X_B_8d[idx_b] * alpha
        y_B_sub = y_B[idx_b]
        X_C_sub = X_C_8d[idx_c] * alpha
        y_C_sub = y_C[idx_c]

        K_train = qkernel.evaluate(x_vec=X_B_sub)
        K_test = qkernel.evaluate(x_vec=X_C_sub, y_vec=X_B_sub)

        clf = SVC(kernel='precomputed', C=best_config['C'], random_state=seed)
        clf.fit(K_train, y_B_sub)
        d_test = clf.decision_function(K_test)
        p_test = 1.0 / (1.0 + np.exp(-d_test))
        y_pred = (p_test >= 0.5).astype(int)

        res = compute_all_metrics(y_C_sub, y_pred, p_test)
        res['shots'] = 1024
        res['samples_pool_b'] = len(X_B_sub)
        res['samples_pool_c'] = len(X_C_sub)
        res['noise_model'] = 'Depolarizing (1% 1-qubit, 2% 2-qubit)'
        return res
    except Exception as e:
        logger.warning(f"Noisy simulation skipped due to exception: {e}")
        return {'status': 'skipped', 'error': str(e)}


# =============================================================================
# Paired Statistics & McNemar's Test on Pooled Predictions
# =============================================================================
def compute_paired_statistics(df_pooled: pd.DataFrame, n_bootstraps: int = 2000, seed: int = 42) -> Dict[str, Any]:
    """
    Computes paired bootstrap differences (Quantum - RBF, Quantum - LogReg)
    in accuracy and AUC, with 95% CIs, Cohen's d effect sizes, and McNemar's test.
    """
    y_true = df_pooled['y_true'].to_numpy()
    p_q = df_pooled['q_prob_cal'].to_numpy()
    pred_q = (p_q >= 0.5).astype(int)

    p_rbf = df_pooled['rbf_prob'].to_numpy()
    pred_rbf = (p_rbf >= 0.5).astype(int)

    p_lr = df_pooled['lr_prob'].to_numpy()
    pred_lr = (p_lr >= 0.5).astype(int)

    N = len(y_true)
    rng = np.random.RandomState(seed)

    boot_diff_acc_rbf, boot_diff_auc_rbf = [], []
    boot_diff_acc_lr, boot_diff_auc_lr = [], []

    for _ in range(n_bootstraps):
        idx = rng.choice(N, size=N, replace=True)
        if len(np.unique(y_true[idx])) < 2:
            continue

        acc_q = accuracy_score(y_true[idx], pred_q[idx])
        auc_q = roc_auc_score(y_true[idx], p_q[idx])

        acc_rbf = accuracy_score(y_true[idx], pred_rbf[idx])
        auc_rbf = roc_auc_score(y_true[idx], p_rbf[idx])

        acc_lr = accuracy_score(y_true[idx], pred_lr[idx])
        auc_lr = roc_auc_score(y_true[idx], p_lr[idx])

        boot_diff_acc_rbf.append(acc_q - acc_rbf)
        boot_diff_auc_rbf.append(auc_q - auc_rbf)
        boot_diff_acc_lr.append(acc_q - acc_lr)
        boot_diff_auc_lr.append(auc_q - auc_lr)

    def summarize_diff(boot_vals):
        arr = np.array(boot_vals)
        return {
            'mean_diff': float(np.mean(arr)),
            'ci_95': (float(np.percentile(arr, 2.5)), float(np.percentile(arr, 97.5))),
            'std': float(np.std(arr)),
        }

    # McNemar's test (Quantum vs RBF)
    b_rbf = int(np.sum((pred_q == y_true) & (pred_rbf != y_true)))
    c_rbf = int(np.sum((pred_q != y_true) & (pred_rbf == y_true)))
    stat_rbf = ((abs(b_rbf - c_rbf) - 1.0) ** 2) / (b_rbf + c_rbf) if (b_rbf + c_rbf) > 0 else 0.0
    pval_rbf = stats.chi2.sf(stat_rbf, df=1)
    or_rbf = float(b_rbf / c_rbf) if c_rbf > 0 else np.nan

    # McNemar's test (Quantum vs LogReg)
    b_lr = int(np.sum((pred_q == y_true) & (pred_lr != y_true)))
    c_lr = int(np.sum((pred_q != y_true) & (pred_lr == y_true)))
    stat_lr = ((abs(b_lr - c_lr) - 1.0) ** 2) / (b_lr + c_lr) if (b_lr + c_lr) > 0 else 0.0
    pval_lr = stats.chi2.sf(stat_lr, df=1)
    or_lr = float(b_lr / c_lr) if c_lr > 0 else np.nan

    # Cohen's d for paired accuracy differences
    d_vec_rbf = (pred_q == y_true).astype(float) - (pred_rbf == y_true).astype(float)
    cohen_d_rbf = float(np.mean(d_vec_rbf) / np.std(d_vec_rbf, ddof=1)) if np.std(d_vec_rbf, ddof=1) > 0 else 0.0

    d_vec_lr = (pred_q == y_true).astype(float) - (pred_lr == y_true).astype(float)
    cohen_d_lr = float(np.mean(d_vec_lr) / np.std(d_vec_lr, ddof=1)) if np.std(d_vec_lr, ddof=1) > 0 else 0.0

    return {
        'total_pooled_samples': N,
        'quantum_vs_rbf': {
            'accuracy_diff': summarize_diff(boot_diff_acc_rbf),
            'auc_diff': summarize_diff(boot_diff_auc_rbf),
            'cohen_d_accuracy': cohen_d_rbf,
            'mcnemar': {
                'contingency_table': {'q_correct_rbf_wrong': b_rbf, 'q_wrong_rbf_correct': c_rbf},
                'chi2_stat': float(stat_rbf),
                'p_value': float(pval_rbf),
                'odds_ratio': or_rbf,
            }
        },
        'quantum_vs_logreg': {
            'accuracy_diff': summarize_diff(boot_diff_acc_lr),
            'auc_diff': summarize_diff(boot_diff_auc_lr),
            'cohen_d_accuracy': cohen_d_lr,
            'mcnemar': {
                'contingency_table': {'q_correct_lr_wrong': b_lr, 'q_wrong_lr_correct': c_lr},
                'chi2_stat': float(stat_lr),
                'p_value': float(pval_lr),
                'odds_ratio': or_lr,
            }
        }
    }


# =============================================================================
# Main Experiment Pipeline
# =============================================================================
def main():
    start_time = time.time()
    logger.info("=" * 80)
    logger.info("STARTING COMPREHENSIVE RIGOROUS RESEARCH BENCHMARK")
    logger.info("=" * 80)

    # 1. Output Directories
    predictions_dir = RESULTS_DIR / 'predictions'
    splits_dir = RESULTS_DIR / 'splits'
    diagnostics_dir = RESULTS_DIR / 'diagnostics'
    ablations_dir = RESULTS_DIR / 'ablations'
    for d in [predictions_dir, splits_dir, diagnostics_dir, ablations_dir, FIGURES_DIR]:
        d.mkdir(parents=True, exist_ok=True)

    # 2. Housekeeping: Metadata & Versions
    import qiskit
    import sklearn
    metadata = {
        'timestamp_utc': time.strftime("%Y-%m-%d %H:%M:%S", time.gmtime()),
        'python_version': sys.version,
        'pytorch_version': torch.__version__,
        'qiskit_version': qiskit.__version__,
        'sklearn_version': sklearn.__version__,
        'scipy_version': stats.__package__,
        'cuda_available': torch.cuda.is_available(),
        'device_name': torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU',
        'seeds': SEEDS,
        'quantum_tuning_grid': {'alpha': ALPHA_GRID, 'reps': REPS_GRID, 'C': C_GRID_QUANTUM, 'total_configs': 32},
        'classical_rbf_tuning_grid': {'C': C_GRID_RBF, 'gamma': [str(g) for g in GAMMA_GRID_RBF], 'total_configs': 32},
        'classical_lr_tuning_grid': {'C': C_GRID_LR, 'total_configs': len(C_GRID_LR)},
    }
    with open(RESULTS_DIR / 'experiment_metadata.json', 'w') as f:
        json.dump(metadata, f, indent=2)

    # 3. Housekeeping: Regenerate Sample X-ray Figure
    generate_untruncated_sample_xrays(FIGURES_DIR / 'sample_xrays.png')

    # 4. Load Dataset
    X_raw = np.load(FEATURES_DIR / 'X_features.npy')
    y_raw = np.load(FEATURES_DIR / 'y_labels.npy')
    groups_raw = np.load(FEATURES_DIR / 'patient_groups.npy', allow_pickle=True)
    filenames = np.load(FEATURES_DIR / 'image_filenames.npy', allow_pickle=True)

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    logger.info("Loaded features: %d samples, %d unique patients.", len(y_raw), len(set(groups_raw)))
    logger.info("Using device: %s", device)

    # Tracking storage
    all_seed_predictions = []
    per_seed_metrics = defaultdict(list)
    tuning_records = []
    pool_a_counts = []
    all_diagnostics = []
    all_ablations = []
    confident_errors = []

    # Iterate over the 5 seeds
    for seed_idx, seed in enumerate(SEEDS, 1):
        logger.info("\n" + "=" * 70)
        logger.info(f"PROCESSING SEED {seed} ({seed_idx}/{len(SEEDS)})")
        logger.info("=" * 70)

        # ---------------------------------------------------------------------
        # Split into Patient-Disjoint Pools
        # ---------------------------------------------------------------------
        idx_A, idx_B, idx_C, split_meta = get_patient_disjoint_3pool_split(
            y_raw, groups_raw, seed=seed, n_pool_b=800, n_pool_c=400, use_all_pool_a_images=True
        )
        logger.info("Pool partition: A=%d images (%d patients), B=%d images, C=%d images",
                    len(idx_A), split_meta['pool_a_patients'], len(idx_B), len(idx_C))

        # Save Patient IDs and counts per seed
        patient_info = {
            'seed': seed,
            'pool_a_normal_count': split_meta['pool_a_normal'],
            'pool_a_pneumonia_count': split_meta['pool_a_pneumonia'],
            'pool_a_patients': list(set(groups_raw[idx_A])),
            'pool_b_patients': list(set(groups_raw[idx_B])),
            'pool_c_patients': list(set(groups_raw[idx_C])),
        }
        with open(splits_dir / f'patient_ids_seed_{seed}.json', 'w') as f:
            json.dump(patient_info, f)

        pool_a_counts.append({
            'seed': seed,
            'pool_a_normal': split_meta['pool_a_normal'],
            'pool_a_pneumonia': split_meta['pool_a_pneumonia'],
            'pool_a_total': len(idx_A),
            'pool_a_patients': split_meta['pool_a_patients'],
        })

        X_A, y_A = X_raw[idx_A], y_raw[idx_A]
        X_B, y_B, groups_B = X_raw[idx_B], y_raw[idx_B], groups_raw[idx_B]
        X_C, y_C, groups_C = X_raw[idx_C], y_raw[idx_C], groups_raw[idx_C]
        fn_C = filenames[idx_C]

        # ---------------------------------------------------------------------
        # Train Bottleneck on Pool A ONLY
        # ---------------------------------------------------------------------
        n_norm = split_meta['pool_a_normal']
        n_pneum = split_meta['pool_a_pneumonia']
        total_A = len(y_A)
        class_weights = torch.tensor([total_A / (2.0 * n_norm), total_A / (2.0 * n_pneum)], dtype=torch.float32)

        bn = fit_bottleneck(
            X_train=X_A, y_train=y_A, bottleneck_dim=8, epochs=40,
            batch_size=32, lr=1e-3, device=device, seed=seed,
            verbose=False, class_weights=class_weights
        )

        X_B_8d = transform_bottleneck(bn, X_B, device=device)
        X_C_8d = transform_bottleneck(bn, X_C, device=device)

        # ---------------------------------------------------------------------
        # Tuning on Pool B Only (AUC CV)
        # ---------------------------------------------------------------------
        logger.info("Tuning Quantum Arm on Pool B (32 configs, CV AUC)...")
        best_q, q_grid_all, kernel_cache = tune_quantum_on_pool_b(X_B_8d, y_B, groups_B, seed)
        logger.info("  Best Quantum: alpha=%s, reps=%d, C=%s -> CV AUC: %.4f",
                    best_q['alpha'], best_q['reps'], best_q['C'], best_q['cv_auc'])

        logger.info("Tuning Classical RBF SVM on Pool B (32 configs, CV AUC)...")
        best_rbf, rbf_grid_all = tune_rbf_svm_on_pool_b(X_B_8d, y_B, groups_B, seed)
        logger.info("  Best Classical RBF: C=%s, gamma=%s -> CV AUC: %.4f",
                    best_rbf['C'], best_rbf['gamma'], best_rbf['cv_auc'])

        logger.info("Tuning Classical Logistic Regression on Pool B (16 configs, CV AUC)...")
        best_lr, lr_grid_all = tune_logreg_on_pool_b(X_B_8d, y_B, groups_B, seed)
        logger.info("  Best Classical LogReg: C=%s -> CV AUC: %.4f", best_lr['C'], best_lr['cv_auc'])

        tuning_records.append({
            'seed': seed,
            'quantum_best_alpha': best_q['alpha'],
            'quantum_best_reps': best_q['reps'],
            'quantum_best_C': best_q['C'],
            'quantum_best_cv_auc': best_q['cv_auc'],
            'rbf_best_C': best_rbf['C'],
            'rbf_best_gamma': str(best_rbf['gamma']),
            'rbf_best_cv_auc': best_rbf['cv_auc'],
            'lr_best_C': best_lr['C'],
            'lr_best_cv_auc': best_lr['cv_auc'],
        })

        # ---------------------------------------------------------------------
        # Refit Chosen Models on Full Pool B & Fit Platt Calibrator
        # ---------------------------------------------------------------------
        # Refit Quantum SVM
        fmap_chosen = zz_feature_map(feature_dimension=8, reps=best_q['reps'], entanglement='linear')
        K_BB_opt = kernel_cache[(best_q['alpha'], best_q['reps'])]
        q_svm = SVC(kernel='precomputed', C=best_q['C'], random_state=seed)
        q_svm.fit(K_BB_opt, y_B)

        # 5-Fold OOF Platt Calibration on Pool B
        sgkf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=seed)
        oof_scores = np.zeros(len(y_B))
        for tr_i, val_i in sgkf.split(K_BB_opt, y_B, groups=groups_B):
            clf = SVC(kernel='precomputed', C=best_q['C'], random_state=seed)
            clf.fit(K_BB_opt[tr_i][:, tr_i], y_B[tr_i])
            oof_scores[val_i] = clf.decision_function(K_BB_opt[val_i][:, tr_i])

        platt = LogisticRegression(solver='lbfgs', random_state=seed)
        platt.fit(oof_scores.reshape(-1, 1), y_B)

        # Refit Classical RBF SVM
        rbf_svm = SVC(kernel='rbf', C=best_rbf['C'], gamma=best_rbf['gamma'], probability=True,
                      class_weight='balanced', random_state=seed)
        rbf_svm.fit(X_B_8d, y_B)

        # Refit Classical Logistic Regression
        lr_clf = LogisticRegression(C=best_lr['C'], solver='lbfgs', max_iter=1000, random_state=seed)
        lr_clf.fit(X_B_8d, y_B)

        # ---------------------------------------------------------------------
        # Evaluate on Pool C (Held-out Test Set) ONCE
        # ---------------------------------------------------------------------
        K_CB_opt = compute_statevector_kernel(fmap_chosen, X_C_8d, X_B_8d, alpha=best_q['alpha'])

        # Quantum Test Predictions
        d_q = q_svm.decision_function(K_CB_opt)
        p_q_uncal = 1.0 / (1.0 + np.exp(-d_q))
        p_q_cal = platt.predict_proba(d_q.reshape(-1, 1))[:, 1]
        pred_q_cal = (p_q_cal >= 0.5).astype(int)
        pred_q_uncal = (p_q_uncal >= 0.5).astype(int)

        # Classical RBF Test Predictions
        d_rbf = rbf_svm.decision_function(X_C_8d)
        p_rbf = rbf_svm.predict_proba(X_C_8d)[:, 1]
        pred_rbf = (p_rbf >= 0.5).astype(int)

        # Classical LogReg Test Predictions
        d_lr = lr_clf.decision_function(X_C_8d)
        p_lr = lr_clf.predict_proba(X_C_8d)[:, 1]
        pred_lr = (p_lr >= 0.5).astype(int)

        # ---------------------------------------------------------------------
        # Save Per-Sample Predictions for this Seed
        # ---------------------------------------------------------------------
        seed_pred_df = pd.DataFrame({
            'seed': seed,
            'patient_id': groups_C,
            'filename': fn_C,
            'y_true': y_C,
            'q_decision_score': d_q,
            'q_prob_uncal': p_q_uncal,
            'q_prob_cal': p_q_cal,
            'rbf_decision_score': d_rbf,
            'rbf_prob': p_rbf,
            'lr_decision_score': d_lr,
            'lr_prob': p_lr,
        })
        seed_pred_df.to_csv(predictions_dir / f'pool_c_predictions_seed_{seed}.csv', index=False)
        all_seed_predictions.append(seed_pred_df)

        # Compute Metrics on Pool C
        per_seed_metrics['Quantum_Calibrated'].append(compute_all_metrics(y_C, pred_q_cal, p_q_cal))
        per_seed_metrics['Quantum_Uncalibrated'].append(compute_all_metrics(y_C, pred_q_uncal, p_q_uncal))
        per_seed_metrics['Classical_RBF_SVM'].append(compute_all_metrics(y_C, pred_rbf, p_rbf))
        per_seed_metrics['Classical_LogisticRegression'].append(compute_all_metrics(y_C, pred_lr, p_lr))

        # ---------------------------------------------------------------------
        # Quantum Kernel Diagnostics
        # ---------------------------------------------------------------------
        logger.info("Computing Quantum Kernel Diagnostics on Pool B...")
        diag_seed = compute_kernel_diagnostics(X_B_8d, y_B, seed)
        all_diagnostics.extend(diag_seed)

        # Heatmap for Seed 42
        if seed == 42:
            fig, ax = plt.subplots(figsize=(8, 7))
            sns.heatmap(K_BB_opt[:100, :100], cmap='viridis', cbar=True, ax=ax)
            ax.set_title(f"ZZFeatureMap Quantum Kernel Matrix (Seed 42, α={best_q['alpha']}, reps={best_q['reps']})\nFirst 100 Pool B Samples",
                         fontsize=12, fontweight='bold')
            ax.set_xlabel("Sample Index", fontsize=10)
            ax.set_ylabel("Sample Index", fontsize=10)
            plt.tight_layout()
            plt.savefig(FIGURES_DIR / 'kernel_matrix_heatmap.png', dpi=300)
            plt.close()
            logger.info("Saved kernel heatmap to %s", FIGURES_DIR / 'kernel_matrix_heatmap.png')

        # ---------------------------------------------------------------------
        # Ablations
        # ---------------------------------------------------------------------
        logger.info("Running Ablations on Pool B -> Pool C...")
        abl_seed = run_ablations(X_A, y_A, X_B, y_B, X_C, y_C, X_B_8d, X_C_8d, seed, device)
        for abl_name, abl_m in abl_seed.items():
            abl_row = {'seed': seed, 'ablation_model': abl_name}
            abl_row.update(abl_m)
            all_ablations.append(abl_row)

        # ---------------------------------------------------------------------
        # Error Analysis (Confident Misclassifications)
        # ---------------------------------------------------------------------
        # FP: p_q_cal > 0.9 but y_true == 0
        fp_mask = (p_q_cal > 0.9) & (y_C == 0)
        # FN: p_q_cal < 0.1 but y_true == 1
        fn_mask = (p_q_cal < 0.1) & (y_C == 1)

        for p_id, fname, yt, prob in zip(groups_C[fp_mask], fn_C[fp_mask], y_C[fp_mask], p_q_cal[fp_mask]):
            confident_errors.append({
                'seed': seed, 'error_type': 'Confident False Positive', 'patient_id': p_id,
                'filename': fname, 'y_true': int(yt), 'calibrated_prob': float(round(prob, 4))
            })
        for p_id, fname, yt, prob in zip(groups_C[fn_mask], fn_C[fn_mask], y_C[fn_mask], p_q_cal[fn_mask]):
            confident_errors.append({
                'seed': seed, 'error_type': 'Confident False Negative', 'patient_id': p_id,
                'filename': fname, 'y_true': int(yt), 'calibrated_prob': float(round(prob, 4))
            })

    # =========================================================================
    # Post-Loop Aggregations & Reports
    # =========================================================================
    # 1. Pool A Counts Table
    df_pool_a = pd.DataFrame(pool_a_counts)
    df_pool_a.to_csv(splits_dir / 'pool_a_counts.csv', index=False)

    # 2. Tuning Settings Table
    df_tuning = pd.DataFrame(tuning_records)
    df_tuning.to_csv(RESULTS_DIR / 'tuning_selected_hyperparameters.csv', index=False)

    # 3. Concatenate and Save Pooled Predictions
    df_pooled = pd.concat(all_seed_predictions, ignore_index=True)
    df_pooled.to_csv(predictions_dir / 'pool_c_predictions_all_seeds.csv', index=False)
    logger.info("Saved all per-sample predictions (total rows: %d)", len(df_pooled))

    # 4. Save Confident Errors
    df_errors = pd.DataFrame(confident_errors)
    df_errors.to_csv(RESULTS_DIR / 'confident_error_analysis.csv', index=False)

    # 5. Save Kernel Diagnostics Table
    df_diag = pd.DataFrame(all_diagnostics)
    df_diag.to_csv(diagnostics_dir / 'kernel_diagnostics.csv', index=False)

    # 6. Save Ablation Results
    df_ablations = pd.DataFrame(all_ablations)
    df_ablations.to_csv(ablations_dir / 'ablation_results.csv', index=False)

    # 7. Noisy Simulation (Final Configuration on Seed 42)
    logger.info("\nRunning Noisy Simulation on final chosen quantum configuration...")
    final_best_config = {
        'alpha': df_tuning['quantum_best_alpha'].mode()[0],
        'reps': int(df_tuning['quantum_best_reps'].mode()[0]),
        'C': df_tuning['quantum_best_C'].mode()[0],
    }
    # Use Seed 42 split for noisy simulation
    idx_A, idx_B, idx_C, _ = get_patient_disjoint_3pool_split(y_raw, groups_raw, seed=42)
    bn_42 = fit_bottleneck(X_raw[idx_A], y_raw[idx_A], bottleneck_dim=8, epochs=40, device=device, seed=42)
    X_B_8d_42 = transform_bottleneck(bn_42, X_raw[idx_B], device=device)
    X_C_8d_42 = transform_bottleneck(bn_42, X_raw[idx_C], device=device)
    noisy_results = run_noisy_simulation(X_B_8d_42, y_raw[idx_B], X_C_8d_42, y_raw[idx_C], final_best_config, seed=42)
    with open(RESULTS_DIR / 'noisy_simulation_results.json', 'w') as f:
        json.dump(noisy_results, f, indent=2)

    # 8. Paired Statistics on Pooled Predictions
    logger.info("Computing Paired Bootstrap Statistics and McNemar Test on Pooled Predictions...")
    paired_stats = compute_paired_statistics(df_pooled, n_bootstraps=2000, seed=42)
    with open(RESULTS_DIR / 'paired_bootstrap_statistics.json', 'w') as f:
        json.dump(paired_stats, f, indent=2)

    # 9. Aggregate Metrics Summary (Mean +/- SD)
    metric_keys = ['accuracy', 'sensitivity', 'specificity', 'precision', 'f1', 'auc', 'brier', 'ece']
    summary_rows = []
    for model_name, m_list in per_seed_metrics.items():
        row = {'Model': model_name}
        for k in metric_keys:
            vals = [m[k] for m in m_list]
            row[f'{k}_mean'] = float(np.mean(vals))
            row[f'{k}_std'] = float(np.std(vals))
        summary_rows.append(row)

    df_summary = pd.DataFrame(summary_rows)
    df_summary.to_csv(RESULTS_DIR / 'pool_c_rigorous_metrics_summary.csv', index=False)

    # =========================================================================
    # Terminal Display of All Required Tables & Findings
    # =========================================================================
    print("\n" + "=" * 90)
    print("TABLE 1: TUNED HYPERPARAMETERS ON POOL B (CV AUC SELECTION)")
    print("=" * 90)
    print(f"{'Seed':<6} | {'Quantum α':<10} | {'reps':<5} | {'C (Q)':<6} | {'CV AUC (Q)':<11} | {'C (RBF)':<8} | {'gamma':<8} | {'CV AUC (RBF)':<12} | {'C (LR)':<7} | {'CV AUC (LR)':<11}")
    print("-" * 90)
    for r in tuning_records:
        print(f"{r['seed']:<6} | {r['quantum_best_alpha']:<10} | {r['quantum_best_reps']:<5} | {r['quantum_best_C']:<6} | {r['quantum_best_cv_auc']:<11.4f} | {r['rbf_best_C']:<8} | {str(r['rbf_best_gamma']):<8} | {r['rbf_best_cv_auc']:<12.4f} | {r['lr_best_C']:<7} | {r['lr_best_cv_auc']:<11.4f}")
    print("-" * 90)

    print("\n" + "=" * 115)
    print("TABLE 2: MAIN BENCHMARK METRICS ON HELD-OUT POOL C (Mean +/- SD across 5 Seeds)")
    print("=" * 115)
    print(f"{'Model':<25} | {'Accuracy':<16} | {'Sensitivity':<16} | {'Specificity':<16} | {'ROC-AUC (per-seed)':<19} | {'Brier':<14} | {'ECE (5-bin)':<14}")
    print("-" * 115)
    for r in summary_rows:
        print(f"{r['Model']:<25} | {r['accuracy_mean']*100:>5.2f}% +/- {r['accuracy_std']*100:.2f}% | {r['sensitivity_mean']*100:>5.2f}% +/- {r['sensitivity_std']*100:.2f}% | {r['specificity_mean']*100:>5.2f}% +/- {r['specificity_std']*100:.2f}% | {r['auc_mean']:>6.4f} +/- {r['auc_std']:.4f}  | {r['brier_mean']:>5.4f} +/- {r['brier_std']:.4f} | {r['ece_mean']:>5.4f} +/- {r['ece_std']:.4f}")
    print("-" * 115)

    # Pooled AUCs
    pooled_auc_q = roc_auc_score(df_pooled['y_true'], df_pooled['q_prob_cal'])
    pooled_auc_rbf = roc_auc_score(df_pooled['y_true'], df_pooled['rbf_prob'])
    pooled_auc_lr = roc_auc_score(df_pooled['y_true'], df_pooled['lr_prob'])
    print(f"Pooled AUCs (all 2000 samples): Quantum = {pooled_auc_q:.4f} | Classical RBF = {pooled_auc_rbf:.4f} | Classical LogReg = {pooled_auc_lr:.4f}")

    print("\n" + "=" * 90)
    print("TABLE 3: PAIRED BOOTSTRAP STATISTICS & MCNEMAR TEST (POOLED N=2000)")
    print("=" * 90)
    q_v_rbf = paired_stats['quantum_vs_rbf']
    q_v_lr = paired_stats['quantum_vs_logreg']
    print("1. Quantum vs Classical RBF SVM:")
    print(f"   • Δ Accuracy (Quantum - RBF) : {q_v_rbf['accuracy_diff']['mean_diff']*100:>+5.2f}% [95% CI: {q_v_rbf['accuracy_diff']['ci_95'][0]*100:.2f}%, {q_v_rbf['accuracy_diff']['ci_95'][1]*100:.2f}%] | Cohen's d: {q_v_rbf['cohen_d_accuracy']:.4f}")
    print(f"   • Δ ROC-AUC (Quantum - RBF)  : {q_v_rbf['auc_diff']['mean_diff']:>+7.4f} [95% CI: {q_v_rbf['auc_diff']['ci_95'][0]:.4f}, {q_v_rbf['auc_diff']['ci_95'][1]:.4f}]")
    print(f"   • McNemar's Test             : χ² = {q_v_rbf['mcnemar']['chi2_stat']:.4f}, p = {q_v_rbf['mcnemar']['p_value']:.4e}, Odds Ratio = {q_v_rbf['mcnemar']['odds_ratio']:.4f}")
    print(f"     (Quantum correct / RBF wrong: {q_v_rbf['mcnemar']['contingency_table']['q_correct_rbf_wrong']}, Quantum wrong / RBF correct: {q_v_rbf['mcnemar']['contingency_table']['q_wrong_rbf_correct']})")

    print("\n2. Quantum vs Classical Logistic Regression:")
    print(f"   • Δ Accuracy (Quantum - LR)  : {q_v_lr['accuracy_diff']['mean_diff']*100:>+5.2f}% [95% CI: {q_v_lr['accuracy_diff']['ci_95'][0]*100:.2f}%, {q_v_lr['accuracy_diff']['ci_95'][1]*100:.2f}%] | Cohen's d: {q_v_lr['cohen_d_accuracy']:.4f}")
    print(f"   • Δ ROC-AUC (Quantum - LR)   : {q_v_lr['auc_diff']['mean_diff']:>+7.4f} [95% CI: {q_v_lr['auc_diff']['ci_95'][0]:.4f}, {q_v_lr['auc_diff']['ci_95'][1]:.4f}]")
    print(f"   • McNemar's Test             : χ² = {q_v_lr['mcnemar']['chi2_stat']:.4f}, p = {q_v_lr['mcnemar']['p_value']:.4e}, Odds Ratio = {q_v_lr['mcnemar']['odds_ratio']:.4f}")
    print(f"     (Quantum correct / LR wrong: {q_v_lr['mcnemar']['contingency_table']['q_correct_lr_wrong']}, Quantum wrong / LR correct: {q_v_lr['mcnemar']['contingency_table']['q_wrong_lr_correct']})")
    print("-" * 90)

    print("\n" + "=" * 90)
    print("TABLE 4: QUANTUM KERNEL DIAGNOSTICS (Averaged across 5 Seeds)")
    print("=" * 90)
    print(f"{'Feature Scale α':<16} | {'Mean Off-Diagonal':<20} | {'Variance Off-Diag':<20} | {'KTA':<12} | {'Effective Rank':<16}")
    print("-" * 90)
    for alpha in ALPHA_GRID:
        sub_d = [d for d in all_diagnostics if d['alpha'] == alpha]
        mean_off = np.mean([d['mean_off_diagonal'] for d in sub_d])
        var_off = np.mean([d['variance_off_diagonal'] for d in sub_d])
        kta_m = np.mean([d['kernel_target_alignment'] for d in sub_d])
        eff_r = np.mean([d['effective_rank'] for d in sub_d])
        print(f"α = {alpha:<12} | {mean_off:>18.4f} | {var_off:>18.6f} | {kta_m:>10.4f} | {eff_r:>14.2f}")
    print("-" * 90)

    print("\n" + "=" * 90)
    print("TABLE 5: ABLATIONS ON POOL C (Mean +/- SD across 5 Seeds)")
    print("=" * 90)
    print(f"{'Ablation Setting':<32} | {'Accuracy':<18} | {'ROC-AUC':<18} | {'Brier':<14} | {'ECE':<14}")
    print("-" * 90)
    abl_models = sorted(list(set(d['ablation_model'] for d in all_ablations)))
    for abl_m in abl_models:
        sub_a = [d for d in all_ablations if d['ablation_model'] == abl_m]
        acc_m = np.mean([d['accuracy'] for d in sub_a])
        acc_s = np.std([d['accuracy'] for d in sub_a])
        auc_m = np.mean([d['auc'] for d in sub_a])
        auc_s = np.std([d['auc'] for d in sub_a])
        br_m = np.mean([d['brier'] for d in sub_a])
        br_s = np.std([d['brier'] for d in sub_a])
        ece_m = np.mean([d['ece'] for d in sub_a])
        ece_s = np.std([d['ece'] for d in sub_a])
        print(f"{abl_m:<32} | {acc_m*100:>5.2f}% +/- {acc_s*100:.2f}% | {auc_m:>6.4f} +/- {auc_s:.4f} | {br_m:>5.4f} +/- {br_s:.4f} | {ece_m:>5.4f} +/- {ece_s:.4f}")
    print("-" * 90)

    print("\n" + "=" * 90)
    print(f"CONFIDENT ERROR ANALYSIS (Total confident errors across all 5 seeds: {len(df_errors)})")
    print("=" * 90)
    if len(df_errors) > 0:
        for seed in SEEDS:
            sub_e = df_errors[df_errors['seed'] == seed]
            n_fp = len(sub_e[sub_e['error_type'] == 'Confident False Positive'])
            n_fn = len(sub_e[sub_e['error_type'] == 'Confident False Negative'])
            print(f"Seed {seed}: {n_fp} Confident FP (P > 0.9, y=0), {n_fn} Confident FN (P < 0.1, y=1)")
        print("\nFirst 10 Confident Errors:")
        for _, row in df_errors.head(10).iterrows():
            print(f"  [{row['error_type']}] Seed {row['seed']} | Patient: {row['patient_id']} | File: {row['filename']} | P(Pneumonia): {row['calibrated_prob']:.4f} | True Label: {row['y_true']}")
    else:
        print("No confident false positives (P > 0.9) or confident false negatives (P < 0.1) detected.")
    print("-" * 90)

    total_elapsed = time.time() - start_time
    logger.info(f"\nALL BENCHMARKS COMPLETED IN {total_elapsed/60:.2f} MINUTES.")
    logger.info("Artifacts saved in results/predictions/, results/splits/, results/diagnostics/, results/ablations/")


if __name__ == '__main__':
    main()
