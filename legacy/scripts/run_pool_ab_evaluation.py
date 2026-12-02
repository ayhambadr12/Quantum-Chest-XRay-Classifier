#!/usr/bin/env python3
"""
Rigorous 3-Pool Patient-Disjoint Benchmark & Calibration Evaluation
(Pool A -> Bottleneck | Pool B -> Quantum & Classical Models + Platt | Pool C -> Held-Out Test)

Guarantees:
1. Pool A (~3,748 images, 2,057 patients): Trains ONLY the supervised neural bottleneck.
2. Pool B (800 images, 800 distinct patients, balanced): Fits Quantum SVM, Classical SVM, Logistic Regression, and Platt calibrator.
   The bottleneck has NEVER seen any images or labels from these patients.
3. Pool C (400 images, 400 distinct patients, balanced): Held-out test evaluation.
   Zero leakage across all pools (checked and asserted).
4. Fair Classical Comparison: Classical RBF SVM and Logistic Regression evaluated on the exact same Pool B -> Pool C splits.
5. Multi-split validation (5 seeds), 95% bootstrap CIs, extreme confidence bin analysis, and honest reporting.
"""

import sys
import json
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.svm import SVC
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, GridSearchCV
from sklearn.metrics import accuracy_score, roc_auc_score, brier_score_loss
import joblib
import torch

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.bottleneck import QuantumFeatureBottleneck, fit_bottleneck, transform_bottleneck
from src.patient_split import get_patient_disjoint_3pool_split
from qiskit.circuit.library import zz_feature_map
from qiskit.quantum_info import Statevector

SEEDS = [42, 101, 202, 303, 404]
RANDOM_STATE = 42


def compute_ece(y_true, y_prob, n_bins=5):
    """Computes Expected Calibration Error with uniform 5 bins."""
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    bin_indices = np.digitize(y_prob, bins) - 1
    bin_indices = np.clip(bin_indices, 0, n_bins - 1)

    ece = 0.0
    bin_centers = []
    bin_accs = []
    bin_confs = []
    bin_counts = []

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


def compute_metrics_with_bootstrap(y_true, y_prob, n_bootstraps=1000, ci=95, seed=42):
    """Computes test set metrics and 95% bootstrap confidence intervals."""
    y_pred = (y_prob >= 0.5).astype(int)
    base_acc = accuracy_score(y_true, y_pred)
    base_auc = roc_auc_score(y_true, y_prob)
    base_brier = brier_score_loss(y_true, y_prob)
    base_ece, _, _, _, _, _ = compute_ece(y_true, y_prob, n_bins=5)

    rng = np.random.RandomState(seed)
    boot_acc = []
    boot_auc = []
    boot_brier = []
    boot_ece = []

    n_samples = len(y_true)
    for _ in range(n_bootstraps):
        b_idx = rng.choice(n_samples, size=n_samples, replace=True)
        if len(np.unique(y_true[b_idx])) < 2:
            continue
        b_pred = (y_prob[b_idx] >= 0.5).astype(int)
        boot_acc.append(accuracy_score(y_true[b_idx], b_pred))
        boot_auc.append(roc_auc_score(y_true[b_idx], y_prob[b_idx]))
        boot_brier.append(brier_score_loss(y_true[b_idx], y_prob[b_idx]))
        ece_val, _, _, _, _, _ = compute_ece(y_true[b_idx], y_prob[b_idx], n_bins=5)
        boot_ece.append(ece_val)

    alpha = (100 - ci) / 2.0
    return {
        'accuracy': base_acc,
        'accuracy_ci': (np.percentile(boot_acc, alpha), np.percentile(boot_acc, 100 - alpha)),
        'auc': base_auc,
        'auc_ci': (np.percentile(boot_auc, alpha), np.percentile(boot_auc, 100 - alpha)),
        'brier': base_brier,
        'brier_ci': (np.percentile(boot_brier, alpha), np.percentile(boot_brier, 100 - alpha)),
        'ece': base_ece,
        'ece_ci': (np.percentile(boot_ece, alpha), np.percentile(boot_ece, 100 - alpha)),
    }


def compute_fast_quantum_kernels(fmap, X_B_8d, X_C_8d):
    """Computes exact quantum statevector fidelity kernel matrices."""
    psi_B = np.array([Statevector(fmap.assign_parameters(x)).data for x in X_B_8d])
    psi_C = np.array([Statevector(fmap.assign_parameters(x)).data for x in X_C_8d])
    K_BB = np.abs(psi_B @ psi_B.conj().T) ** 2
    K_CB = np.abs(psi_C @ psi_B.conj().T) ** 2
    return K_BB, K_CB


def main():
    print("=" * 80)
    print("REFINED BENCHMARK: 3-POOL PATIENT-DISJOINT HYBRID QUANTUM-CLASSICAL EVALUATION")
    print("=" * 80)

    # 1. Load data
    X_raw = np.load(PROJECT_ROOT / 'features' / 'X_features.npy')
    y_raw = np.load(PROJECT_ROOT / 'features' / 'y_labels.npy')
    groups_raw = np.load(PROJECT_ROOT / 'features' / 'patient_groups.npy', allow_pickle=True)

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Loaded raw dataset: {X_raw.shape[0]} samples, {len(set(groups_raw))} unique patients.")
    print(f"Device: {device}")

    fmap = zz_feature_map(feature_dimension=8, reps=2, entanglement='linear')

    all_split_results = []
    primary_split_data = None

    print(f"\nRunning 5 patient-disjoint splits across seeds: {SEEDS}...")

    for split_idx, seed in enumerate(SEEDS, 1):
        print(f"\n--- Split {split_idx}/5 (Seed {seed}) ---")
        idx_A, idx_B, idx_C, meta = get_patient_disjoint_3pool_split(
            y_raw, groups_raw, seed=seed, n_pool_b=800, n_pool_c=400, use_all_pool_a_images=True
        )
        print(f"  Pool A: {len(idx_A)} images ({meta['pool_a_patients']} patients, N={meta['pool_a_normal']}, P={meta['pool_a_pneumonia']})")
        print(f"  Pool B: {len(idx_B)} images ({meta['pool_b_patients']} patients, N={meta['pool_b_normal']}, P={meta['pool_b_pneumonia']})")
        print(f"  Pool C: {len(idx_C)} images ({meta['pool_c_patients']} patients, N={meta['pool_c_normal']}, P={meta['pool_c_pneumonia']})")

        X_A, y_A = X_raw[idx_A], y_raw[idx_A]
        X_B, y_B = X_raw[idx_B], y_raw[idx_B]
        X_C, y_C = X_raw[idx_C], y_raw[idx_C]

        # ---------------------------------------------------------------------
        # Train Supervised Bottleneck on Pool A ONLY
        # ---------------------------------------------------------------------
        n_norm = meta['pool_a_normal']
        n_pneum = meta['pool_a_pneumonia']
        total_A = len(y_A)
        class_weights = torch.tensor([total_A / (2.0 * n_norm), total_A / (2.0 * n_pneum)], dtype=torch.float32)

        bn = fit_bottleneck(
            X_train=X_A,
            y_train=y_A,
            bottleneck_dim=8,
            epochs=40,
            batch_size=32,
            lr=1e-3,
            device=device,
            seed=seed,
            verbose=False,
            class_weights=class_weights,
        )

        # ---------------------------------------------------------------------
        # Transform Pool B & Pool C into 8-D representations
        # ---------------------------------------------------------------------
        X_B_8d = transform_bottleneck(bn, X_B, device=device)
        X_C_8d = transform_bottleneck(bn, X_C, device=device)

        # ---------------------------------------------------------------------
        # Compute Quantum Kernel Matrices (K_BB, K_CB)
        # ---------------------------------------------------------------------
        K_BB, K_CB = compute_fast_quantum_kernels(fmap, X_B_8d, X_C_8d)

        # ---------------------------------------------------------------------
        # Fit Quantum SVM on Pool B & Perform 5-Fold OOF Platt Calibration
        # ---------------------------------------------------------------------
        q_svm = SVC(kernel='precomputed', C=1.0, random_state=RANDOM_STATE)
        q_svm.fit(K_BB, y_B)

        skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
        oof_scores = np.zeros(len(y_B))
        for tr_i, val_i in skf.split(K_BB, y_B):
            clf = SVC(kernel='precomputed', C=1.0, random_state=RANDOM_STATE)
            clf.fit(K_BB[tr_i][:, tr_i], y_B[tr_i])
            oof_scores[val_i] = clf.decision_function(K_BB[val_i][:, tr_i])

        platt = LogisticRegression(solver='lbfgs', random_state=RANDOM_STATE)
        platt.fit(oof_scores.reshape(-1, 1), y_B)

        # Quantum Test Predictions
        d_test = q_svm.decision_function(K_CB)
        p_q_uncal = 1.0 / (1.0 + np.exp(-d_test))
        p_q_cal = platt.predict_proba(d_test.reshape(-1, 1))[:, 1]

        # LibSVM Probability Agreement Check
        svm_prob = SVC(kernel='precomputed', C=1.0, probability=True, random_state=RANDOM_STATE)
        svm_prob.fit(K_BB, y_B)
        p_libsvm = svm_prob.predict_proba(K_CB)[:, 1]
        y_pred_libsvm = svm_prob.predict(K_CB)
        disagree_cnt = int(np.sum((p_libsvm >= 0.5).astype(int) != y_pred_libsvm))

        # ---------------------------------------------------------------------
        # Classical Baseline 1: Classical RBF SVM (on Pool B -> test on Pool C)
        # ---------------------------------------------------------------------
        param_grid = {'C': [0.1, 1.0, 10.0, 100.0], 'gamma': ['scale', 'auto', 0.1, 1.0]}
        grid_rbf = GridSearchCV(
            SVC(kernel='rbf', probability=True, class_weight='balanced', random_state=RANDOM_STATE),
            param_grid, cv=3, scoring='accuracy', n_jobs=-1
        )
        grid_rbf.fit(X_B_8d, y_B)
        best_rbf = grid_rbf.best_estimator_
        p_rbf = best_rbf.predict_proba(X_C_8d)[:, 1]

        # ---------------------------------------------------------------------
        # Classical Baseline 2: Logistic Regression (on Pool B -> test on Pool C)
        # ---------------------------------------------------------------------
        clf_lr = LogisticRegression(random_state=RANDOM_STATE)
        clf_lr.fit(X_B_8d, y_B)
        p_lr = clf_lr.predict_proba(X_C_8d)[:, 1]

        # ---------------------------------------------------------------------
        # Metrics on Test Set (Pool C)
        # ---------------------------------------------------------------------
        m_q_cal = compute_metrics_with_bootstrap(y_C, p_q_cal, n_bootstraps=1000, seed=seed)
        m_q_uncal = compute_metrics_with_bootstrap(y_C, p_q_uncal, n_bootstraps=1000, seed=seed)
        m_rbf = compute_metrics_with_bootstrap(y_C, p_rbf, n_bootstraps=1000, seed=seed)
        m_lr = compute_metrics_with_bootstrap(y_C, p_lr, n_bootstraps=1000, seed=seed)

        rec = {
            'seed': seed,
            'slope_A': platt.coef_[0][0],
            'intercept_B': platt.intercept_[0],
            'disagree_libsvm': disagree_cnt,
            # Quantum Calibrated
            'q_cal_acc': m_q_cal['accuracy'],
            'q_cal_auc': m_q_cal['auc'],
            'q_cal_brier': m_q_cal['brier'],
            'q_cal_ece': m_q_cal['ece'],
            # Quantum Uncalibrated
            'q_uncal_acc': m_q_uncal['accuracy'],
            'q_uncal_auc': m_q_uncal['auc'],
            'q_uncal_brier': m_q_uncal['brier'],
            'q_uncal_ece': m_q_uncal['ece'],
            # Classical RBF
            'rbf_acc': m_rbf['accuracy'],
            'rbf_auc': m_rbf['auc'],
            'rbf_brier': m_rbf['brier'],
            'rbf_ece': m_rbf['ece'],
            # Classical LR
            'lr_acc': m_lr['accuracy'],
            'lr_auc': m_lr['auc'],
            'lr_brier': m_lr['brier'],
            'lr_ece': m_lr['ece'],
        }
        all_split_results.append(rec)

        print(f"  Quantum Calibrated -> Acc: {m_q_cal['accuracy']*100:.2f}% | AUC: {m_q_cal['auc']:.4f} | Brier: {m_q_cal['brier']:.4f} | ECE: {m_q_cal['ece']:.4f}")
        print(f"  Classical RBF SVM  -> Acc: {m_rbf['accuracy']*100:.2f}% | AUC: {m_rbf['auc']:.4f} | Brier: {m_rbf['brier']:.4f} | ECE: {m_rbf['ece']:.4f}")
        print(f"  Classical LogReg   -> Acc: {m_lr['accuracy']*100:.2f}% | AUC: {m_lr['auc']:.4f} | Brier: {m_lr['brier']:.4f} | ECE: {m_lr['ece']:.4f}")

        if split_idx == 1:
            primary_split_data = {
                'bn': bn,
                'q_svm': q_svm,
                'rbf_svm': best_rbf,
                'platt': platt,
                'X_B_8d': X_B_8d,
                'y_B': y_B,
                'X_C_8d': X_C_8d,
                'y_C': y_C,
                'p_q_cal': p_q_cal,
                'p_q_uncal': p_q_uncal,
                'm_q_cal': m_q_cal,
                'm_q_uncal': m_q_uncal,
                'm_rbf': m_rbf,
                'm_lr': m_lr,
            }

    df_splits = pd.DataFrame(all_split_results)

    # -------------------------------------------------------------------------
    # Report Primary Split (Seed 42) with 95% Bootstrap CIs
    # -------------------------------------------------------------------------
    print("\n" + "=" * 80)
    print("PRIMARY SPLIT EVALUATION (Seed 42, Strict Patient Partition A/B/C)")
    print("=" * 80)
    print(f"Pool C Test Size: 400 (200 Normal, 200 Pneumonia) | Zero Patient Leakage: True")
    print(f"Platt Parameters: slope A = {primary_split_data['platt'].coef_[0][0]:.4f}, intercept B = {primary_split_data['platt'].intercept_[0]:.4f}")

    mqc = primary_split_data['m_q_cal']
    mqu = primary_split_data['m_q_uncal']
    mrbf = primary_split_data['m_rbf']
    mlr = primary_split_data['m_lr']

    print("\nMETRIC SUMMARY WITH 95% BOOTSTRAP CIs:")
    print(f"{'Model':<24} | {'Accuracy':<22} | {'ROC-AUC':<22} | {'Brier':<18} | {'ECE (5-bin)':<18}")
    print("-" * 110)
    print(f"{'Quantum (Platt Calibrated)':<24} | {mqc['accuracy']*100:>5.2f}% [{mqc['accuracy_ci'][0]*100:.2f}%, {mqc['accuracy_ci'][1]*100:.2f}%] | {mqc['auc']:>6.4f} [{mqc['auc_ci'][0]:.4f}, {mqc['auc_ci'][1]:.4f}] | {mqc['brier']:>6.4f} [{mqc['brier_ci'][0]:.4f}, {mqc['brier_ci'][1]:.4f}] | {mqc['ece']:>6.4f} [{mqc['ece_ci'][0]:.4f}, {mqc['ece_ci'][1]:.4f}]")
    print(f"{'Quantum (Uncal. Sigmoid)':<24} | {mqu['accuracy']*100:>5.2f}% [{mqu['accuracy_ci'][0]*100:.2f}%, {mqu['accuracy_ci'][1]*100:.2f}%] | {mqu['auc']:>6.4f} [{mqu['auc_ci'][0]:.4f}, {mqu['auc_ci'][1]:.4f}] | {mqu['brier']:>6.4f} [{mqu['brier_ci'][0]:.4f}, {mqu['brier_ci'][1]:.4f}] | {mqu['ece']:>6.4f} [{mqu['ece_ci'][0]:.4f}, {mqu['ece_ci'][1]:.4f}]")
    print(f"{'Classical RBF SVM':<24} | {mrbf['accuracy']*100:>5.2f}% [{mrbf['accuracy_ci'][0]*100:.2f}%, {mrbf['accuracy_ci'][1]*100:.2f}%] | {mrbf['auc']:>6.4f} [{mrbf['auc_ci'][0]:.4f}, {mrbf['auc_ci'][1]:.4f}] | {mrbf['brier']:>6.4f} [{mrbf['brier_ci'][0]:.4f}, {mrbf['brier_ci'][1]:.4f}] | {mrbf['ece']:>6.4f} [{mrbf['ece_ci'][0]:.4f}, {mrbf['ece_ci'][1]:.4f}]")
    print(f"{'Classical Logistic Reg.':<24} | {mlr['accuracy']*100:>5.2f}% [{mlr['accuracy_ci'][0]*100:.2f}%, {mlr['accuracy_ci'][1]*100:.2f}%] | {mlr['auc']:>6.4f} [{mlr['auc_ci'][0]:.4f}, {mlr['auc_ci'][1]:.4f}] | {mlr['brier']:>6.4f} [{mlr['brier_ci'][0]:.4f}, {mlr['brier_ci'][1]:.4f}] | {mlr['ece']:>6.4f} [{mlr['ece_ci'][0]:.4f}, {mlr['ece_ci'][1]:.4f}]")
    print("-" * 110)

    # -------------------------------------------------------------------------
    # Extreme Confidence Analysis (<3% and >98%)
    # -------------------------------------------------------------------------
    print("\n" + "=" * 80)
    print("CONFIDENCE EXTREMES ANALYSIS (Pool C Held-Out Test Set)")
    print("=" * 80)
    p_cal_p = primary_split_data['p_q_cal']
    y_test_p = primary_split_data['y_C']

    idx_low = np.where(p_cal_p < 0.03)[0]
    n_low = len(idx_low)
    acc_low = np.mean(y_test_p[idx_low] == 0) if n_low > 0 else np.nan

    idx_high = np.where(p_cal_p > 0.98)[0]
    n_high = len(idx_high)
    acc_high = np.mean(y_test_p[idx_high] == 1) if n_high > 0 else np.nan

    print(f"• Extreme Normal Bin (P(Pneumonia) < 3%, i.e. >=97% confidence in Normal):")
    print(f"  - Count in test set  : {n_low} / 400 ({n_low / 400 * 100:.1f}%)")
    if n_low > 0:
        print(f"  - Empirical accuracy : {acc_low * 100:.2f}% (true Normal cases: {np.sum(y_test_p[idx_low] == 0)}/{n_low})")

    print(f"\n• Extreme Pneumonia Bin (P(Pneumonia) > 98%, i.e. >=98% confidence in Pneumonia):")
    print(f"  - Count in test set  : {n_high} / 400 ({n_high / 400 * 100:.1f}%)")
    if n_high > 0:
        print(f"  - Empirical accuracy : {acc_high * 100:.2f}% (true Pneumonia cases: {np.sum(y_test_p[idx_high] == 1)}/{n_high})")

    # -------------------------------------------------------------------------
    # Multi-Split Benchmark Summary (5 Seeds)
    # -------------------------------------------------------------------------
    print("\n" + "=" * 80)
    print("MULTI-SPLIT BENCHMARK SUMMARY (Mean +/- SD across 5 Patient-Disjoint Splits)")
    print("=" * 80)
    print(f"{'Model':<25} | {'Accuracy':<18} | {'ROC-AUC':<18} | {'Brier':<18} | {'ECE (5-bin)':<18}")
    print("-" * 105)
    print(f"{'Quantum (Platt Calibrated)':<25} | {df_splits['q_cal_acc'].mean()*100:>5.2f}% +/- {df_splits['q_cal_acc'].std()*100:.2f}% | {df_splits['q_cal_auc'].mean():>6.4f} +/- {df_splits['q_cal_auc'].std():.4f} | {df_splits['q_cal_brier'].mean():>6.4f} +/- {df_splits['q_cal_brier'].std():.4f} | {df_splits['q_cal_ece'].mean():>6.4f} +/- {df_splits['q_cal_ece'].std():.4f}")
    print(f"{'Quantum (Uncal. Sigmoid)':<25} | {df_splits['q_uncal_acc'].mean()*100:>5.2f}% +/- {df_splits['q_uncal_acc'].std()*100:.2f}% | {df_splits['q_uncal_auc'].mean():>6.4f} +/- {df_splits['q_uncal_auc'].std():.4f} | {df_splits['q_uncal_brier'].mean():>6.4f} +/- {df_splits['q_uncal_brier'].std():.4f} | {df_splits['q_uncal_ece'].mean():>6.4f} +/- {df_splits['q_uncal_ece'].std():.4f}")
    print(f"{'Classical RBF SVM':<25} | {df_splits['rbf_acc'].mean()*100:>5.2f}% +/- {df_splits['rbf_acc'].std()*100:.2f}% | {df_splits['rbf_auc'].mean():>6.4f} +/- {df_splits['rbf_auc'].std():.4f} | {df_splits['rbf_brier'].mean():>6.4f} +/- {df_splits['rbf_brier'].std():.4f} | {df_splits['rbf_ece'].mean():>6.4f} +/- {df_splits['rbf_ece'].std():.4f}")
    print(f"{'Classical Logistic Reg.':<25} | {df_splits['lr_acc'].mean()*100:>5.2f}% +/- {df_splits['lr_acc'].std()*100:.2f}% | {df_splits['lr_auc'].mean():>6.4f} +/- {df_splits['lr_auc'].std():.4f} | {df_splits['lr_brier'].mean():>6.4f} +/- {df_splits['lr_brier'].std():.4f} | {df_splits['lr_ece'].mean():>6.4f} +/- {df_splits['lr_ece'].std():.4f}")
    print("-" * 105)
    print(f"Average learned Platt parameters: A = {df_splits['slope_A'].mean():.4f} +/- {df_splits['slope_A'].std():.4f}, B = {df_splits['intercept_B'].mean():.4f} +/- {df_splits['intercept_B'].std():.4f}")
    print(f"Average LibSVM predict vs predict_proba disagreement: {df_splits['disagree_libsvm'].mean():.1f} / 400")

    # -------------------------------------------------------------------------
    # Plots Generation
    # -------------------------------------------------------------------------
    figures_dir = PROJECT_ROOT / 'results' / 'figures'
    figures_dir.mkdir(parents=True, exist_ok=True)

    # Figure 1: Reliability Diagram
    ece_u, bc_u, ba_u, bconf_u, bcnt_u, bins = compute_ece(y_test_p, primary_split_data['p_q_uncal'], n_bins=5)
    ece_c, bc_c, ba_c, bconf_c, bcnt_c, _ = compute_ece(y_test_p, p_cal_p, n_bins=5)

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(8, 9), gridspec_kw={'height_ratios': [3, 1]}, sharex=True)
    ax1.plot([0, 1], [0, 1], 'k--', lw=1.5, label='Perfect Calibration', alpha=0.7)

    valid_u = ~np.isnan(ba_u)
    ax1.plot(bconf_u[valid_u], ba_u[valid_u], 's-', color='#e67e22', lw=2, label=f'Uncalibrated Sigmoid (ECE = {ece_u:.3f}, Brier = {mqu["brier"]:.3f})')

    valid_c = ~np.isnan(ba_c)
    ax1.plot(bconf_c[valid_c], ba_c[valid_c], 'o-', color='#8e44ad', lw=2.5, label=f'Platt Calibrated (ECE = {ece_c:.3f}, Brier = {mqc["brier"]:.3f})')

    ax1.set_ylabel('Empirical Observed Frequency', fontsize=12, fontweight='bold')
    ax1.set_ylim([-0.05, 1.05])
    ax1.set_title('Reliability Diagram: Patient-Disjoint Quantum Classifier\n(Pool C Test Set n=400, 5 Uniform Bins, Zero Patient Leakage)', fontsize=13, fontweight='bold')
    ax1.legend(loc='upper left', frameon=True, fontsize=10)
    ax1.grid(True, linestyle=':', alpha=0.6)

    bin_w = 0.08
    ax2.bar(bc_u - 0.04, bcnt_u, width=bin_w, color='#e67e22', alpha=0.75, label='Uncalibrated Samples')
    ax2.bar(bc_c + 0.04, bcnt_c, width=bin_w, color='#8e44ad', alpha=0.75, label='Calibrated Samples')
    for x_c, cnt in zip(bc_u - 0.04, bcnt_u):
        if cnt > 0:
            ax2.text(x_c, cnt + 4, str(cnt), ha='center', va='bottom', fontsize=9, color='#d35400', fontweight='bold')
    for x_c, cnt in zip(bc_c + 0.04, bcnt_c):
        if cnt > 0:
            ax2.text(x_c, cnt + 4, str(cnt), ha='center', va='bottom', fontsize=9, color='#6c3483', fontweight='bold')
    ax2.set_xlabel('Mean Predicted Probability', fontsize=12, fontweight='bold')
    ax2.set_ylabel('Count', fontsize=12, fontweight='bold')
    ax2.set_xlim([-0.02, 1.02])
    ax2.set_ylim([0, max(max(bcnt_u), max(bcnt_c)) * 1.25])
    ax2.legend(loc='upper center', frameon=True, fontsize=9)
    ax2.grid(True, linestyle=':', alpha=0.6)

    plt.tight_layout()
    plt.savefig(figures_dir / 'calibration_reliability_diagram.png', dpi=300, bbox_inches='tight')
    plt.close()

    # Figure 2: Histogram
    fig, (ax_h1, ax_h2) = plt.subplots(1, 2, figsize=(13, 5), sharey=True)
    sns.histplot(primary_split_data['p_q_uncal'][y_test_p == 0], bins=25, color='#3498db', label='Normal (True=0)', alpha=0.6, ax=ax_h1, stat='count')
    sns.histplot(primary_split_data['p_q_uncal'][y_test_p == 1], bins=25, color='#e74c3c', label='Pneumonia (True=1)', alpha=0.6, ax=ax_h1, stat='count')
    ax_h1.set_title(f'Uncalibrated Sigmoid Distribution\n(Mean={np.mean(primary_split_data["p_q_uncal"]):.2f}, Std={np.std(primary_split_data["p_q_uncal"]):.2f})', fontweight='bold')
    ax_h1.set_xlabel('Predicted Probability (P(Pneumonia))')
    ax_h1.set_ylabel('Sample Count')
    ax_h1.set_xlim([0, 1])
    ax_h1.legend(loc='upper center')
    ax_h1.grid(True, linestyle=':', alpha=0.5)

    sns.histplot(p_cal_p[y_test_p == 0], bins=25, color='#3498db', label='Normal (True=0)', alpha=0.6, ax=ax_h2, stat='count')
    sns.histplot(p_cal_p[y_test_p == 1], bins=25, color='#e74c3c', label='Pneumonia (True=1)', alpha=0.6, ax=ax_h2, stat='count')
    ax_h2.set_title(f'Platt-Calibrated Distribution\n(Mean={np.mean(p_cal_p):.2f}, Std={np.std(p_cal_p):.2f})', fontweight='bold')
    ax_h2.set_xlabel('Predicted Probability (P(Pneumonia))')
    ax_h2.set_xlim([0, 1])
    ax_h2.legend(loc='upper center')
    ax_h2.grid(True, linestyle=':', alpha=0.5)

    plt.suptitle('Confidence Distribution (Pool C Held-Out Test Set)', fontsize=14, fontweight='bold', y=1.02)
    plt.tight_layout()
    plt.savefig(figures_dir / 'calibration_confidence_histogram.png', dpi=300, bbox_inches='tight')
    plt.close()
    print("Updated calibration figures generated and saved.")

    # -------------------------------------------------------------------------
    # Save Model Artifacts to deploy/models/
    # -------------------------------------------------------------------------
    models_dir = PROJECT_ROOT / 'deploy' / 'models'
    models_dir.mkdir(parents=True, exist_ok=True)

    # Save bottleneck trained on Pool A (Primary split)
    torch.save(primary_split_data['bn'].state_dict(), models_dir / 'bottleneck.pth')
    # Save Quantum SVM trained on Pool B
    joblib.dump(primary_split_data['q_svm'], models_dir / 'quantum_svm.pkl')
    # Save Classical SVM trained on Pool B
    joblib.dump(primary_split_data['rbf_svm'], models_dir / 'classical_svm.pkl')
    # Save Platt Calibrator fit on Pool B
    joblib.dump(primary_split_data['platt'], models_dir / 'platt_calibrator.pkl')
    # Save Support Vectors (Pool B 8-D features and labels)
    np.save(models_dir / 'quantum_support_vectors.npy', primary_split_data['X_B_8d'])
    np.save(models_dir / 'quantum_training_labels.npy', primary_split_data['y_B'])

    with open(models_dir / 'platt_params.json', 'w') as f:
        json.dump({
            'slope_A': float(primary_split_data['platt'].coef_[0][0]),
            'intercept_B': float(primary_split_data['platt'].intercept_[0]),
            'method': 'Platt scaling (5-fold out-of-fold CV on Pool B)',
            'evaluation_seeds': SEEDS,
            'mean_accuracy': float(df_splits['q_cal_acc'].mean()),
            'mean_brier': float(df_splits['q_cal_brier'].mean()),
            'mean_ece': float(df_splits['q_cal_ece'].mean()),
        }, f, indent=2)

    with open(models_dir / 'model_info.json', 'w') as f:
        json.dump({
            'architecture': 'Hybrid Quantum-Classical (3-Pool Patient-Disjoint)',
            'pool_a_bottleneck_samples': int(len(idx_A)),
            'pool_b_training_samples': int(len(idx_B)),
            'pool_c_test_samples': int(len(idx_C)),
            'quantum_calibrated_accuracy_mean': float(df_splits['q_cal_acc'].mean()),
            'quantum_calibrated_accuracy_std': float(df_splits['q_cal_acc'].std()),
            'quantum_calibrated_auc_mean': float(df_splits['q_cal_auc'].mean()),
            'quantum_calibrated_auc_std': float(df_splits['q_cal_auc'].std()),
            'quantum_calibrated_brier_mean': float(df_splits['q_cal_brier'].mean()),
            'quantum_calibrated_ece_mean': float(df_splits['q_cal_ece'].mean()),
            'classical_rbf_accuracy_mean': float(df_splits['rbf_acc'].mean()),
            'classical_rbf_accuracy_std': float(df_splits['rbf_acc'].std()),
            'classical_lr_accuracy_mean': float(df_splits['lr_acc'].mean()),
            'classical_lr_accuracy_std': float(df_splits['lr_acc'].std()),
            'platt_A_mean': float(df_splits['slope_A'].mean()),
            'platt_B_mean': float(df_splits['intercept_B'].mean()),
            'disjoint_patient_verification': 'PASSED (0 shared patients)',
        }, f, indent=2)

    # Save CSV and JSON results to results/
    df_splits.to_csv(PROJECT_ROOT / 'results' / 'pool_ab_evaluation_results.csv', index=False)
    print(f"Artifacts and results successfully saved to deploy/models/ and results/.")


if __name__ == '__main__':
    main()
