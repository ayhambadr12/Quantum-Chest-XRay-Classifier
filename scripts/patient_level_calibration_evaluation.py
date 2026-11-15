#!/usr/bin/env python3
"""
Patient-Level Clean Split & Calibration Evaluation for Quantum ZZFeatureMap Classifier.
Strict zero-patient-leakage across 5 independent random splits.
Computes 95% bootstrap CIs, extreme confidence bin analysis, and mean +/- SD across seeds.
"""

import sys
import json
from pathlib import Path
from collections import defaultdict
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.svm import SVC
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import accuracy_score, roc_auc_score, brier_score_loss
import joblib
import torch

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.bottleneck import QuantumFeatureBottleneck, transform_bottleneck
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
        center = (bins[i] + bins[i+1]) / 2.0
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
    """Computes test set metrics and their 95% bootstrap confidence intervals."""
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
        # Ensure bootstrap sample contains both classes for AUC
        if len(np.unique(y_true[b_idx])) < 2:
            continue
        b_pred = (y_prob[b_idx] >= 0.5).astype(int)
        boot_acc.append(accuracy_score(y_true[b_idx], b_pred))
        boot_auc.append(roc_auc_score(y_true[b_idx], y_prob[b_idx]))
        boot_brier.append(brier_score_loss(y_true[b_idx], y_prob[b_idx]))
        ece_val, _, _, _, _, _ = compute_ece(y_true[b_idx], y_prob[b_idx], n_bins=5)
        boot_ece.append(ece_val)
        
    alpha = (100 - ci) / 2.0
    res = {
        'accuracy': base_acc,
        'accuracy_ci': (np.percentile(boot_acc, alpha), np.percentile(boot_acc, 100 - alpha)),
        'auc': base_auc,
        'auc_ci': (np.percentile(boot_auc, alpha), np.percentile(boot_auc, 100 - alpha)),
        'brier': base_brier,
        'brier_ci': (np.percentile(boot_brier, alpha), np.percentile(boot_brier, 100 - alpha)),
        'ece': base_ece,
        'ece_ci': (np.percentile(boot_ece, alpha), np.percentile(boot_ece, 100 - alpha)),
    }
    return res

def get_patient_disjoint_split(y_raw, groups_raw, seed=42):
    """
    Constructs a balanced train (400 Normal, 400 Pneumonia) and test set (200 Normal, 200 Pneumonia)
    strictly partitioned by patient ID to guarantee zero leakage.
    """
    patient_to_indices = defaultdict(list)
    for idx, (g, label) in enumerate(zip(groups_raw, y_raw)):
        patient_to_indices[(label, g)].append(idx)
        
    normal_pids = np.array([g for (label, g) in patient_to_indices if label == 0])
    pneumonia_pids = np.array([g for (label, g) in patient_to_indices if label == 1])
    
    rng = np.random.RandomState(seed)
    rng.shuffle(normal_pids)
    rng.shuffle(pneumonia_pids)
    
    # Select 400 patients for train, 200 distinct patients for test
    train_norm_p = normal_pids[:400]
    test_norm_p = normal_pids[400:600]
    
    train_pneum_p = pneumonia_pids[:400]
    test_pneum_p = pneumonia_pids[400:600]
    
    # 1 representative scan per patient
    train_indices = [patient_to_indices[(0, p)][0] for p in train_norm_p] + [patient_to_indices[(1, p)][0] for p in train_pneum_p]
    test_indices = [patient_to_indices[(0, p)][0] for p in test_norm_p] + [patient_to_indices[(1, p)][0] for p in test_pneum_p]
    
    train_indices = np.array(train_indices)
    test_indices = np.array(test_indices)
    rng.shuffle(train_indices)
    rng.shuffle(test_indices)
    
    # Check disjoint
    train_pts = set(groups_raw[train_indices])
    test_pts = set(groups_raw[test_indices])
    overlap = len(train_pts.intersection(test_pts))
    assert overlap == 0, f"Patient leakage detected: {overlap} shared patients!"
    
    return train_indices, test_indices, overlap

def compute_kernel_matrices(fmap, X_train_8d, X_test_8d):
    """Computes exact quantum statevector fidelity kernel matrices."""
    psi_train = np.array([Statevector(fmap.assign_parameters(x)).data for x in X_train_8d])
    psi_test = np.array([Statevector(fmap.assign_parameters(x)).data for x in X_test_8d])
    
    K_train = np.abs(psi_train @ psi_train.conj().T) ** 2
    K_test = np.abs(psi_test @ psi_train.conj().T) ** 2
    return K_train, K_test

def main():
    print("=" * 75)
    print("PATIENT-LEVEL DISJOINT QUANTUM CLASSIFIER CALIBRATION & EVALUATION")
    print("=" * 75)
    
    # 1. Load data
    X_raw = np.load(PROJECT_ROOT / 'features' / 'X_features.npy')
    y_raw = np.load(PROJECT_ROOT / 'features' / 'y_labels.npy')
    groups_raw = np.load(PROJECT_ROOT / 'features' / 'patient_groups.npy', allow_pickle=True)
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    bn = QuantumFeatureBottleneck(in_features=1024, bottleneck_dim=8)
    bn.load_state_dict(torch.load(PROJECT_ROOT / 'deploy' / 'models' / 'bottleneck.pth', map_location=device, weights_only=True))
    bn.to(device)
    
    fmap = zz_feature_map(feature_dimension=8, reps=2, entanglement='linear')
    
    # -------------------------------------------------------------------------
    # Check initial leakage from naive split
    # -------------------------------------------------------------------------
    print("\n[Step 1] Verifying patient overlap in initial naive split...")
    rng_naive = np.random.RandomState(42)
    sub_norm_naive = rng_naive.choice(np.where(y_raw == 0)[0], 400, replace=False)
    sub_pneum_naive = rng_naive.choice(np.where(y_raw == 1)[0], 400, replace=False)
    naive_train = np.hstack([sub_norm_naive, sub_pneum_naive])
    
    rem_norm_naive = np.setdiff1d(np.where(y_raw == 0)[0], sub_norm_naive)
    rem_pneum_naive = np.setdiff1d(np.where(y_raw == 1)[0], sub_pneum_naive)
    rng_test_naive = np.random.RandomState(100)
    naive_test = np.hstack([rng_test_naive.choice(rem_norm_naive, 200, replace=False), rng_test_naive.choice(rem_pneum_naive, 200, replace=False)])
    
    naive_overlap = len(set(groups_raw[naive_train]).intersection(set(groups_raw[naive_test])))
    print(f"  Initial naive split shared patients count: {naive_overlap}")
    print("  -> Leakage confirmed. Re-splitting strictly by unique patient IDs across all experiments.\n")
    
    # -------------------------------------------------------------------------
    # Multi-split evaluation (5 seeds)
    # -------------------------------------------------------------------------
    all_split_results = []
    first_split_data = None
    
    print(f"[Step 2] Running 5 patient-disjoint train/test splits across seeds: {SEEDS}...")
    
    for split_idx, seed in enumerate(SEEDS, 1):
        train_idx, test_idx, overlap = get_patient_disjoint_split(y_raw, groups_raw, seed=seed)
        
        y_train = y_raw[train_idx]
        y_test = y_raw[test_idx]
        
        # Transform features
        X_train_8d = transform_bottleneck(bn, X_raw[train_idx], device=device)
        X_test_8d = transform_bottleneck(bn, X_raw[test_idx], device=device)
        
        # Compute kernels
        K_train, K_test = compute_kernel_matrices(fmap, X_train_8d, X_test_8d)
        
        # Base SVM
        svm_base = SVC(kernel='precomputed', C=1.0, random_state=RANDOM_STATE)
        svm_base.fit(K_train, y_train)
        
        # 5-fold CV Platt Scaling on K_train
        skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
        oof_scores = np.zeros(len(y_train))
        for tr_i, val_i in skf.split(K_train, y_train):
            clf = SVC(kernel='precomputed', C=1.0, random_state=RANDOM_STATE)
            clf.fit(K_train[tr_i][:, tr_i], y_train[tr_i])
            oof_scores[val_i] = clf.decision_function(K_train[val_i][:, tr_i])
            
        platt = LogisticRegression(penalty=None, solver='lbfgs', random_state=RANDOM_STATE)
        platt.fit(oof_scores.reshape(-1, 1), y_train)
        
        # Test predictions
        d_test = svm_base.decision_function(K_test)
        p_uncal = 1.0 / (1.0 + np.exp(-d_test))
        p_cal = platt.predict_proba(d_test.reshape(-1, 1))[:, 1]
        
        # LibSVM check
        svm_prob = SVC(kernel='precomputed', C=1.0, probability=True, random_state=RANDOM_STATE)
        svm_prob.fit(K_train, y_train)
        p_libsvm = svm_prob.predict_proba(K_test)[:, 1]
        y_pred_libsvm = svm_prob.predict(K_test)
        disagree_cnt = int(np.sum((p_libsvm >= 0.5).astype(int) != y_pred_libsvm))
        
        # Metrics
        m_uncal = compute_metrics_with_bootstrap(y_test, p_uncal, n_bootstraps=1000, seed=seed)
        m_cal = compute_metrics_with_bootstrap(y_test, p_cal, n_bootstraps=1000, seed=seed)
        
        split_record = {
            'seed': seed,
            'slope_A': platt.coef_[0][0],
            'intercept_B': platt.intercept_[0],
            'disagree_libsvm': disagree_cnt,
            'uncal_acc': m_uncal['accuracy'],
            'uncal_auc': m_uncal['auc'],
            'uncal_brier': m_uncal['brier'],
            'uncal_ece': m_uncal['ece'],
            'cal_acc': m_cal['accuracy'],
            'cal_auc': m_cal['auc'],
            'cal_brier': m_cal['brier'],
            'cal_ece': m_cal['ece'],
        }
        all_split_results.append(split_record)
        
        print(f"  Split {split_idx} (Seed {seed}) -> Accuracy: {m_cal['accuracy']*100:.2f}% | AUC: {m_cal['auc']:.4f} | Brier: {m_cal['brier']:.4f} | ECE: {m_cal['ece']:.4f}")
        
        if split_idx == 1:
            first_split_data = {
                'y_test': y_test,
                'p_uncal': p_uncal,
                'p_cal': p_cal,
                'm_uncal': m_uncal,
                'm_cal': m_cal,
                'platt_model': platt,
                'K_train': K_train,
                'y_train': y_train,
                'X_train_8d': X_train_8d,
            }
            
    df_splits = pd.DataFrame(all_split_results)
    
    # -------------------------------------------------------------------------
    # Detailed Report for Seed 42 with 95% Bootstrap CIs
    # -------------------------------------------------------------------------
    print("\n" + "=" * 75)
    print("PRIMARY TEST SET EVALUATION (Seed 42, Strict Patient Partition)")
    print("=" * 75)
    print(f"Test size: 400 (200 Normal, 200 Pneumonia) | Zero Patient Leakage: True")
    print(f"Platt parameters: slope A = {first_split_data['platt_model'].coef_[0][0]:.4f}, intercept B = {first_split_data['platt_model'].intercept_[0]:.4f}")
    
    m_u = first_split_data['m_uncal']
    m_c = first_split_data['m_cal']
    
    print("\nMETRIC SUMMARY (Value [95% Bootstrap CI]):")
    print(f"{'Metric':<18} | {'Uncalibrated Sigmoid':<27} | {'Platt Calibrated':<27}")
    print("-" * 75)
    print(f"{'Accuracy':<18} | {m_u['accuracy']*100:>5.2f}% [{m_u['accuracy_ci'][0]*100:.2f}%, {m_u['accuracy_ci'][1]*100:.2f}%]   | {m_c['accuracy']*100:>5.2f}% [{m_c['accuracy_ci'][0]*100:.2f}%, {m_c['accuracy_ci'][1]*100:.2f}%]")
    print(f"{'ROC-AUC':<18} | {m_u['auc']:>7.4f} [{m_u['auc_ci'][0]:.4f}, {m_u['auc_ci'][1]:.4f}]       | {m_c['auc']:>7.4f} [{m_c['auc_ci'][0]:.4f}, {m_c['auc_ci'][1]:.4f}]")
    print(f"{'Brier Score':<18} | {m_u['brier']:>7.4f} [{m_u['brier_ci'][0]:.4f}, {m_u['brier_ci'][1]:.4f}]       | {m_c['brier']:>7.4f} [{m_c['brier_ci'][0]:.4f}, {m_c['brier_ci'][1]:.4f}]")
    print(f"{'ECE (5 bins)':<18} | {m_u['ece']:>7.4f} [{m_u['ece_ci'][0]:.4f}, {m_u['ece_ci'][1]:.4f}]       | {m_c['ece']:>7.4f} [{m_c['ece_ci'][0]:.4f}, {m_c['ece_ci'][1]:.4f}]")
    print("-" * 75)
    
    # -------------------------------------------------------------------------
    # Analysis of Confidence Extremes (<3% and >98%)
    # -------------------------------------------------------------------------
    print("\n" + "=" * 75)
    print("CONFIDENCE EXTREMES ANALYSIS (Calibrated Probabilities)")
    print("=" * 75)
    p_cal_primary = first_split_data['p_cal']
    y_test_primary = first_split_data['y_test']
    
    idx_low = np.where(p_cal_primary < 0.03)[0]
    n_low = len(idx_low)
    acc_low = np.mean(y_test_primary[idx_low] == 0) if n_low > 0 else np.nan
    
    idx_high = np.where(p_cal_primary > 0.98)[0]
    n_high = len(idx_high)
    acc_high = np.mean(y_test_primary[idx_high] == 1) if n_high > 0 else np.nan
    
    print(f"• Extreme Normal Bin (P(Pneumonia) < 3%, i.e. >=97% Normal confidence):")
    print(f"  - Sample count       : {n_low} / 400 ({n_low / 400 * 100:.1f}%)")
    print(f"  - Empirical accuracy : {acc_low * 100:.2f}% (true Normal cases: {np.sum(y_test_primary[idx_low] == 0)}/{n_low})")
    
    print(f"\n• Extreme Pneumonia Bin (P(Pneumonia) > 98%, i.e. >=98% Pneumonia confidence):")
    print(f"  - Sample count       : {n_high} / 400 ({n_high / 400 * 100:.1f}%)")
    print(f"  - Empirical accuracy : {acc_high * 100:.2f}% (true Pneumonia cases: {np.sum(y_test_primary[idx_high] == 1)}/{n_high})")
    
    # -------------------------------------------------------------------------
    # Multi-Seed Benchmark Summary (5 Splits)
    # -------------------------------------------------------------------------
    print("\n" + "=" * 75)
    print("MULTI-SPLIT BENCHMARK SUMMARY (Mean +/- SD across 5 Patient-Disjoint Splits)")
    print("=" * 75)
    print(f"{'Metric':<25} | {'Uncalibrated Sigmoid':<20} | {'Platt Calibrated':<20}")
    print("-" * 75)
    print(f"{'Accuracy':<25} | {df_splits['uncal_acc'].mean()*100:>5.2f}% +/- {df_splits['uncal_acc'].std()*100:.2f}%  | {df_splits['cal_acc'].mean()*100:>5.2f}% +/- {df_splits['cal_acc'].std()*100:.2f}%")
    print(f"{'ROC-AUC':<25} | {df_splits['uncal_auc'].mean():>6.4f} +/- {df_splits['uncal_auc'].std():.4f}   | {df_splits['cal_auc'].mean():>6.4f} +/- {df_splits['cal_auc'].std():.4f}")
    print(f"{'Brier Score (lower=better)':<25} | {df_splits['uncal_brier'].mean():>6.4f} +/- {df_splits['uncal_brier'].std():.4f}   | {df_splits['cal_brier'].mean():>6.4f} +/- {df_splits['cal_brier'].std():.4f}")
    print(f"{'ECE (5 bins, lower=better)':<25} | {df_splits['uncal_ece'].mean():>6.4f} +/- {df_splits['uncal_ece'].std():.4f}   | {df_splits['cal_ece'].mean():>6.4f} +/- {df_splits['cal_ece'].std():.4f}")
    print("-" * 75)
    print(f"Average learned Platt parameters: A = {df_splits['slope_A'].mean():.4f} +/- {df_splits['slope_A'].std():.4f}, B = {df_splits['intercept_B'].mean():.4f} +/- {df_splits['intercept_B'].std():.4f}")
    print(f"Average predict vs predict_proba disagreement: {df_splits['disagree_libsvm'].mean():.1f} / 400 ({df_splits['disagree_libsvm'].mean()/4:.2f}%)")
    
    # -------------------------------------------------------------------------
    # Save Artifacts & Update deploy/
    # -------------------------------------------------------------------------
    figures_dir = PROJECT_ROOT / 'results' / 'figures'
    models_dir = PROJECT_ROOT / 'deploy' / 'models'
    
    # Save Platt model
    joblib.dump(first_split_data['platt_model'], models_dir / 'platt_calibrator.pkl')
    with open(models_dir / 'platt_params.json', 'w') as f:
        json.dump({
            'slope_A': float(first_split_data['platt_model'].coef_[0][0]),
            'intercept_B': float(first_split_data['platt_model'].intercept_[0]),
            'method': 'Platt scaling (5-fold out-of-fold CV)',
            'evaluation_seeds': SEEDS,
            'mean_accuracy': float(df_splits['cal_acc'].mean()),
            'mean_brier': float(df_splits['cal_brier'].mean()),
            'mean_ece': float(df_splits['cal_ece'].mean()),
        }, f, indent=2)
    print("\nSaved calibrator artifacts to deploy/models/: platt_calibrator.pkl, platt_params.json")
    
    # Generate updated figures
    # Figure 1: Reliability Diagram
    ece_u, bc_u, ba_u, bconf_u, bcnt_u, bins = compute_ece(y_test_primary, first_split_data['p_uncal'], n_bins=5)
    ece_c, bc_c, ba_c, bconf_c, bcnt_c, _ = compute_ece(y_test_primary, p_cal_primary, n_bins=5)
    
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(8, 9), gridspec_kw={'height_ratios': [3, 1]}, sharex=True)
    ax1.plot([0, 1], [0, 1], 'k--', lw=1.5, label='Perfect Calibration', alpha=0.7)
    
    valid_u = ~np.isnan(ba_u)
    ax1.plot(bconf_u[valid_u], ba_u[valid_u], 's-', color='#e67e22', lw=2, label=f'Uncalibrated Sigmoid (ECE = {ece_u:.3f}, Brier = {m_u["brier"]:.3f})')
    
    valid_c = ~np.isnan(ba_c)
    ax1.plot(bconf_c[valid_c], ba_c[valid_c], 'o-', color='#8e44ad', lw=2.5, label=f'Platt Calibrated (ECE = {ece_c:.3f}, Brier = {m_c["brier"]:.3f})')
    
    ax1.set_ylabel('Empirical Observed Frequency', fontsize=12, fontweight='bold')
    ax1.set_ylim([-0.05, 1.05])
    ax1.set_title('Reliability Diagram: Patient-Disjoint Quantum Classifier\n(Held-Out Test Set n=400, 5 Bins, Zero Patient Leakage)', fontsize=13, fontweight='bold')
    ax1.legend(loc='upper left', frameon=True, fontsize=10)
    ax1.grid(True, linestyle=':', alpha=0.6)
    
    bin_w = 0.08
    ax2.bar(bc_u - 0.04, bcnt_u, width=bin_w, color='#e67e22', alpha=0.75, label='Uncalibrated Samples')
    ax2.bar(bc_c + 0.04, bcnt_c, width=bin_w, color='#8e44ad', alpha=0.75, label='Calibrated Samples')
    for x_c, cnt in zip(bc_u - 0.04, bcnt_u):
        if cnt > 0: ax2.text(x_c, cnt + 4, str(cnt), ha='center', va='bottom', fontsize=9, color='#d35400', fontweight='bold')
    for x_c, cnt in zip(bc_c + 0.04, bcnt_c):
        if cnt > 0: ax2.text(x_c, cnt + 4, str(cnt), ha='center', va='bottom', fontsize=9, color='#6c3483', fontweight='bold')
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
    sns.histplot(first_split_data['p_uncal'][y_test_primary == 0], bins=25, color='#3498db', label='Normal (True=0)', alpha=0.6, ax=ax_h1, stat='count')
    sns.histplot(first_split_data['p_uncal'][y_test_primary == 1], bins=25, color='#e74c3c', label='Pneumonia (True=1)', alpha=0.6, ax=ax_h1, stat='count')
    ax_h1.set_title(f'Uncalibrated Sigmoid Distribution\n(Mean={np.mean(first_split_data["p_uncal"]):.2f}, Std={np.std(first_split_data["p_uncal"]):.2f})', fontweight='bold')
    ax_h1.set_xlabel('Predicted Probability (P(Pneumonia))')
    ax_h1.set_ylabel('Sample Count')
    ax_h1.set_xlim([0, 1])
    ax_h1.legend(loc='upper center')
    ax_h1.grid(True, linestyle=':', alpha=0.5)
    
    sns.histplot(p_cal_primary[y_test_primary == 0], bins=25, color='#3498db', label='Normal (True=0)', alpha=0.6, ax=ax_h2, stat='count')
    sns.histplot(p_cal_primary[y_test_primary == 1], bins=25, color='#e74c3c', label='Pneumonia (True=1)', alpha=0.6, ax=ax_h2, stat='count')
    ax_h2.set_title(f'Platt-Calibrated Distribution\n(Mean={np.mean(p_cal_primary):.2f}, Std={np.std(p_cal_primary):.2f})', fontweight='bold')
    ax_h2.set_xlabel('Predicted Probability (P(Pneumonia))')
    ax_h2.set_xlim([0, 1])
    ax_h2.legend(loc='upper center')
    ax_h2.grid(True, linestyle=':', alpha=0.5)
    
    plt.suptitle('Confidence Distribution (Patient-Disjoint Test Set)', fontsize=14, fontweight='bold', y=1.02)
    plt.tight_layout()
    plt.savefig(figures_dir / 'calibration_confidence_histogram.png', dpi=300, bbox_inches='tight')
    plt.close()
    
    print("Updated calibration figures generated and saved.")
    print("=" * 75)

if __name__ == '__main__':
    main()
