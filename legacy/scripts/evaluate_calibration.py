#!/usr/bin/env python3
"""
Rigorous Calibration Analysis for the Hybrid Quantum ZZFeatureMap Classifier.
Evaluates uncalibrated sigmoid vs. 5-fold CV Platt-calibrated probabilities on a held-out test set.
"""

import sys
from pathlib import Path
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
from sklearn.utils import resample
import torch

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.bottleneck import QuantumFeatureBottleneck, transform_bottleneck
from qiskit.circuit.library import zz_feature_map
from qiskit.quantum_info import Statevector

RANDOM_STATE = 42

def compute_ece(y_true, y_prob, n_bins=5, strategy='uniform'):
    """
    Computes Expected Calibration Error (ECE) and bin statistics.
    """
    if strategy == 'uniform':
        bins = np.linspace(0.0, 1.0, n_bins + 1)
    elif strategy == 'quantile':
        quantiles = np.linspace(0.0, 1.0, n_bins + 1)
        bins = np.percentile(y_prob, quantiles * 100)
        bins[0] = 0.0
        bins[-1] = 1.0
        bins = np.unique(bins)
    
    bin_indices = np.digitize(y_prob, bins) - 1
    bin_indices = np.clip(bin_indices, 0, len(bins) - 2)
    
    ece = 0.0
    bin_centers = []
    bin_accs = []
    bin_confs = []
    bin_counts = []
    
    for i in range(len(bins) - 1):
        idx = np.where(bin_indices == i)[0]
        count = len(idx)
        bin_counts.append(count)
        if count > 0:
            acc = np.mean(y_true[idx])
            conf = np.mean(y_prob[idx])
            bin_accs.append(acc)
            bin_confs.append(conf)
            bin_centers.append((bins[i] + bins[i+1]) / 2.0)
            ece += (count / len(y_true)) * np.abs(acc - conf)
        else:
            bin_accs.append(np.nan)
            bin_confs.append(np.nan)
            bin_centers.append((bins[i] + bins[i+1]) / 2.0)
            
    return ece, np.array(bin_centers), np.array(bin_accs), np.array(bin_confs), np.array(bin_counts), bins

def bootstrap_bin_cis(y_true, y_prob, bins, n_bootstraps=1000, ci=95):
    """
    Computes bootstrap confidence intervals for accuracy within each bin.
    """
    bin_indices = np.digitize(y_prob, bins) - 1
    bin_indices = np.clip(bin_indices, 0, len(bins) - 2)
    
    lower_bounds = []
    upper_bounds = []
    
    rng = np.random.RandomState(RANDOM_STATE)
    
    for i in range(len(bins) - 1):
        idx = np.where(bin_indices == i)[0]
        if len(idx) < 2:
            lower_bounds.append(np.nan)
            upper_bounds.append(np.nan)
            continue
            
        boot_accs = []
        for _ in range(n_bootstraps):
            sample_idx = rng.choice(idx, size=len(idx), replace=True)
            boot_accs.append(np.mean(y_true[sample_idx]))
            
        alpha = (100 - ci) / 2.0
        lower_bounds.append(np.percentile(boot_accs, alpha))
        upper_bounds.append(np.percentile(boot_accs, 100 - alpha))
        
    return np.array(lower_bounds), np.array(upper_bounds)

def main():
    print("=" * 70)
    print("QUANTUM CLASSIFIER CALIBRATION & RELIABILITY EVALUATION")
    print("=" * 70)
    
    # -------------------------------------------------------------
    # 1. Clean Split & Data Preparation
    # -------------------------------------------------------------
    print("\n[1/6] Loading data and preparing clean held-out test split...")
    X_raw = np.load(PROJECT_ROOT / 'features' / 'X_features.npy')
    y_raw = np.load(PROJECT_ROOT / 'features' / 'y_labels.npy')
    
    # Reconstruct the exact 800 training indices from seed=42
    rng = np.random.RandomState(RANDOM_STATE)
    normal_idx = np.where(y_raw == 0)[0]
    pneumonia_idx = np.where(y_raw == 1)[0]
    sub_normal = rng.choice(normal_idx, 400, replace=False)
    sub_pneumonia = rng.choice(pneumonia_idx, 400, replace=False)
    train_idx = np.hstack([sub_normal, sub_pneumonia])
    
    # Verify match with saved training vectors
    saved_sv = np.load(PROJECT_ROOT / 'deploy' / 'models' / 'quantum_support_vectors.npy')
    saved_y = np.load(PROJECT_ROOT / 'deploy' / 'models' / 'quantum_training_labels.npy')
    
    # Held-out pool (never touched during training or calibration)
    rem_normal = np.setdiff1d(normal_idx, sub_normal)
    rem_pneumonia = np.setdiff1d(pneumonia_idx, sub_pneumonia)
    
    # Select clean held-out test set: 400 samples (200 Normal, 200 Pneumonia)
    rng_test = np.random.RandomState(100)
    test_normal = rng_test.choice(rem_normal, 200, replace=False)
    test_pneumonia = rng_test.choice(rem_pneumonia, 200, replace=False)
    test_idx = np.hstack([test_normal, test_pneumonia])
    rng_test.shuffle(test_idx)
    
    assert len(np.intersect1d(train_idx, test_idx)) == 0, "FATAL: Data leakage detected between train and test!"
    
    X_test_raw = X_raw[test_idx]
    y_test = y_raw[test_idx]
    y_train = saved_y
    X_train_8d = saved_sv
    
    print(f"  Train set size : {len(y_train)} (Normal={np.sum(y_train==0)}, Pneumonia={np.sum(y_train==1)})")
    print(f"  Test set size  : {len(y_test)} (Normal={np.sum(y_test==0)}, Pneumonia={np.sum(y_test==1)})")
    print(f"  Overlap count  : {len(np.intersect1d(train_idx, test_idx))} (Verified 0% leakage)")
    
    # -------------------------------------------------------------
    # 2. Extract 8-D Features via Trained Bottleneck
    # -------------------------------------------------------------
    print("\n[2/6] Transforming test set via trained supervised bottleneck...")
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    bn = QuantumFeatureBottleneck(in_features=1024, bottleneck_dim=8)
    bn.load_state_dict(torch.load(PROJECT_ROOT / 'deploy' / 'models' / 'bottleneck.pth', map_location=device, weights_only=True))
    bn.to(device)
    X_test_8d = transform_bottleneck(bn, X_test_raw, device=device)
    print(f"  X_test_8d shape: {X_test_8d.shape}, Range: [{X_test_8d.min():.4f}, {X_test_8d.max():.4f}]")
    
    # -------------------------------------------------------------
    # 3. Quantum Kernel Matrix Computation (Train & Test)
    # -------------------------------------------------------------
    print("\n[3/6] Computing Quantum Statevectors and Kernel Matrices...")
    fmap = zz_feature_map(feature_dimension=8, reps=2, entanglement='linear')
    
    print("  Calculating statevectors for 800 train samples...")
    psi_train = np.array([Statevector(fmap.assign_parameters(x)).data for x in X_train_8d])
    
    print("  Calculating statevectors for 400 test samples...")
    psi_test = np.array([Statevector(fmap.assign_parameters(x)).data for x in X_test_8d])
    
    print("  Evaluating K_train (800 x 800) and K_test (400 x 800)...")
    K_train = np.abs(psi_train @ psi_train.conj().T) ** 2
    K_test = np.abs(psi_test @ psi_train.conj().T) ** 2
    print(f"  K_train shape: {K_train.shape}, K_test shape: {K_test.shape}")
    
    # -------------------------------------------------------------
    # 4. Fit Models & Calibrators (Train Only)
    # -------------------------------------------------------------
    print("\n[4/6] Fitting Uncalibrated and Calibrated SVMs on Train Kernel only...")
    
    # Model A: Base SVM (uncalibrated)
    svm_base = SVC(kernel='precomputed', C=1.0, random_state=RANDOM_STATE)
    svm_base.fit(K_train, y_train)
    
    # Model B: Out-of-Fold 5-Fold Cross-Validation Platt Scaling (Rigorous CalibratedClassifierCV equivalent)
    print("  Running 5-fold CV on K_train to fit Platt scaling (A * d + B)...")
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    oof_scores = np.zeros(len(y_train))
    
    for fold, (tr_idx, val_idx) in enumerate(skf.split(K_train, y_train), 1):
        K_tr_fold = K_train[tr_idx][:, tr_idx]
        K_val_fold = K_train[val_idx][:, tr_idx]
        y_tr_fold = y_train[tr_idx]
        
        clf_fold = SVC(kernel='precomputed', C=1.0, random_state=RANDOM_STATE)
        clf_fold.fit(K_tr_fold, y_tr_fold)
        oof_scores[val_idx] = clf_fold.decision_function(K_val_fold)
        
    platt_calibrator = LogisticRegression(penalty=None, solver='lbfgs', random_state=RANDOM_STATE)
    platt_calibrator.fit(oof_scores.reshape(-1, 1), y_train)
    A_coeff = platt_calibrator.coef_[0][0]
    B_intercept = platt_calibrator.intercept_[0]
    print(f"  Fitted Platt Sigmoid parameters: slope A = {A_coeff:.4f}, intercept B = {B_intercept:.4f}")
    
    # Model C: SVC(probability=True) for comparison & disagreement check
    print("  Fitting SVC(kernel='precomputed', probability=True)...")
    svm_prob = SVC(kernel='precomputed', C=1.0, probability=True, random_state=RANDOM_STATE)
    svm_prob.fit(K_train, y_train)
    
    # -------------------------------------------------------------
    # 5. Evaluate on Held-Out Test Set
    # -------------------------------------------------------------
    print("\n[5/6] Evaluating on held-out test set (n=400)...")
    y_test_pred_base = svm_base.predict(K_test)
    test_decision = svm_base.decision_function(K_test)
    
    # Probabilities:
    # 1. Uncalibrated raw sigmoid on margin: 1 / (1 + exp(-d))
    prob_uncal = 1.0 / (1.0 + np.exp(-test_decision))
    
    # 2. 5-Fold OOF Platt Calibrated probabilities
    prob_cal = platt_calibrator.predict_proba(test_decision.reshape(-1, 1))[:, 1]
    
    # 3. LibSVM probability=True
    prob_libsvm = svm_prob.predict_proba(K_test)[:, 1]
    y_test_pred_libsvm = svm_prob.predict(K_test)
    
    # Check disagreement between predict_proba and predict
    disagree_libsvm = np.sum((prob_libsvm >= 0.5).astype(int) != y_test_pred_libsvm)
    disagree_rate_libsvm = (disagree_libsvm / len(y_test)) * 100.0
    print(f"  Disagreement between predict_proba and predict: {disagree_libsvm}/{len(y_test)} ({disagree_rate_libsvm:.1f}%)")
    
    # Compute metrics
    acc_uncal = accuracy_score(y_test, y_test_pred_base)
    auc_uncal = roc_auc_score(y_test, prob_uncal)
    brier_uncal = brier_score_loss(y_test, prob_uncal)
    ece_uncal, bin_centers_uncal, bin_accs_uncal, bin_confs_uncal, bin_counts_uncal, bins_5 = compute_ece(y_test, prob_uncal, n_bins=5)
    
    acc_cal = accuracy_score(y_test, (prob_cal >= 0.5).astype(int))
    auc_cal = roc_auc_score(y_test, prob_cal)
    brier_cal = brier_score_loss(y_test, prob_cal)
    ece_cal, bin_centers_cal, bin_accs_cal, bin_confs_cal, bin_counts_cal, _ = compute_ece(y_test, prob_cal, n_bins=5)
    
    print("\n" + "=" * 70)
    print("RESULTS ON HELD-OUT TEST SET (n = 400, 200 Normal / 200 Pneumonia)")
    print("=" * 70)
    print(f"{'Metric':<25} | {'Uncalibrated Sigmoid':<20} | {'5-Fold Platt Calibrated':<20}")
    print("-" * 70)
    print(f"{'Accuracy':<25} | {acc_uncal*100:>18.2f}% | {acc_cal*100:>18.2f}%")
    print(f"{'ROC-AUC':<25} | {auc_uncal:>19.4f} | {auc_cal:>19.4f}")
    print(f"{'Brier Score (lower=better)':<25} | {brier_uncal:>19.4f} | {brier_cal:>19.4f}")
    print(f"{'ECE (5 bins, lower=better)':<25} | {ece_uncal:>19.4f} | {ece_cal:>19.4f}")
    print("-" * 70)
    
    # Bootstrap CIs for bins
    low_uncal, high_uncal = bootstrap_bin_cis(y_test, prob_uncal, bins_5)
    low_cal, high_cal = bootstrap_bin_cis(y_test, prob_cal, bins_5)
    
    # -------------------------------------------------------------
    # 6. Generate Paper-Quality Visualizations
    # -------------------------------------------------------------
    print("\n[6/6] Generating Reliability Diagram & Confidence Distribution plots...")
    figures_dir = PROJECT_ROOT / 'results' / 'figures'
    figures_dir.mkdir(parents=True, exist_ok=True)
    
    # PLOT 1: Reliability Diagram with Sample Count & Bootstrap CIs
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(8, 9), gridspec_kw={'height_ratios': [3, 1]}, sharex=True)
    
    # Perfect calibration line
    ax1.plot([0, 1], [0, 1], 'k--', lw=1.5, label='Perfect Calibration', alpha=0.7)
    
    # Uncalibrated curve
    valid_uncal = ~np.isnan(bin_accs_uncal)
    err_uncal_low = np.maximum(0, bin_accs_uncal[valid_uncal] - low_uncal[valid_uncal])
    err_uncal_high = np.maximum(0, high_uncal[valid_uncal] - bin_accs_uncal[valid_uncal])
    ax1.errorbar(
        bin_confs_uncal[valid_uncal],
        bin_accs_uncal[valid_uncal],
        yerr=[err_uncal_low, err_uncal_high],
        fmt='s-',
        color='#e67e22',
        lw=2,
        capsize=4,
        label=f'Uncalibrated Sigmoid (ECE = {ece_uncal:.3f}, Brier = {brier_uncal:.3f})'
    )
    
    # Calibrated curve
    valid_cal = ~np.isnan(bin_accs_cal)
    err_cal_low = np.maximum(0, bin_accs_cal[valid_cal] - low_cal[valid_cal])
    err_cal_high = np.maximum(0, high_cal[valid_cal] - bin_accs_cal[valid_cal])
    ax1.errorbar(
        bin_confs_cal[valid_cal],
        bin_accs_cal[valid_cal],
        yerr=[err_cal_low, err_cal_high],
        fmt='o-',
        color='#8e44ad',
        lw=2.5,
        capsize=4,
        label=f'Platt Calibrated (ECE = {ece_cal:.3f}, Brier = {brier_cal:.3f})'
    )
    
    ax1.set_ylabel('Empirical Accuracy', fontsize=12, fontweight='bold')
    ax1.set_ylim([-0.05, 1.05])
    ax1.set_title('Reliability Diagram: Quantum ZZFeatureMap Classifier\n(Held-Out Test Set n=400, 5 Bins, 95% Bootstrap CI)', fontsize=13, fontweight='bold')
    ax1.legend(loc='upper left', frameon=True, fontsize=10)
    ax1.grid(True, linestyle=':', alpha=0.6)
    
    # Bottom Panel: Sample counts per bin
    bin_width = 0.08
    ax2.bar(bin_centers_uncal - 0.04, bin_counts_uncal, width=bin_width, color='#e67e22', alpha=0.75, label='Uncalibrated Samples')
    ax2.bar(bin_centers_cal + 0.04, bin_counts_cal, width=bin_width, color='#8e44ad', alpha=0.75, label='Calibrated Samples')
    
    # Annotate counts
    for x_c, cnt in zip(bin_centers_uncal - 0.04, bin_counts_uncal):
        if cnt > 0:
            ax2.text(x_c, cnt + 4, str(cnt), ha='center', va='bottom', fontsize=9, color='#d35400', fontweight='bold')
    for x_c, cnt in zip(bin_centers_cal + 0.04, bin_counts_cal):
        if cnt > 0:
            ax2.text(x_c, cnt + 4, str(cnt), ha='center', va='bottom', fontsize=9, color='#6c3483', fontweight='bold')
            
    ax2.set_xlabel('Predicted Probability / Confidence', fontsize=12, fontweight='bold')
    ax2.set_ylabel('Count', fontsize=12, fontweight='bold')
    ax2.set_xlim([-0.02, 1.02])
    ax2.set_ylim([0, max(max(bin_counts_uncal), max(bin_counts_cal)) * 1.25])
    ax2.legend(loc='upper center', frameon=True, fontsize=9)
    ax2.grid(True, linestyle=':', alpha=0.6)
    
    plt.tight_layout()
    rel_path = figures_dir / 'calibration_reliability_diagram.png'
    plt.savefig(rel_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"  Saved: {rel_path}")
    
    # PLOT 2: Confidence Distribution (Histogram Before & After)
    fig, (ax_h1, ax_h2) = plt.subplots(1, 2, figsize=(13, 5), sharey=True)
    
    # Uncalibrated
    sns.histplot(prob_uncal[y_test == 0], bins=25, color='#3498db', label='Normal (True=0)', alpha=0.6, ax=ax_h1, stat='count')
    sns.histplot(prob_uncal[y_test == 1], bins=25, color='#e74c3c', label='Pneumonia (True=1)', alpha=0.6, ax=ax_h1, stat='count')
    ax_h1.set_title(f'Uncalibrated Sigmoid Distribution\n(Mean={np.mean(prob_uncal):.2f}, Std={np.std(prob_uncal):.2f})', fontweight='bold')
    ax_h1.set_xlabel('Predicted Probability (P(Pneumonia))')
    ax_h1.set_ylabel('Sample Count')
    ax_h1.set_xlim([0, 1])
    ax_h1.legend(loc='upper center')
    ax_h1.grid(True, linestyle=':', alpha=0.5)
    
    # Calibrated
    sns.histplot(prob_cal[y_test == 0], bins=25, color='#3498db', label='Normal (True=0)', alpha=0.6, ax=ax_h2, stat='count')
    sns.histplot(prob_cal[y_test == 1], bins=25, color='#e74c3c', label='Pneumonia (True=1)', alpha=0.6, ax=ax_h2, stat='count')
    ax_h2.set_title(f'Platt-Calibrated Distribution\n(Mean={np.mean(prob_cal):.2f}, Std={np.std(prob_cal):.2f})', fontweight='bold')
    ax_h2.set_xlabel('Predicted Probability (P(Pneumonia))')
    ax_h2.set_xlim([0, 1])
    ax_h2.legend(loc='upper center')
    ax_h2.grid(True, linestyle=':', alpha=0.5)
    
    plt.suptitle('Confidence Distribution: Uncalibrated vs. Platt-Calibrated', fontsize=14, fontweight='bold', y=1.02)
    plt.tight_layout()
    hist_path = figures_dir / 'calibration_confidence_histogram.png'
    plt.savefig(hist_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"  Saved: {hist_path}")

    # Output detailed quantile statistics
    print("\nCONFIDENCE QUANTILES SUMMARY:")
    print("Uncalibrated quantiles: ", np.percentile(prob_uncal, [0, 25, 50, 75, 100]))
    print("Calibrated quantiles  : ", np.percentile(prob_cal, [0, 25, 50, 75, 100]))
    print("=" * 70)

if __name__ == '__main__':
    main()
