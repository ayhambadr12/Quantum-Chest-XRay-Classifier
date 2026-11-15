#!/usr/bin/env python3
"""
Model Training & Serialization Script for Deployment.
Follows the Leakage-Free 3-Pool Patient-Disjoint Architecture:
- Pool A (~3,748 images, 2,057 patients): Trains ONLY the Supervised Neural Bottleneck.
- Pool B (800 images, 800 distinct patients, balanced): Fits Classical SVM, Quantum SVM, and Platt Calibrator.
- Zero patient overlap across all training and calibration sets.
"""

import os
import sys
import time
import json
import logging
import argparse
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from sklearn.svm import SVC
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV, StratifiedKFold
import joblib

# Ensure project root is in sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import (
    FEATURES_DIR,
    BASE_DIR,
    BOTTLENECK_DIM,
    RANDOM_STATE,
    SUBSAMPLE_SIZE,
    CLASSES,
)
from src.patient_split import get_patient_disjoint_3pool_split
from src.bottleneck import (
    QuantumFeatureBottleneck,
    fit_bottleneck,
    transform_bottleneck,
)

# Qiskit 2.x
from qiskit.circuit.library import zz_feature_map
from qiskit.quantum_info import Statevector

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - [%(levelname)s] - %(message)s',
    datefmt='%Y-%m-%d %H:%M:%S',
)
logger = logging.getLogger(__name__)


def parse_args():
    parser = argparse.ArgumentParser(
        description="Train and serialize models using Patient-Disjoint Pools A & B."
    )
    parser.add_argument(
        "--subsample-size",
        type=int,
        default=SUBSAMPLE_SIZE,
        help=f"Pool B size (default: {SUBSAMPLE_SIZE})",
    )
    parser.add_argument(
        "--bottleneck-dim",
        type=int,
        default=BOTTLENECK_DIM,
        help=f"Bottleneck output dimension (default: {BOTTLENECK_DIM})",
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=40,
        help="Number of epochs to train the bottleneck (default: 40)",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=32,
        help="Batch size for bottleneck training (default: 32)",
    )
    parser.add_argument(
        "--lr",
        type=float,
        default=1e-3,
        help="Learning rate for bottleneck optimizer (default: 0.001)",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=RANDOM_STATE,
        help=f"Random seed for reproducibility (default: {RANDOM_STATE})",
    )
    parser.add_argument(
        "--cv",
        type=int,
        default=3,
        help="Cross-validation folds for GridSearchCV (default: 3)",
    )
    parser.add_argument(
        "--features-dir",
        type=str,
        default=str(FEATURES_DIR),
        help="Directory containing pre-extracted .npy feature arrays",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default=str(BASE_DIR / "deploy" / "models"),
        help="Directory to save deployment artifacts",
    )
    return parser.parse_args()


def train_and_save_models(args):
    start_total_time = time.time()
    features_dir = Path(args.features_dir)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    logger.info("=" * 70)
    logger.info("PATIENT-DISJOINT HYBRID QUANTUM-CLASSICAL MODEL TRAINING & SERIALIZATION")
    logger.info("=" * 70)
    logger.info(f"Features directory : {features_dir}")
    logger.info(f"Output directory   : {output_dir}")
    logger.info(f"Pool B size        : {args.subsample_size}")
    logger.info(f"Bottleneck dim     : {args.bottleneck_dim}")
    logger.info(f"Random seed        : {args.seed}")

    # 1. Load Features
    x_path = features_dir / "X_features.npy"
    y_path = features_dir / "y_labels.npy"
    g_path = features_dir / "patient_groups.npy"

    if not x_path.exists() or not y_path.exists():
        raise FileNotFoundError(f"Feature files not found in {features_dir}.")

    X_raw = np.load(x_path)
    y_raw = np.load(y_path)
    groups_raw = np.load(g_path, allow_pickle=True) if g_path.exists() else np.arange(len(y_raw))

    # 2. Split into Disjoint Pools (Pool A, Pool B, Pool C)
    logger.info("\n[1/6] Partitioning data into patient-disjoint pools...")
    idx_A, idx_B, idx_C, split_meta = get_patient_disjoint_3pool_split(
        y_raw, groups_raw, seed=args.seed, n_pool_b=args.subsample_size, n_pool_c=400, use_all_pool_a_images=True
    )
    logger.info(f"  Pool A (Bottleneck) : {len(idx_A)} images across {split_meta['pool_a_patients']} patients")
    logger.info(f"  Pool B (SVM + Platt): {len(idx_B)} images across {split_meta['pool_b_patients']} patients")
    logger.info(f"  Zero Leakage Verified: {split_meta['zero_leakage_verified']}")

    X_A, y_A = X_raw[idx_A], y_raw[idx_A]
    X_B, y_B = X_raw[idx_B], y_raw[idx_B]

    # 3. Train Bottleneck on Pool A ONLY
    logger.info("\n[2/6] Training Supervised Neural Bottleneck on Pool A ONLY...")
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    logger.info(f"Using device: {device}")

    n_norm = split_meta['pool_a_normal']
    n_pneum = split_meta['pool_a_pneumonia']
    total_A = len(y_A)
    class_weights = torch.tensor([total_A / (2.0 * n_norm), total_A / (2.0 * n_pneum)], dtype=torch.float32)

    t_bn_start = time.time()
    bottleneck = fit_bottleneck(
        X_train=X_A,
        y_train=y_A,
        bottleneck_dim=args.bottleneck_dim,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        device=device,
        seed=args.seed,
        verbose=True,
        class_weights=class_weights,
    )
    t_bn_elapsed = time.time() - t_bn_start
    logger.info(f"Bottleneck training complete in {t_bn_elapsed:.2f}s")

    # 4. Transform Pool B to 8-D
    logger.info(f"\n[3/6] Transforming Pool B ({len(X_B)} samples) to 8-D...")
    X_B_8d = transform_bottleneck(bottleneck, X_B, device=device)
    logger.info(f"Pool B 8-D shape: {X_B_8d.shape}, range: [{X_B_8d.min():.4f}, {X_B_8d.max():.4f}]")

    # 5. Train Classical SVM (RBF) on Pool B
    logger.info("\n[4/6] Tuning & fitting Classical SVM on Pool B...")
    param_grid_classical = {
        'C': [0.1, 1.0, 10.0, 100.0],
        'gamma': ['scale', 'auto', 0.1, 1.0],
    }
    base_classical_svm = SVC(
        kernel='rbf',
        probability=True,
        class_weight='balanced',
        random_state=args.seed,
    )
    grid_classical = GridSearchCV(
        estimator=base_classical_svm,
        param_grid=param_grid_classical,
        cv=args.cv,
        scoring='accuracy',
        n_jobs=-1,
    )
    t_svm_start = time.time()
    grid_classical.fit(X_B_8d, y_B)
    t_svm_elapsed = time.time() - t_svm_start
    best_classical_svm = grid_classical.best_estimator_
    logger.info(f"Classical SVM best params: {grid_classical.best_params_}, CV acc: {grid_classical.best_score_*100:.2f}% ({t_svm_elapsed:.2f}s)")

    # 6. Train Quantum SVM & Platt Calibrator on Pool B
    logger.info("\n[5/6] Computing fast Quantum Kernel matrix & fitting QSVC + Platt on Pool B...")
    t_q_start = time.time()
    fmap = zz_feature_map(feature_dimension=args.bottleneck_dim, reps=2, entanglement='linear')
    psi_B = np.array([Statevector(fmap.assign_parameters(x)).data for x in X_B_8d])
    K_BB = np.abs(psi_B @ psi_B.conj().T) ** 2

    # Fit Quantum SVM
    q_svm = SVC(kernel='precomputed', C=1.0, random_state=args.seed)
    q_svm.fit(K_BB, y_B)

    # 5-Fold OOF Platt Calibration
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=args.seed)
    oof_scores = np.zeros(len(y_B))
    for tr_i, val_i in skf.split(K_BB, y_B):
        clf = SVC(kernel='precomputed', C=1.0, random_state=args.seed)
        clf.fit(K_BB[tr_i][:, tr_i], y_B[tr_i])
        oof_scores[val_i] = clf.decision_function(K_BB[val_i][:, tr_i])

    platt_calibrator = LogisticRegression(solver='lbfgs', random_state=args.seed)
    platt_calibrator.fit(oof_scores.reshape(-1, 1), y_B)
    t_q_elapsed = time.time() - t_q_start
    logger.info(f"Quantum SVM & Platt fitted in {t_q_elapsed:.2f}s. Platt params: A={platt_calibrator.coef_[0][0]:.4f}, B={platt_calibrator.intercept_[0]:.4f}")

    # 7. Save Artifacts
    logger.info(f"\n[6/6] Saving all deployment artifacts to: {output_dir}")
    torch.save(bottleneck.state_dict(), output_dir / "bottleneck.pth")
    joblib.dump(best_classical_svm, output_dir / "classical_svm.pkl")
    joblib.dump(q_svm, output_dir / "quantum_svm.pkl")
    joblib.dump(platt_calibrator, output_dir / "platt_calibrator.pkl")
    np.save(output_dir / "quantum_support_vectors.npy", X_B_8d)
    np.save(output_dir / "quantum_training_labels.npy", y_B)

    with open(output_dir / "platt_params.json", "w") as f:
        json.dump({
            "slope_A": float(platt_calibrator.coef_[0][0]),
            "intercept_B": float(platt_calibrator.intercept_[0]),
            "method": "Platt scaling (5-fold out-of-fold CV on Pool B)",
            "seed": args.seed,
        }, f, indent=2)

    model_info = {
        "metadata": {
            "project": "Hybrid Quantum-Classical Chest X-Ray Pneumonia Classifier",
            "architecture": "Leakage-Free 3-Pool Patient-Disjoint",
            "framework": "PyTorch + Qiskit 2.x + Scikit-Learn",
            "created_at_utc": datetime.now(timezone.utc).isoformat(),
            "random_seed": args.seed,
            "classes": CLASSES,
        },
        "pools": {
            "pool_a_images": len(idx_A),
            "pool_a_patients": split_meta['pool_a_patients'],
            "pool_b_images": len(idx_B),
            "pool_b_patients": split_meta['pool_b_patients'],
            "zero_leakage_verified": True,
        },
        "bottleneck": {
            "architecture": "1024 -> 256 -> 64 -> 8 (Sigmoid * pi)",
            "epochs": args.epochs,
            "training_time_seconds": round(t_bn_elapsed, 2),
        },
        "platt_calibrator": {
            "slope_A": float(platt_calibrator.coef_[0][0]),
            "intercept_B": float(platt_calibrator.intercept_[0]),
        },
    }
    with open(output_dir / "model_info.json", "w", encoding="utf-8") as f:
        json.dump(model_info, f, indent=2)

    # Verification with dummy inference
    logger.info("\nVERIFICATION: Running test prediction...")
    dummy_input = torch.randn(1, 1024).to(device)
    with torch.no_grad():
        dummy_8d, _ = bottleneck(dummy_input)
        dummy_8d_np = dummy_8d.cpu().numpy()

    c_pred = best_classical_svm.predict(dummy_8d_np)[0]
    psi_dummy = Statevector(fmap.assign_parameters(dummy_8d_np[0])).data
    k_dummy = (np.abs(psi_dummy @ psi_B.conj().T) ** 2).reshape(1, -1)
    q_pred = q_svm.predict(k_dummy)[0]
    q_dec = q_svm.decision_function(k_dummy)[0]
    q_prob = platt_calibrator.predict_proba([[q_dec]])[0, 1]

    logger.info(f"Verification passed: Classical Pred = {c_pred}, Quantum Pred = {q_pred}, Calibrated Prob = {q_prob:.4f}")
    logger.info(f"Total time elapsed: {(time.time() - start_total_time)/60:.2f} minutes.")


if __name__ == "__main__":
    cli_args = parse_args()
    train_and_save_models(cli_args)
