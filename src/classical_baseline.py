"""
Classical baseline module for the Hybrid Quantum-Classical Chest X-Ray Pneumonia Classifier.

Runs a LEAKAGE-FREE nested evaluation: for each outer CV fold (grouped by
patient), the supervised bottleneck (1024-D -> 8-D) is fit ONLY on that
fold's training data, then used to transform both the training and held-out
test data before the downstream SVM is trained/evaluated. The bottleneck
never sees a test fold's labels, and no patient's images span both sides
of a fold.
"""

import os
import sys
import logging

import numpy as np
import pandas as pd
from sklearn.svm import SVC
from sklearn.model_selection import StratifiedGroupKFold

from src.config import FEATURES_DIR, RESULTS_DIR, BOTTLENECK_DIM, RANDOM_STATE, N_FOLDS
from src.evaluation import compute_metrics, format_results_table
from src.bottleneck import fit_bottleneck, transform_bottleneck
from src.sampling import make_balanced_subsample

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


def evaluate_dataset(
    X_raw: np.ndarray,
    y: np.ndarray,
    groups: np.ndarray,
    dataset_name: str,
    n_splits: int = N_FOLDS,
) -> dict:
    """
    Nested, leakage-free evaluation: per outer fold, fit bottleneck on
    train only, transform both splits, then fit/evaluate SVM.

    Args:
        X_raw: RAW 1024-D CheXNet features (NOT pre-reduced).
        y: labels
        groups: patient-group ids, same length/order as X_raw and y
        dataset_name: label for logging
        n_splits: number of CV folds

    Returns:
        Dict of aggregated (mean/std) metrics across outer folds.
    """
    logger.info(f"Evaluating classical baseline (nested, leakage-free) on "
                f"{dataset_name} (shape: {X_raw.shape})")

    sgkf = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=RANDOM_STATE)
    metrics_list = []

    for fold, (train_idx, test_idx) in enumerate(sgkf.split(X_raw, y, groups=groups), 1):
        X_train_raw, X_test_raw = X_raw[train_idx], X_raw[test_idx]
        y_train, y_test = y[train_idx], y[test_idx]

        # Fit bottleneck on TRAIN ONLY for this fold -- test labels never
        # touch this model, unlike the old single-pass full-dataset fit.
        bottleneck = fit_bottleneck(
            X_train_raw, y_train, bottleneck_dim=BOTTLENECK_DIM, seed=RANDOM_STATE + fold
        )
        X_train = transform_bottleneck(bottleneck, X_train_raw)
        X_test = transform_bottleneck(bottleneck, X_test_raw)

        from sklearn.model_selection import GridSearchCV
        base_svm = SVC(
            kernel='rbf', probability=True, random_state=RANDOM_STATE,
            class_weight='balanced',
        )
        param_grid = {'C': [0.1, 1.0, 10.0, 100.0], 'gamma': ['scale', 'auto', 0.1, 1.0]}
        svm = GridSearchCV(base_svm, param_grid, cv=3, scoring='accuracy', n_jobs=-1)
        svm.fit(X_train, y_train)
        
        logger.info(f"    Best params for fold {fold}: {svm.best_params_}")

        y_pred = svm.predict(X_test)
        y_prob = svm.predict_proba(X_test)[:, 1]

        fold_metrics = compute_metrics(y_test, y_pred, y_prob)
        metrics_list.append(fold_metrics)
        logger.info(
            f"  Fold {fold} - Accuracy: {fold_metrics['accuracy']:.4f} "
            f"(train={len(train_idx)}, test={len(test_idx)}, "
            f"train_patients={len(set(groups[train_idx]))}, "
            f"test_patients={len(set(groups[test_idx]))})"
        )

    aggregated_metrics = {}
    for key in metrics_list[0].keys():
        values = [m[key] for m in metrics_list]
        aggregated_metrics[f"{key}_mean"] = np.mean(values)
        aggregated_metrics[f"{key}_std"] = np.std(values)

    return aggregated_metrics


def run_classical_baseline() -> dict:
    """
    Runs the leakage-free classical SVM baseline on both the full dataset
    and a balanced subsample (the latter to sanity-check the subsample
    used for the quantum experiments is representative).

    Returns:
        Dictionary mapping dataset name to its aggregated metrics.
    """
    os.makedirs(RESULTS_DIR, exist_ok=True)

    try:
        X_raw = np.load(FEATURES_DIR / 'X_features.npy')
        y = np.load(FEATURES_DIR / 'y_labels.npy')
        groups = np.load(FEATURES_DIR / 'patient_groups.npy', allow_pickle=True)
    except FileNotFoundError as e:
        logger.error(f"Error loading data: {e}")
        sys.exit(1)

    results = {}
    results['Classical_Full'] = evaluate_dataset(X_raw, y, groups, "Full Dataset")

    # Same seed/logic as quantum_classifier.py's subsample -> directly
    # comparable numbers on the exact same 500 samples.
    X_sub_raw, y_sub, groups_sub = make_balanced_subsample(X_raw, y, groups)
    results['Classical_Subsample'] = evaluate_dataset(
        X_sub_raw, y_sub, groups_sub, "Subsample"
    )

    format_results_table(results)

    df_results = []
    for model, metrics in results.items():
        row = {'Model': model}
        row.update(metrics)
        df_results.append(row)

    df = pd.DataFrame(df_results)
    save_path = os.path.join(RESULTS_DIR, 'classical_results.csv')
    df.to_csv(save_path, index=False)
    logger.info(f"Saved classical results to {save_path}")

    return results


if __name__ == "__main__":
    run_classical_baseline()