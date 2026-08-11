"""
Classical baseline module for the Hybrid Quantum-Classical Chest X-Ray Pneumonia Classifier.
Trains and evaluates a classical SVM on both the full dataset and the subsample.
"""

import os
import numpy as np
import pandas as pd
from sklearn.svm import SVC
from sklearn.model_selection import StratifiedKFold
import logging
import sys

# Assume config is available in the PYTHONPATH or relative
from src.config import FEATURES_DIR, RESULTS_DIR
from src.evaluation import compute_metrics, format_results_table, save_results

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

def evaluate_dataset(X: np.ndarray, y: np.ndarray, dataset_name: str) -> dict:
    """
    Evaluates SVM with RBF kernel using 5-fold StratifiedKFold.
    
    Args:
        X: Feature matrix
        y: Labels
        dataset_name: Name of the dataset being evaluated
        
    Returns:
        Dictionary containing mean and std of metrics
    """
    logger.info(f"Evaluating classical baseline on {dataset_name} (shape: {X.shape})")
    
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    metrics_list = []
    
    for fold, (train_idx, test_idx) in enumerate(skf.split(X, y), 1):
        X_train, X_test = X[train_idx], X[test_idx]
        y_train, y_test = y[train_idx], y[test_idx]
        
        # SVM with RBF kernel, probability=True for AUC-ROC
        svm = SVC(kernel='rbf', probability=True, random_state=42)
        svm.fit(X_train, y_train)
        
        y_pred = svm.predict(X_test)
        y_prob = svm.predict_proba(X_test)[:, 1]
        
        fold_metrics = compute_metrics(y_test, y_pred, y_prob)
        metrics_list.append(fold_metrics)
        logger.debug(f"Fold {fold} - Accuracy: {fold_metrics['accuracy']:.4f}")
        
    # Aggregate metrics
    aggregated_metrics = {}
    for key in metrics_list[0].keys():
        values = [m[key] for m in metrics_list]
        aggregated_metrics[f"{key}_mean"] = np.mean(values)
        aggregated_metrics[f"{key}_std"] = np.std(values)
        
    return aggregated_metrics

def run_classical_baseline() -> dict:
    """
    Runs the classical SVM baseline on both full dataset and subsample.
    
    Returns:
        Dictionary mapping dataset name to its aggregated metrics.
    """
    os.makedirs(RESULTS_DIR, exist_ok=True)
    
    try:
        X_full = np.load(os.path.join(FEATURES_DIR, 'X_pca.npy'))
        y_full = np.load(os.path.join(FEATURES_DIR, 'y_labels.npy'))
        X_sub = np.load(os.path.join(FEATURES_DIR, 'X_pca_subsample.npy'))
        y_sub = np.load(os.path.join(FEATURES_DIR, 'y_labels_subsample.npy'))
    except FileNotFoundError as e:
        logger.error(f"Error loading data: {e}")
        sys.exit(1)
        
    results = {}
    results['Classical_Full'] = evaluate_dataset(X_full, y_full, "Full Dataset")
    results['Classical_Subsample'] = evaluate_dataset(X_sub, y_sub, "Subsample")
    
    # Format and save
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
