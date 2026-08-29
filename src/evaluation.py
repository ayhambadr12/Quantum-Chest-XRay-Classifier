"""
Evaluation module containing functions to compute metrics, format tables, and save results.
"""

import os
import numpy as np
import pandas as pd
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                             f1_score, roc_auc_score, hinge_loss, log_loss)
from src.config import RESULTS_DIR

def compute_metrics(y_true, y_pred, y_prob=None) -> dict:
    """
    Computes classification metrics.
    
    Args:
        y_true: True labels
        y_pred: Predicted labels
        y_prob: Predicted probabilities or decision function scores (optional)
        
    Returns:
        dict: Dictionary of metrics.
    """
    metrics = {
        'accuracy': accuracy_score(y_true, y_pred),
        'precision': precision_score(y_true, y_pred, zero_division=0),
        'recall': recall_score(y_true, y_pred, zero_division=0),
        'f1': f1_score(y_true, y_pred, zero_division=0)
    }
    
    if y_prob is not None:
        metrics['auc_roc'] = roc_auc_score(y_true, y_prob)
        # Hinge loss -- natural SVM loss function
        # sklearn hinge_loss requires labels in {-1, +1}, not {0, 1}
        y_true_hinge = np.where(np.array(y_true) == 0, -1, 1)
        metrics['hinge_loss'] = hinge_loss(y_true_hinge, y_prob)
        # Log loss -- requires probabilities in [0, 1]
        try:
            prob_min, prob_max = np.min(y_prob), np.max(y_prob)
            if prob_min < 0 or prob_max > 1:
                # Decision function scores -> sigmoid to get probabilities
                y_prob_scaled = 1 / (1 + np.exp(-y_prob))
            else:
                y_prob_scaled = y_prob
            metrics['log_loss'] = log_loss(y_true, y_prob_scaled)
        except Exception:
            metrics['log_loss'] = float('nan')
    else:
        metrics['auc_roc'] = float('nan')
        metrics['hinge_loss'] = float('nan')
        metrics['log_loss'] = float('nan')
        
    return metrics

def format_results_table(results_dict: dict):
    """
    Prints a nicely formatted comparison table for the given results.
    
    Args:
        results_dict: Dictionary mapping model names to metrics dictionaries (with mean and std).
    """
    print("-" * 140)
    print(f"{'Model':<25} | {'Accuracy':<15} | {'Precision':<15} | {'Recall':<15} | {'F1-Score':<15} | {'AUC-ROC':<15} | {'Hinge Loss':<15} | {'Log Loss':<15}")
    print("-" * 140)
    
    for model, metrics in results_dict.items():
        acc = f"{metrics.get('accuracy_mean', 0):.3f}+/-{metrics.get('accuracy_std', 0):.3f}"
        prec = f"{metrics.get('precision_mean', 0):.3f}+/-{metrics.get('precision_std', 0):.3f}"
        rec = f"{metrics.get('recall_mean', 0):.3f}+/-{metrics.get('recall_std', 0):.3f}"
        f1 = f"{metrics.get('f1_mean', 0):.3f}+/-{metrics.get('f1_std', 0):.3f}"
        auc = f"{metrics.get('auc_roc_mean', 0):.3f}+/-{metrics.get('auc_roc_std', 0):.3f}"
        hl = f"{metrics.get('hinge_loss_mean', 0):.3f}+/-{metrics.get('hinge_loss_std', 0):.3f}"
        ll = f"{metrics.get('log_loss_mean', 0):.3f}+/-{metrics.get('log_loss_std', 0):.3f}"
        
        print(f"{model:<25} | {acc:<15} | {prec:<15} | {rec:<15} | {f1:<15} | {auc:<15} | {hl:<15} | {ll:<15}")
    print("-" * 140)

def save_results(results_dict: dict, filename: str):
    """
    Saves results dictionary to a CSV file.
    """
    os.makedirs(RESULTS_DIR, exist_ok=True)
    df_results = []
    for model, metrics in results_dict.items():
        row = {'Model': model}
        row.update(metrics)
        df_results.append(row)
        
    df = pd.DataFrame(df_results)
    save_path = os.path.join(RESULTS_DIR, filename)
    df.to_csv(save_path, index=False)
    print(f"Results saved to {save_path}")

def load_all_results() -> pd.DataFrame:
    """
    Loads all results CSV files and combines them.
    
    Returns:
        pd.DataFrame: Combined results DataFrame.
    """
    dfs = []
    files = ['classical_results.csv', 'quantum_results_ideal.csv', 'quantum_results_noisy.csv']
    
    for f in files:
        path = os.path.join(RESULTS_DIR, f)
        if os.path.exists(path):
            dfs.append(pd.read_csv(path))
            
    if dfs:
        return pd.concat(dfs, ignore_index=True)
    return pd.DataFrame()

def print_comparison_table(all_results: pd.DataFrame):
    """
    Prints a final paper-ready comparison from the combined dataframe.
    """
    if all_results.empty:
        print("No results to display.")
        return
        
    print("=" * 140)
    print("FINAL COMPARISON TABLE")
    print("=" * 140)
    print(f"{'Model':<25} | {'Accuracy':<15} | {'Precision':<15} | {'Recall':<15} | {'F1-Score':<15} | {'AUC-ROC':<15} | {'Hinge Loss':<15} | {'Log Loss':<15}")
    print("-" * 140)
    
    for _, row in all_results.iterrows():
        model = row['Model']
        acc = f"{row.get('accuracy_mean', 0):.3f}+/-{row.get('accuracy_std', 0):.3f}"
        prec = f"{row.get('precision_mean', 0):.3f}+/-{row.get('precision_std', 0):.3f}"
        rec = f"{row.get('recall_mean', 0):.3f}+/-{row.get('recall_std', 0):.3f}"
        f1 = f"{row.get('f1_mean', 0):.3f}+/-{row.get('f1_std', 0):.3f}"
        auc = f"{row.get('auc_roc_mean', 0):.3f}+/-{row.get('auc_roc_std', 0):.3f}"
        hl = f"{row.get('hinge_loss_mean', 0):.3f}+/-{row.get('hinge_loss_std', 0):.3f}"
        ll = f"{row.get('log_loss_mean', 0):.3f}+/-{row.get('log_loss_std', 0):.3f}"
        
        print(f"{model:<25} | {acc:<15} | {prec:<15} | {rec:<15} | {f1:<15} | {auc:<15} | {hl:<15} | {ll:<15}")
    print("=" * 140)

if __name__ == "__main__":
    df = load_all_results()
    print_comparison_table(df)
