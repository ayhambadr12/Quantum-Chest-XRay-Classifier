"""
Evaluation module containing functions to compute metrics, format tables, and save results.
"""

import os
import pandas as pd
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score
from src.config import RESULTS_DIR

def compute_metrics(y_true, y_pred, y_prob=None) -> dict:
    """
    Computes classification metrics.
    
    Args:
        y_true: True labels
        y_pred: Predicted labels
        y_prob: Predicted probabilities for ROC-AUC (optional)
        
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
    else:
        # Fallback if probability is not available
        metrics['auc_roc'] = float('nan')
        
    return metrics

def format_results_table(results_dict: dict):
    """
    Prints a nicely formatted comparison table for the given results.
    
    Args:
        results_dict: Dictionary mapping model names to metrics dictionaries (with mean and std).
    """
    print("-" * 110)
    print(f"{'Model':<25} | {'Accuracy':<15} | {'Precision':<15} | {'Recall':<15} | {'F1-Score':<15} | {'AUC-ROC':<15}")
    print("-" * 110)
    
    for model, metrics in results_dict.items():
        acc = f"{metrics.get('accuracy_mean', 0):.3f}+/-{metrics.get('accuracy_std', 0):.3f}"
        prec = f"{metrics.get('precision_mean', 0):.3f}+/-{metrics.get('precision_std', 0):.3f}"
        rec = f"{metrics.get('recall_mean', 0):.3f}+/-{metrics.get('recall_std', 0):.3f}"
        f1 = f"{metrics.get('f1_mean', 0):.3f}+/-{metrics.get('f1_std', 0):.3f}"
        auc = f"{metrics.get('auc_roc_mean', 0):.3f}+/-{metrics.get('auc_roc_std', 0):.3f}"
        
        print(f"{model:<25} | {acc:<15} | {prec:<15} | {rec:<15} | {f1:<15} | {auc:<15}")
    print("-" * 110)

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
        
    print("=" * 110)
    print("FINAL COMPARISON TABLE")
    print("=" * 110)
    print(f"{'Model':<25} | {'Accuracy':<15} | {'Precision':<15} | {'Recall':<15} | {'F1-Score':<15} | {'AUC-ROC':<15}")
    print("-" * 110)
    
    for _, row in all_results.iterrows():
        model = row['Model']
        acc = f"{row.get('accuracy_mean', 0):.3f}+/-{row.get('accuracy_std', 0):.3f}"
        prec = f"{row.get('precision_mean', 0):.3f}+/-{row.get('precision_std', 0):.3f}"
        rec = f"{row.get('recall_mean', 0):.3f}+/-{row.get('recall_std', 0):.3f}"
        f1 = f"{row.get('f1_mean', 0):.3f}+/-{row.get('f1_std', 0):.3f}"
        auc = f"{row.get('auc_roc_mean', 0):.3f}+/-{row.get('auc_roc_std', 0):.3f}"
        
        print(f"{model:<25} | {acc:<15} | {prec:<15} | {rec:<15} | {f1:<15} | {auc:<15}")
    print("=" * 110)

if __name__ == "__main__":
    df = load_all_results()
    print_comparison_table(df)
