"""
Visualization module to generate paper-quality plots for the project.
"""

import os
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from src.config import FIGURES_DIR

# Set style globally
plt.style.use('seaborn-v0_8-whitegrid')
plt.rcParams.update({
    'font.size': 12,
    'axes.labelsize': 14,
    'axes.titlesize': 16,
    'legend.fontsize': 12,
    'figure.dpi': 300,
})

# Color scheme
COLOR_CLASSICAL = '#1f77b4' # Blue
COLOR_QUANTUM = '#9467bd'   # Purple
COLOR_QUANTUM_NOISY = '#d62728' # Red for noisy

def _ensure_dir(path: str):
    os.makedirs(os.path.dirname(path), exist_ok=True)

def plot_accuracy_comparison(results_dict: dict, title: str, save_path: str):
    """Grouped bar chart comparing accuracy."""
    _ensure_dir(save_path)
    
    models = list(results_dict.keys())
    acc_means = [results_dict[m].get('accuracy_mean', 0) for m in models]
    acc_stds = [results_dict[m].get('accuracy_std', 0) for m in models]
    
    fig, ax = plt.subplots(figsize=(10, 6))
    
    colors = [COLOR_CLASSICAL if 'Classical' in m else COLOR_QUANTUM for m in models]
    
    bars = ax.bar(models, acc_means, yerr=acc_stds, capsize=5, color=colors, alpha=0.8)
    
    ax.set_ylabel('Accuracy')
    ax.set_title(title)
    ax.set_ylim([0, 1.05])
    plt.xticks(rotation=45, ha='right')
    
    plt.tight_layout()
    plt.savefig(save_path)
    plt.close()

def plot_noise_comparison(ideal_results: dict, noisy_results: dict, save_path: str):
    """Side-by-side bar chart showing accuracy drop under noise."""
    _ensure_dir(save_path)
    
    models = list(ideal_results.keys())
    
    ideal_means = [ideal_results[m].get('accuracy_mean', 0) for m in models]
    noisy_means = [noisy_results[m].get('accuracy_mean', 0) if m in noisy_results else 0 for m in models]
    
    ideal_stds = [ideal_results[m].get('accuracy_std', 0) for m in models]
    noisy_stds = [noisy_results[m].get('accuracy_std', 0) if m in noisy_results else 0 for m in models]
    
    x = np.arange(len(models))
    width = 0.35
    
    fig, ax = plt.subplots(figsize=(12, 6))
    rects1 = ax.bar(x - width/2, ideal_means, width, yerr=ideal_stds, capsize=5, label='Ideal', color=COLOR_QUANTUM, alpha=0.8)
    rects2 = ax.bar(x + width/2, noisy_means, width, yerr=noisy_stds, capsize=5, label='Noisy', color=COLOR_QUANTUM_NOISY, alpha=0.8)
    
    ax.set_ylabel('Accuracy')
    ax.set_title('Impact of Noise on Classifier Accuracy')
    ax.set_xticks(x)
    ax.set_xticklabels(models, rotation=45, ha='right')
    ax.legend()
    
    plt.tight_layout()
    plt.savefig(save_path)
    plt.close()

def plot_confusion_matrices(y_true_dict: dict, y_pred_dict: dict, save_path: str):
    """Grid of confusion matrices for all classifiers."""
    _ensure_dir(save_path)
    from sklearn.metrics import confusion_matrix
    
    models = list(y_true_dict.keys())
    n_models = len(models)
    
    # Calculate grid size
    cols = min(3, n_models)
    rows = (n_models + cols - 1) // cols
    
    fig, axes = plt.subplots(rows, cols, figsize=(cols*5, rows*4))
    axes = np.array(axes).flatten()
    
    for idx, model in enumerate(models):
        cm = confusion_matrix(y_true_dict[model], y_pred_dict[model])
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=axes[idx], cbar=False)
        axes[idx].set_title(model)
        axes[idx].set_xlabel('Predicted')
        axes[idx].set_ylabel('True')
        
    for idx in range(n_models, len(axes)):
        fig.delaxes(axes[idx])
        
    plt.tight_layout()
    plt.savefig(save_path)
    plt.close()

def plot_roc_curves(y_true_dict: dict, y_prob_dict: dict, save_path: str):
    """Overlaid ROC curves for all classifiers."""
    _ensure_dir(save_path)
    from sklearn.metrics import roc_curve, auc
    
    fig, ax = plt.subplots(figsize=(8, 8))
    
    for model in y_true_dict.keys():
        if model in y_prob_dict and y_prob_dict[model] is not None:
            fpr, tpr, _ = roc_curve(y_true_dict[model], y_prob_dict[model])
            roc_auc = auc(fpr, tpr)
            
            color = COLOR_CLASSICAL if 'Classical' in model else COLOR_QUANTUM
            # Vary line styles or alpha if there are many lines, but for now standard plot
            ax.plot(fpr, tpr, lw=2, label=f'{model} (AUC = {roc_auc:.3f})')
            
    ax.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')
    ax.set_xlim([0.0, 1.0])
    ax.set_ylim([0.0, 1.05])
    ax.set_xlabel('False Positive Rate')
    ax.set_ylabel('True Positive Rate')
    ax.set_title('Receiver Operating Characteristic')
    ax.legend(loc="lower right")
    
    plt.tight_layout()
    plt.savefig(save_path)
    plt.close()

def plot_metrics_radar(results_dict: dict, save_path: str):
    """Radar/spider chart comparing all metrics across classifiers."""
    _ensure_dir(save_path)
    
    metrics = ['accuracy_mean', 'precision_mean', 'recall_mean', 'f1_mean', 'auc_roc_mean']
    labels = ['Accuracy', 'Precision', 'Recall', 'F1-Score', 'AUC-ROC']
    
    angles = np.linspace(0, 2 * np.pi, len(metrics), endpoint=False).tolist()
    angles += angles[:1]
    
    fig, ax = plt.subplots(figsize=(8, 8), subplot_kw=dict(polar=True))
    
    for model, res in results_dict.items():
        values = [res.get(m, 0) for m in metrics]
        values += values[:1]
        
        ax.plot(angles, values, linewidth=2, label=model)
        ax.fill(angles, values, alpha=0.1)
        
    ax.set_theta_offset(np.pi / 2)
    ax.set_theta_direction(-1)
    ax.set_xticks(angles[:-1])
    ax.set_xticklabels(labels)
    
    ax.legend(loc='upper right', bbox_to_anchor=(1.3, 1.1))
    
    plt.tight_layout()
    plt.savefig(save_path)
    plt.close()

def plot_cv_boxplots(cv_scores_dict: dict, save_path: str):
    """Box plots of cross-validation score distributions."""
    _ensure_dir(save_path)
    
    models = list(cv_scores_dict.keys())
    data = [cv_scores_dict[m] for m in models]
    
    fig, ax = plt.subplots(figsize=(10, 6))
    sns.boxplot(data=data, ax=ax, palette="Set3")
    
    ax.set_xticklabels(models, rotation=45, ha='right')
    ax.set_ylabel('Cross Validation Accuracy')
    ax.set_title('CV Score Distributions')
    
    plt.tight_layout()
    plt.savefig(save_path)
    plt.close()
