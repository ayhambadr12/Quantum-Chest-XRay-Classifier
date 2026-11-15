"""
Phase 7: Generate all paper-quality visualization plots.
Run this script to produce all figures at once.
"""

import os
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use('Agg')  # Non-interactive backend
import seaborn as sns
from sklearn.metrics import confusion_matrix, roc_curve, auc

from src.config import RESULTS_DIR, FIGURES_DIR

os.makedirs(FIGURES_DIR, exist_ok=True)

# --- Load all results ---
classical_df = pd.read_csv(RESULTS_DIR / 'classical_results.csv')
ideal_df = pd.read_csv(RESULTS_DIR / 'quantum_results_ideal.csv')
noisy_df = pd.read_csv(RESULTS_DIR / 'quantum_results_noisy.csv')

with open(RESULTS_DIR / 'quantum_predictions_ideal.json', 'r') as f:
    ideal_preds = json.load(f)
with open(RESULTS_DIR / 'quantum_predictions_noisy.json', 'r') as f:
    noisy_preds = json.load(f)

# --- Style setup ---
plt.style.use('seaborn-v0_8-whitegrid')
plt.rcParams.update({
    'font.size': 12,
    'axes.labelsize': 14,
    'axes.titlesize': 16,
    'legend.fontsize': 11,
    'figure.dpi': 300,
    'font.family': 'sans-serif',
})

# Color palette
COLORS = {
    'Classical_Full': '#1a5276',
    'Classical_Subsample': '#2e86c1',
    'ZFeatureMap': '#7d3c98',
    'ZZFeatureMap': '#6c3483',
    'PauliFeatureMap_Z': '#a569bd',
    'PauliFeatureMap_ZX': '#c39bd3',
}
NOISY_COLOR = '#e74c3c'
IDEAL_COLOR = '#2ecc71'

print("=" * 60)
print("PHASE 7: Generating Paper-Quality Visualizations")
print("=" * 60)

# ================================================================
# PLOT 1: Accuracy Comparison Bar Chart (All Models)
# ================================================================
print("\n[1/7] Accuracy Comparison Bar Chart...")

fig, ax = plt.subplots(figsize=(12, 6))

all_models = []
all_acc_means = []
all_acc_stds = []
all_colors = []

for _, row in classical_df.iterrows():
    name = row['Model']
    all_models.append(name.replace('_', '\n'))
    all_acc_means.append(row['accuracy_mean'])
    all_acc_stds.append(row['accuracy_std'])
    all_colors.append(COLORS.get(name, '#2e86c1'))

for _, row in ideal_df.iterrows():
    name = row['Model']
    all_models.append(name.replace('_', '\n'))
    all_acc_means.append(row['accuracy_mean'])
    all_acc_stds.append(row['accuracy_std'])
    all_colors.append(COLORS.get(name, '#7d3c98'))

x = np.arange(len(all_models))
bars = ax.bar(x, all_acc_means, yerr=all_acc_stds, capsize=5,
              color=all_colors, alpha=0.85, edgecolor='white', linewidth=1.5)

# Add value labels on bars
for bar, val in zip(bars, all_acc_means):
    ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
            f'{val:.1%}', ha='center', va='bottom', fontweight='bold', fontsize=10)

ax.set_ylabel('Accuracy')
ax.set_title('Classification Accuracy: Classical vs Quantum (Ideal)', fontweight='bold')
ax.set_xticks(x)
ax.set_xticklabels(all_models, fontsize=10)
ax.set_ylim([0.75, 1.02])
ax.axhline(y=0.5, color='gray', linestyle='--', alpha=0.3, label='Random baseline')

plt.tight_layout()
save_path = FIGURES_DIR / 'accuracy_comparison.png'
plt.savefig(save_path, bbox_inches='tight')
plt.close()
print(f"  Saved: {save_path}")

# ================================================================
# PLOT 2: Ideal vs Noisy Comparison
# ================================================================
print("[2/7] Ideal vs Noisy Comparison...")

fig, ax = plt.subplots(figsize=(10, 6))

quantum_models = list(ideal_df['Model'])
ideal_means = list(ideal_df['accuracy_mean'])
ideal_stds = list(ideal_df['accuracy_std'])
noisy_means = list(noisy_df['accuracy_mean'])
noisy_stds = list(noisy_df['accuracy_std'])

x = np.arange(len(quantum_models))
width = 0.35

bars1 = ax.bar(x - width/2, ideal_means, width, yerr=ideal_stds, capsize=5,
               label='Ideal Simulation', color=IDEAL_COLOR, alpha=0.85, edgecolor='white')
bars2 = ax.bar(x + width/2, noisy_means, width, yerr=noisy_stds, capsize=5,
               label='Noisy Simulation', color=NOISY_COLOR, alpha=0.85, edgecolor='white')

# Add value labels
for bar, val in zip(bars1, ideal_means):
    ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
            f'{val:.1%}', ha='center', va='bottom', fontsize=9, fontweight='bold')
for bar, val in zip(bars2, noisy_means):
    ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
            f'{val:.1%}', ha='center', va='bottom', fontsize=9, fontweight='bold')

# Add drop annotations
for i, (ideal, noisy) in enumerate(zip(ideal_means, noisy_means)):
    drop = ideal - noisy
    ax.annotate(f'↓{drop:.1%}', xy=(i + width/2, noisy - 0.02),
                fontsize=9, color=NOISY_COLOR, ha='center', fontweight='bold')

ax.set_ylabel('Accuracy')
ax.set_title('Impact of Depolarizing Noise on Quantum Classifiers\n(1% single-qubit, 2% two-qubit error)',
             fontweight='bold')
ax.set_xticks(x)
ax.set_xticklabels([m.replace('_', '\n') for m in quantum_models], fontsize=10)
ax.set_ylim([0.55, 1.05])
ax.legend(loc='upper right')

plt.tight_layout()
save_path = FIGURES_DIR / 'noise_comparison.png'
plt.savefig(save_path, bbox_inches='tight')
plt.close()
print(f"  Saved: {save_path}")

# ================================================================
# PLOT 3: ROC Curves (Ideal Quantum)
# ================================================================
print("[3/7] ROC Curves...")

fig, ax = plt.subplots(figsize=(8, 8))

roc_colors = ['#7d3c98', '#6c3483', '#a569bd', '#c39bd3']
for idx, (name, folds) in enumerate(ideal_preds.items()):
    # Concatenate all folds
    all_y_true = []
    all_y_scores = []
    for fold_data in folds:
        all_y_true.extend(fold_data['y_true'])
        if fold_data['y_scores'] is not None:
            all_y_scores.extend(fold_data['y_scores'])

    if all_y_scores:
        fpr, tpr, _ = roc_curve(all_y_true, all_y_scores)
        roc_auc = auc(fpr, tpr)
        ax.plot(fpr, tpr, lw=2.5, color=roc_colors[idx],
                label=f'{name} (AUC = {roc_auc:.3f})')

ax.plot([0, 1], [0, 1], color='gray', lw=2, linestyle='--', alpha=0.5, label='Random (AUC = 0.500)')
ax.set_xlim([0.0, 1.0])
ax.set_ylim([0.0, 1.05])
ax.set_xlabel('False Positive Rate')
ax.set_ylabel('True Positive Rate')
ax.set_title('ROC Curves — Quantum Classifiers (Ideal)', fontweight='bold')
ax.legend(loc='lower right', framealpha=0.9)
ax.set_aspect('equal')

plt.tight_layout()
save_path = FIGURES_DIR / 'roc_curves_ideal.png'
plt.savefig(save_path, bbox_inches='tight')
plt.close()
print(f"  Saved: {save_path}")

# ================================================================
# PLOT 4: Confusion Matrices (Ideal Quantum)
# ================================================================
print("[4/7] Confusion Matrices...")

fig, axes = plt.subplots(1, 4, figsize=(20, 5))

for idx, (name, folds) in enumerate(ideal_preds.items()):
    all_y_true = []
    all_y_pred = []
    for fold_data in folds:
        all_y_true.extend(fold_data['y_true'])
        all_y_pred.extend(fold_data['y_pred'])

    cm = confusion_matrix(all_y_true, all_y_pred)
    sns.heatmap(cm, annot=True, fmt='d', cmap='Purples', ax=axes[idx],
                cbar=False, square=True,
                xticklabels=['Normal', 'Pneumonia'],
                yticklabels=['Normal', 'Pneumonia'],
                annot_kws={'size': 16, 'fontweight': 'bold'})
    axes[idx].set_title(name.replace('_', ' '), fontweight='bold', fontsize=12)
    axes[idx].set_xlabel('Predicted')
    axes[idx].set_ylabel('True' if idx == 0 else '')

plt.suptitle('Confusion Matrices — Quantum Classifiers (Ideal)', fontweight='bold', fontsize=16, y=1.02)
plt.tight_layout()
save_path = FIGURES_DIR / 'confusion_matrices_ideal.png'
plt.savefig(save_path, bbox_inches='tight')
plt.close()
print(f"  Saved: {save_path}")

# ================================================================
# PLOT 5: Radar Chart (All Metrics)
# ================================================================
print("[5/7] Radar Chart...")

metrics_keys = ['accuracy_mean', 'precision_mean', 'recall_mean', 'f1_mean', 'auc_roc_mean']
labels = ['Accuracy', 'Precision', 'Recall', 'F1-Score', 'AUC-ROC']
angles = np.linspace(0, 2 * np.pi, len(labels), endpoint=False).tolist()
angles += angles[:1]

fig, ax = plt.subplots(figsize=(8, 8), subplot_kw=dict(polar=True))

# Classical subsample
row = classical_df[classical_df['Model'] == 'Classical_Subsample'].iloc[0]
values = [row[k] for k in metrics_keys] + [row[metrics_keys[0]]]
ax.plot(angles, values, linewidth=2.5, label='Classical SVM', color='#2e86c1')
ax.fill(angles, values, alpha=0.1, color='#2e86c1')

# Quantum models
radar_colors = ['#7d3c98', '#6c3483', '#a569bd', '#c39bd3']
for idx, (_, row) in enumerate(ideal_df.iterrows()):
    values = [row[k] for k in metrics_keys] + [row[metrics_keys[0]]]
    ax.plot(angles, values, linewidth=2, label=row['Model'], color=radar_colors[idx])
    ax.fill(angles, values, alpha=0.05, color=radar_colors[idx])

ax.set_theta_offset(np.pi / 2)
ax.set_theta_direction(-1)
ax.set_xticks(angles[:-1])
ax.set_xticklabels(labels, fontsize=12)
ax.set_ylim([0.8, 1.0])
ax.set_title('Performance Metrics Comparison\nClassical vs Quantum (Ideal)', fontweight='bold', pad=20)
ax.legend(loc='upper right', bbox_to_anchor=(1.35, 1.1), fontsize=10)

plt.tight_layout()
save_path = FIGURES_DIR / 'metrics_radar.png'
plt.savefig(save_path, bbox_inches='tight')
plt.close()
print(f"  Saved: {save_path}")

# ================================================================
# PLOT 6: Multi-Metric Bar Chart
# ================================================================
print("[6/7] Multi-Metric Comparison...")

fig, axes = plt.subplots(1, 4, figsize=(20, 5), sharey=True)

metric_pairs = [
    ('accuracy_mean', 'accuracy_std', 'Accuracy'),
    ('f1_mean', 'f1_std', 'F1-Score'),
    ('auc_roc_mean', 'auc_roc_std', 'AUC-ROC'),
    ('precision_mean', 'precision_std', 'Precision'),
]

# Combine classical subsample + quantum ideal
combined_df = pd.concat([
    classical_df[classical_df['Model'] == 'Classical_Subsample'],
    ideal_df
], ignore_index=True)

bar_colors = ['#2e86c1', '#7d3c98', '#6c3483', '#a569bd', '#c39bd3']

for ax, (mean_col, std_col, title) in zip(axes, metric_pairs):
    models = [m.replace('_', '\n') for m in combined_df['Model']]
    means = combined_df[mean_col].values
    stds = combined_df[std_col].values

    bars = ax.bar(range(len(models)), means, yerr=stds, capsize=4,
                  color=bar_colors, alpha=0.85, edgecolor='white')
    ax.set_title(title, fontweight='bold')
    ax.set_xticks(range(len(models)))
    ax.set_xticklabels(models, fontsize=8, rotation=45, ha='right')
    ax.set_ylim([0.85, 1.0])

    for bar, val in zip(bars, means):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.005,
                f'{val:.3f}', ha='center', va='bottom', fontsize=8)

plt.suptitle('Detailed Metrics: Classical Subsample vs Quantum (Ideal)', fontweight='bold', fontsize=14)
plt.tight_layout()
save_path = FIGURES_DIR / 'metrics_comparison.png'
plt.savefig(save_path, bbox_inches='tight')
plt.close()
print(f"  Saved: {save_path}")

# ================================================================
# PLOT 7: Summary Table as Figure
# ================================================================
print("[7/7] Summary Table Figure...")

fig, ax = plt.subplots(figsize=(14, 5))
ax.axis('off')

# Build table data
table_data = []
headers = ['Model', 'Accuracy', 'Precision', 'Recall', 'F1-Score', 'AUC-ROC']

for _, row in classical_df.iterrows():
    table_data.append([
        row['Model'],
        f"{row['accuracy_mean']:.3f} ± {row['accuracy_std']:.3f}",
        f"{row['precision_mean']:.3f} ± {row['precision_std']:.3f}",
        f"{row['recall_mean']:.3f} ± {row['recall_std']:.3f}",
        f"{row['f1_mean']:.3f} ± {row['f1_std']:.3f}",
        f"{row['auc_roc_mean']:.3f} ± {row['auc_roc_std']:.3f}",
    ])

for _, row in ideal_df.iterrows():
    table_data.append([
        row['Model'] + ' (Ideal)',
        f"{row['accuracy_mean']:.3f} ± {row['accuracy_std']:.3f}",
        f"{row['precision_mean']:.3f} ± {row['precision_std']:.3f}",
        f"{row['recall_mean']:.3f} ± {row['recall_std']:.3f}",
        f"{row['f1_mean']:.3f} ± {row['f1_std']:.3f}",
        f"{row['auc_roc_mean']:.3f} ± {row['auc_roc_std']:.3f}",
    ])

for _, row in noisy_df.iterrows():
    table_data.append([
        row['Model'] + ' (Noisy)',
        f"{row['accuracy_mean']:.3f} ± {row['accuracy_std']:.3f}",
        f"{row['precision_mean']:.3f} ± {row['precision_std']:.3f}",
        f"{row['recall_mean']:.3f} ± {row['recall_std']:.3f}",
        f"{row['f1_mean']:.3f} ± {row['f1_std']:.3f}",
        f"{row['auc_roc_mean']:.3f} ± {row['auc_roc_std']:.3f}",
    ])

table = ax.table(cellText=table_data, colLabels=headers, loc='center',
                 cellLoc='center', colColours=['#d5d8dc'] * len(headers))

table.auto_set_font_size(False)
table.set_fontsize(9)
table.scale(1, 1.5)

# Color the model column
for i in range(len(table_data)):
    cell = table[i + 1, 0]
    if 'Classical' in table_data[i][0]:
        cell.set_facecolor('#d6eaf8')
    elif 'Noisy' in table_data[i][0]:
        cell.set_facecolor('#fadbd8')
    else:
        cell.set_facecolor('#e8daef')

ax.set_title('Complete Results Summary', fontweight='bold', fontsize=16, pad=20)

plt.tight_layout()
save_path = FIGURES_DIR / 'results_summary_table.png'
plt.savefig(save_path, bbox_inches='tight')
plt.close()
print(f"  Saved: {save_path}")

# ================================================================
print("\n" + "=" * 60)
print("ALL PLOTS GENERATED SUCCESSFULLY!")
print(f"Location: {FIGURES_DIR}")
print("=" * 60)
