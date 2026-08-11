"""
PCA reduction module for feature vectors.
"""

import numpy as np
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler, MinMaxScaler
from sklearn.decomposition import PCA

from src.config import FEATURES_DIR, FIGURES_DIR, N_PCA_COMPONENTS, RANDOM_STATE, SUBSAMPLE_SIZE, ensure_dirs

def reduce_features() -> None:
    """
    Loads extracted features, applies StandardScaler, PCA, and MinMaxScaler,
    and creates a balanced subsample for quantum algorithms.
    """
    ensure_dirs()
    
    features_path = FEATURES_DIR / "X_features.npy"
    labels_path = FEATURES_DIR / "y_labels.npy"
    
    try:
        X_features = np.load(features_path)
        y_labels = np.load(labels_path)
    except FileNotFoundError as e:
        print(f"Error loading features: {e}. Please run feature_extractor.py first.")
        return
        
    print(f"Loaded features with shape: {X_features.shape}")
    
    # Scale features
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X_features)
    
    # Apply PCA
    pca = PCA(n_components=N_PCA_COMPONENTS, random_state=RANDOM_STATE)
    X_pca = pca.fit_transform(X_scaled)
    
    # Scale for quantum gates to [0, pi]
    minmax_scaler = MinMaxScaler(feature_range=(0, np.pi))
    X_quantum = minmax_scaler.fit_transform(X_pca)
    
    # Report variance
    explained_variance = pca.explained_variance_ratio_
    cumulative_variance = np.cumsum(explained_variance)
    
    print("--- PCA Explained Variance ---")
    for i, (ev, cum_ev) in enumerate(zip(explained_variance, cumulative_variance)):
        print(f"PC{i+1}: {ev:.4f} (Cumulative: {cum_ev:.4f})")
        
    # Plot scree plot
    plt.figure(figsize=(8, 6))
    plt.plot(range(1, N_PCA_COMPONENTS + 1), cumulative_variance, marker='o', linestyle='-', color='b')
    plt.bar(range(1, N_PCA_COMPONENTS + 1), explained_variance, alpha=0.5, color='g', label='Individual Variance')
    plt.xlabel('Number of Components')
    plt.ylabel('Variance Explained')
    plt.title('PCA Scree Plot')
    plt.legend()
    plt.grid(True)
    
    plot_path = FIGURES_DIR / "pca_scree_plot.png"
    plt.savefig(plot_path)
    print(f"Saved PCA scree plot to {plot_path}")
    
    # Save PCA features
    pca_features_path = FEATURES_DIR / "X_pca.npy"
    np.save(pca_features_path, X_quantum)
    print(f"Saved PCA features to {pca_features_path}")
    
    # Subsampling
    # Target: SUBSAMPLE_SIZE / 2 for each class
    half_size = SUBSAMPLE_SIZE // 2
    
    normal_indices = np.where(y_labels == 0)[0]
    pneumonia_indices = np.where(y_labels == 1)[0]
    
    if len(normal_indices) < half_size or len(pneumonia_indices) < half_size:
        print("Warning: Not enough samples for balanced subsampling. Using all available samples.")
        np.random.seed(RANDOM_STATE)
        normal_sampled = np.random.choice(normal_indices, min(len(normal_indices), half_size), replace=False)
        pneumonia_sampled = np.random.choice(pneumonia_indices, min(len(pneumonia_indices), half_size), replace=False)
    else:
        np.random.seed(RANDOM_STATE)
        normal_sampled = np.random.choice(normal_indices, half_size, replace=False)
        pneumonia_sampled = np.random.choice(pneumonia_indices, half_size, replace=False)
        
    subsample_indices = np.concatenate([normal_sampled, pneumonia_sampled])
    
    X_subsample = X_quantum[subsample_indices]
    y_subsample = y_labels[subsample_indices]
    
    subsample_features_path = FEATURES_DIR / "X_pca_subsample.npy"
    subsample_labels_path = FEATURES_DIR / "y_labels_subsample.npy"
    
    np.save(subsample_features_path, X_subsample)
    np.save(subsample_labels_path, y_subsample)
    
    print(f"Saved balanced subsample (shape: {X_subsample.shape}) to {FEATURES_DIR}")

if __name__ == '__main__':
    reduce_features()
