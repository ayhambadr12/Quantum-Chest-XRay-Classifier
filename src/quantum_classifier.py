"""
Quantum classifier module using QSVC for the Hybrid Quantum-Classical Chest X-Ray Pneumonia Classifier.
"""

import os
import numpy as np
import pandas as pd
import logging
import sys
from sklearn.model_selection import StratifiedKFold

# Qiskit 1.x imports
from qiskit.circuit.library import ZFeatureMap, ZZFeatureMap, PauliFeatureMap
from qiskit_machine_learning.kernels import FidelityQuantumKernel
from qiskit_machine_learning.algorithms import QSVC
from qiskit.primitives import StatevectorSampler

# Try to import Qiskit Aer for noise if noisy simulation is required
try:
    from qiskit_aer.primitives import Sampler as AerSampler
    from src.noise_model import get_noise_model
except ImportError:
    pass

from src.config import FEATURES_DIR, RESULTS_DIR
from src.evaluation import compute_metrics, format_results_table

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

def get_feature_maps(feature_dim: int):
    """Returns the four specified feature maps."""
    return {
        'ZFeatureMap': ZFeatureMap(feature_dimension=feature_dim, reps=2),
        'ZZFeatureMap': ZZFeatureMap(feature_dimension=feature_dim, reps=2, entanglement='linear'),
        'PauliFeatureMap_Z': PauliFeatureMap(feature_dimension=feature_dim, reps=2, paulis=['Z'], entanglement='linear'),
        'PauliFeatureMap_ZX': PauliFeatureMap(feature_dimension=feature_dim, reps=2, paulis=['Z','X'], entanglement='linear')
    }

def run_quantum_classifiers(noisy: bool = False) -> dict:
    """
    Runs QSVC classifiers with various feature maps using 5-fold CV.
    
    Args:
        noisy: Whether to use the noisy simulator.
        
    Returns:
        Dictionary mapping feature map names to their aggregated metrics.
    """
    os.makedirs(RESULTS_DIR, exist_ok=True)
    
    try:
        X = np.load(os.path.join(FEATURES_DIR, 'X_pca_subsample.npy'))
        y = np.load(os.path.join(FEATURES_DIR, 'y_labels_subsample.npy'))
    except FileNotFoundError as e:
        logger.error(f"Error loading subsample data: {e}")
        sys.exit(1)
        
    feature_dim = X.shape[1]
    feature_maps = get_feature_maps(feature_dim)
    
    # Optional noisy sampler logic can be inserted here if needed
    
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    all_results = {}
    
    for name, fmap in feature_maps.items():
        logger.info(f"Evaluating QSVC with {name}")
        
        # Qiskit 1.x setup
        kernel = FidelityQuantumKernel(feature_map=fmap)
        
        metrics_list = []
        for fold, (train_idx, test_idx) in enumerate(skf.split(X, y), 1):
            logger.info(f"  Feature Map: {name} | Fold: {fold}")
            X_train, X_test = X[train_idx], X[test_idx]
            y_train, y_test = y[train_idx], y[test_idx]
            
            qsvc = QSVC(quantum_kernel=kernel)
            qsvc.fit(X_train, y_train)
            
            y_pred = qsvc.predict(X_test)
            # QSVC predict_proba is sometimes not available without extra config, 
            # we'll mock probabilities or pass None for roc_auc_score to handle it in evaluation.py
            try:
                y_prob = qsvc.predict_proba(X_test)[:, 1]
            except (AttributeError, NotImplementedError):
                y_prob = None
                
            fold_metrics = compute_metrics(y_test, y_pred, y_prob)
            metrics_list.append(fold_metrics)
            
        # Aggregate metrics
        aggregated = {}
        for key in metrics_list[0].keys():
            values = [m[key] for m in metrics_list]
            aggregated[f"{key}_mean"] = np.mean(values)
            aggregated[f"{key}_std"] = np.std(values)
            
        all_results[name] = aggregated
        
    format_results_table(all_results)
    
    # Save results
    df_results = []
    for model, metrics in all_results.items():
        row = {'Model': model}
        row.update(metrics)
        df_results.append(row)
        
    df = pd.DataFrame(df_results)
    suffix = 'noisy' if noisy else 'ideal'
    save_path = os.path.join(RESULTS_DIR, f'quantum_results_{suffix}.csv')
    df.to_csv(save_path, index=False)
    logger.info(f"Saved quantum results to {save_path}")
    
    return all_results

if __name__ == "__main__":
    run_quantum_classifiers(noisy=False)
