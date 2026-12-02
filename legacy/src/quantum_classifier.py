"""
Quantum classifier module using QSVC for the Hybrid Quantum-Classical Chest
X-Ray Pneumonia Classifier.

Runs a nested evaluation on a balanced subsample: for each outer fold, ONE
bottleneck is fit on that fold's training data and reused across all four
feature maps, then QSVC is trained/evaluated per feature map on the resulting
8-D representation.

Includes CHECKPOINT SAVING after every feature map iteration so progress
survives device restarts.

Compatible with Qiskit 2.x and qiskit-machine-learning >= 0.8.
"""

import os
import sys
import time
import json
import logging

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

# Qiskit 2.x -- feature maps are now functions, not classes
from qiskit.circuit.library import z_feature_map, zz_feature_map, pauli_feature_map
from qiskit_machine_learning.kernels import FidelityQuantumKernel
from qiskit_machine_learning.algorithms import QSVC

# For noisy simulation
AER_AVAILABLE = False
try:
    from qiskit_aer.primitives import SamplerV2 as AerSampler
    from qiskit_machine_learning.state_fidelities import ComputeUncompute
    from src.noise_model import get_noise_model
    AER_AVAILABLE = True
except ImportError:
    pass

from src.config import FEATURES_DIR, RESULTS_DIR, BOTTLENECK_DIM, RANDOM_STATE, N_FOLDS
from src.evaluation import compute_metrics, format_results_table
from src.bottleneck import fit_bottleneck, transform_bottleneck
from src.sampling import make_balanced_subsample

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


def get_feature_maps(feature_dim: int) -> dict:
    """
    Returns the four quantum feature maps to be compared.

    Qiskit 2.x uses functions (z_feature_map, zz_feature_map, pauli_feature_map)
    instead of the deprecated classes (ZFeatureMap, ZZFeatureMap, PauliFeatureMap).
    """
    return {
        'ZFeatureMap': z_feature_map(feature_dimension=feature_dim, reps=2),
        'ZZFeatureMap': zz_feature_map(feature_dimension=feature_dim, reps=2, entanglement='linear'),
        'PauliFeatureMap_Z': pauli_feature_map(feature_dimension=feature_dim, reps=2, paulis=['Z'], entanglement='linear'),
        'PauliFeatureMap_ZX': pauli_feature_map(feature_dimension=feature_dim, reps=2, paulis=['Z', 'X'], entanglement='linear'),
    }


def _build_kernel(fmap, noisy: bool) -> FidelityQuantumKernel:
    """
    Creates a FidelityQuantumKernel for the given feature map.

    For ideal simulation:
        Uses default statevector-based fidelity (exact, no shot noise).

    For noisy simulation:
        AerSimulator(noise_model) -> Sampler -> ComputeUncompute -> FidelityQuantumKernel
    """
    if not noisy:
        return FidelityQuantumKernel(feature_map=fmap)

    if not AER_AVAILABLE:
        raise ImportError(
            "Noisy simulation requested but dependencies are missing! "
            "Install with: pip install qiskit-aer"
        )

    noise_model = get_noise_model()
    noisy_sampler = AerSampler(options={"backend_options": {"noise_model": noise_model}})
    fidelity = ComputeUncompute(sampler=noisy_sampler)
    return FidelityQuantumKernel(feature_map=fmap, fidelity=fidelity)


def run_quantum_classifiers(noisy: bool = False) -> dict:
    """
    Runs QSVC classifiers with 4 feature maps using nested 5-fold CV
    on a balanced subsample.

    Includes checkpoint saving after every feature map so progress survives
    device restarts. On resume, completed fold+map combinations are skipped.

    Args:
        noisy: whether to run under a depolarizing noise model.

    Returns:
        Dictionary mapping feature map name to its aggregated metrics.
    """
    mode = "NOISY" if noisy else "IDEAL"
    logger.info(f"Starting quantum classification in {mode} mode")

    os.makedirs(RESULTS_DIR, exist_ok=True)

    try:
        X_raw = np.load(FEATURES_DIR / 'X_features.npy')
        y = np.load(FEATURES_DIR / 'y_labels.npy')
        groups = np.load(FEATURES_DIR / 'patient_groups.npy', allow_pickle=True)
    except FileNotFoundError as e:
        logger.error(f"Error loading data: {e}")
        logger.error("Please run the CV pipeline (Notebook 01) first.")
        sys.exit(1)

    # Same seed/logic as classical_baseline.py -> identical samples
    X_sub_raw, y_sub, groups_sub = make_balanced_subsample(X_raw, y, groups)
    
    # For noisy simulation, use a smaller subsample (200) to keep runtime 
    # reasonable. The purpose of noisy mode is to measure accuracy DROP,
    # not absolute accuracy, so a smaller sample is fine.
    if noisy:
        np.random.seed(RANDOM_STATE)
        n_noisy = 200
        idx_0 = np.where(y_sub == 0)[0][:n_noisy // 2]
        idx_1 = np.where(y_sub == 1)[0][:n_noisy // 2]
        idx_noisy = np.concatenate([idx_0, idx_1])
        X_sub_raw = X_sub_raw[idx_noisy]
        y_sub = y_sub[idx_noisy]
        groups_sub = groups_sub[idx_noisy]
    
    logger.info(f"Loaded subsample: {X_sub_raw.shape[0]} samples")
    logger.info(f"Label balance: Normal={np.sum(y_sub==0)}, Pneumonia={np.sum(y_sub==1)}")

    feature_dim = BOTTLENECK_DIM
    feature_maps = get_feature_maps(feature_dim)
    sgkf = StratifiedGroupKFold(n_splits=N_FOLDS, shuffle=True, random_state=RANDOM_STATE)

    # --- Checkpoint: load existing progress if available ---
    suffix = 'noisy' if noisy else 'ideal'
    checkpoint_path = os.path.join(RESULTS_DIR, f'checkpoint_{suffix}.json')

    if os.path.exists(checkpoint_path):
        with open(checkpoint_path, 'r') as f:
            checkpoint = json.load(f)
        logger.info(f"Resumed from checkpoint: {len(checkpoint['completed'])} iterations already done")
    else:
        checkpoint = {
            'completed': [],
            'metrics_by_map': {name: [] for name in feature_maps},
            'fold_details': {name: [] for name in feature_maps},
            'fold_times': []
        }

    metrics_by_map = checkpoint['metrics_by_map']
    all_fold_details = checkpoint['fold_details']
    fold_times = checkpoint['fold_times']

    total_iterations = N_FOLDS * len(feature_maps)
    completed_iterations = len(checkpoint['completed'])

    for fold, (train_idx, test_idx) in enumerate(sgkf.split(X_sub_raw, y_sub, groups=groups_sub), 1):
        logger.info(f"\n{'='*60}")
        logger.info(f"Fold {fold}/{N_FOLDS} ({mode})")
        logger.info(f"{'='*60}")

        X_train_raw, X_test_raw = X_sub_raw[train_idx], X_sub_raw[test_idx]
        y_train, y_test = y_sub[train_idx], y_sub[test_idx]

        # Check if ALL feature maps for this fold are already done
        fold_keys = [f"fold{fold}_{name}" for name in feature_maps]
        if all(k in checkpoint['completed'] for k in fold_keys):
            logger.info(f"  Fold {fold} already completed (from checkpoint), skipping...")
            continue

        # ONE bottleneck per fold, reused across all 4 feature maps
        logger.info(f"  Training bottleneck (1024-D -> {BOTTLENECK_DIM}-D)...")
        bottleneck = fit_bottleneck(
            X_train_raw, y_train, bottleneck_dim=BOTTLENECK_DIM,
            seed=RANDOM_STATE + fold, verbose=True
        )
        X_train = transform_bottleneck(bottleneck, X_train_raw)
        X_test = transform_bottleneck(bottleneck, X_test_raw)

        for name, fmap in feature_maps.items():
            checkpoint_key = f"fold{fold}_{name}"

            # Skip if already done
            if checkpoint_key in checkpoint['completed']:
                logger.info(f"  [{name}] Fold {fold} already done (checkpoint), skipping...")
                continue

            iter_start = time.time()
            logger.info(f"  [{name}] Fold {fold}/{N_FOLDS}")

            # Fresh kernel per iteration
            kernel = _build_kernel(fmap, noisy)

            logger.info(f"    Precomputing quantum kernel matrices...")
            K_train = kernel.evaluate(x_vec=X_train)
            K_test = kernel.evaluate(x_vec=X_test, y_vec=X_train)

            from sklearn.svm import SVC
            from sklearn.model_selection import GridSearchCV

            base_svm = SVC(kernel='precomputed', class_weight='balanced', random_state=RANDOM_STATE)
            param_grid = {'C': [0.1, 1.0, 10.0, 100.0]}

            qsvc = GridSearchCV(base_svm, param_grid, cv=3, scoring='accuracy', n_jobs=-1)
            qsvc.fit(K_train, y_train)

            logger.info(f"    Best C for {name} fold {fold}: {qsvc.best_params_}")

            y_pred = qsvc.predict(K_test)

            # decision_function for AUC-ROC
            try:
                y_scores = qsvc.decision_function(K_test)
            except (AttributeError, NotImplementedError):
                y_scores = None

            fold_metrics = compute_metrics(y_test, y_pred, y_scores)
            metrics_by_map[name].append(fold_metrics)

            # Store per-fold predictions for confusion matrices & ROC curves
            all_fold_details[name].append({
                'fold': fold,
                'y_true': y_test.tolist(),
                'y_pred': y_pred.tolist(),
                'y_scores': y_scores.tolist() if y_scores is not None else None
            })

            # Timing & ETA
            iter_elapsed = time.time() - iter_start
            fold_times.append(iter_elapsed)
            completed_iterations += 1
            remaining = total_iterations - completed_iterations
            avg_time = np.mean(fold_times)
            eta_minutes = (remaining * avg_time) / 60

            logger.info(f"  [{name}] Fold {fold} done -- "
                       f"Acc: {fold_metrics['accuracy']:.4f} | "
                       f"F1: {fold_metrics['f1']:.4f} | "
                       f"Time: {iter_elapsed:.1f}s | "
                       f"ETA: {eta_minutes:.1f} min remaining")

            # --- Save checkpoint after EVERY iteration ---
            checkpoint['completed'].append(checkpoint_key)
            checkpoint['metrics_by_map'] = metrics_by_map
            checkpoint['fold_details'] = all_fold_details
            checkpoint['fold_times'] = fold_times
            with open(checkpoint_path, 'w') as f:
                json.dump(checkpoint, f)
            logger.info(f"    Checkpoint saved ({completed_iterations}/{total_iterations})")

    # Aggregate metrics across folds
    all_results = {}
    for name, metrics_list in metrics_by_map.items():
        aggregated = {}
        for key in metrics_list[0].keys():
            values = [m[key] for m in metrics_list]
            valid_values = [v for v in values if not np.isnan(v)]
            if valid_values:
                aggregated[f"{key}_mean"] = np.mean(valid_values)
                aggregated[f"{key}_std"] = np.std(valid_values)
            else:
                aggregated[f"{key}_mean"] = float('nan')
                aggregated[f"{key}_std"] = float('nan')

        # Store raw fold accuracies for box plots
        aggregated['cv_scores'] = [m['accuracy'] for m in metrics_list]
        all_results[name] = aggregated

        logger.info(f"\n  {name} Summary: "
                    f"Acc={aggregated['accuracy_mean']:.4f}+/-{aggregated['accuracy_std']:.4f} | "
                    f"F1={aggregated['f1_mean']:.4f}+/-{aggregated['f1_std']:.4f}")

    # Print final comparison table
    logger.info(f"\n{'='*60}")
    logger.info(f"FINAL RESULTS ({mode})")
    logger.info(f"{'='*60}")
    format_results_table(all_results)

    # Save aggregated results to CSV
    df_results = []
    for model, metrics in all_results.items():
        row = {'Model': model}
        row.update({k: v for k, v in metrics.items() if k != 'cv_scores'})
        df_results.append(row)

    df = pd.DataFrame(df_results)
    save_path = os.path.join(RESULTS_DIR, f'quantum_results_{suffix}.csv')
    df.to_csv(save_path, index=False)
    logger.info(f"Saved quantum results to {save_path}")

    # Save per-fold predictions (for confusion matrices, ROC curves)
    predictions_path = os.path.join(RESULTS_DIR, f'quantum_predictions_{suffix}.json')
    with open(predictions_path, 'w') as f:
        json.dump(all_fold_details, f)
    logger.info(f"Saved per-fold predictions to {predictions_path}")

    # Clean up checkpoint file (run completed successfully)
    if os.path.exists(checkpoint_path):
        os.remove(checkpoint_path)
        logger.info("Checkpoint file removed (run completed)")

    total_time = sum(fold_times)
    logger.info(f"Total runtime: {total_time/60:.1f} minutes")

    return all_results


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description='Run QSVC quantum classifiers')
    parser.add_argument('--noisy', action='store_true', help='Use depolarizing noise model')
    args = parser.parse_args()

    run_quantum_classifiers(noisy=args.noisy)
