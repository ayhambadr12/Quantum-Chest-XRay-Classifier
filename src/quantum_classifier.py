"""
Quantum classifier module using QSVC for the Hybrid Quantum-Classical Chest
X-Ray Pneumonia Classifier.

Runs a LEAKAGE-FREE nested evaluation on a balanced patient-grouped
subsample: for each outer fold, ONE bottleneck is fit on that fold's
training data and reused across all four feature maps (so differences
between feature maps aren't confounded by re-randomized bottleneck
training), then QSVC is trained/evaluated per feature map on the resulting
8-D representation.
"""

import os
import sys
import logging

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

from qiskit.circuit.library import ZFeatureMap, ZZFeatureMap, PauliFeatureMap
from qiskit_machine_learning.kernels import FidelityQuantumKernel
from qiskit_machine_learning.algorithms import QSVC

try:
    from qiskit_aer.primitives import Sampler as AerSampler
    from src.noise_model import get_noise_model
    _NOISE_AVAILABLE = True
except ImportError:
    _NOISE_AVAILABLE = False

from src.config import FEATURES_DIR, RESULTS_DIR, BOTTLENECK_DIM, RANDOM_STATE, N_FOLDS
from src.evaluation import compute_metrics, format_results_table
from src.bottleneck import fit_bottleneck, transform_bottleneck
from src.sampling import make_balanced_subsample

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


def get_feature_maps(feature_dim: int):
    """Returns the four specified feature maps."""
    return {
        'ZFeatureMap': ZFeatureMap(feature_dimension=feature_dim, reps=2),
        'ZZFeatureMap': ZZFeatureMap(feature_dimension=feature_dim, reps=2, entanglement='linear'),
        'PauliFeatureMap_Z': PauliFeatureMap(feature_dimension=feature_dim, reps=2, paulis=['Z'], entanglement='linear'),
        'PauliFeatureMap_ZX': PauliFeatureMap(feature_dimension=feature_dim, reps=2, paulis=['Z', 'X'], entanglement='linear'),
    }


def _build_kernel(fmap, noisy: bool):
    """Builds a FidelityQuantumKernel, wired to an actual noisy sampler
    when noisy=True. Previously `noisy` only changed the output filename
    and silently ran the ideal kernel either way -- fixed here."""
    if not noisy:
        return FidelityQuantumKernel(feature_map=fmap)

    if not _NOISE_AVAILABLE:
        raise ImportError(
            "Noisy simulation requested but qiskit_aer / src.noise_model "
            "could not be imported. Install qiskit-aer and ensure "
            "src/noise_model.py defines get_noise_model()."
        )

    noise_model = get_noise_model()
    # NOTE: confirm this constructor signature against your installed
    # qiskit-machine-learning / qiskit-aer versions -- sampler wiring for
    # FidelityQuantumKernel has changed across releases.
    sampler = AerSampler(backend_options={"noise_model": noise_model})
    return FidelityQuantumKernel(feature_map=fmap, sampler=sampler)


def run_quantum_classifiers(noisy: bool = False) -> dict:
    """
    Runs QSVC classifiers with 4 feature maps using nested, leakage-free,
    patient-grouped 5-fold CV on a balanced subsample.

    Args:
        noisy: whether to run under a depolarizing noise model.

    Returns:
        Dictionary mapping feature map name to its aggregated metrics.
    """
    os.makedirs(RESULTS_DIR, exist_ok=True)

    try:
        X_raw = np.load(FEATURES_DIR / 'X_features.npy')
        y = np.load(FEATURES_DIR / 'y_labels.npy')
        groups = np.load(FEATURES_DIR / 'patient_groups.npy', allow_pickle=True)
    except FileNotFoundError as e:
        logger.error(f"Error loading data: {e}")
        sys.exit(1)

    # Same seed/logic as classical_baseline.py's subsample -> identical 500
    # samples, so classical-vs-quantum is compared on the exact same data.
    X_sub_raw, y_sub, groups_sub = make_balanced_subsample(X_raw, y, groups)

    feature_dim = BOTTLENECK_DIM
    feature_maps = get_feature_maps(feature_dim)
    sgkf = StratifiedGroupKFold(n_splits=N_FOLDS, shuffle=True, random_state=RANDOM_STATE)

    metrics_by_map = {name: [] for name in feature_maps}

    for fold, (train_idx, test_idx) in enumerate(sgkf.split(X_sub_raw, y_sub, groups_sub), 1):
        logger.info(f"=== Fold {fold}/{N_FOLDS} ===")
        X_train_raw, X_test_raw = X_sub_raw[train_idx], X_sub_raw[test_idx]
        y_train, y_test = y_sub[train_idx], y_sub[test_idx]

        # ONE bottleneck per fold, reused across all 4 feature maps below,
        # so feature-map comparisons aren't confounded by re-randomized
        # bottleneck training on every inner iteration.
        bottleneck = fit_bottleneck(
            X_train_raw, y_train, bottleneck_dim=BOTTLENECK_DIM, seed=RANDOM_STATE + fold
        )
        X_train = transform_bottleneck(bottleneck, X_train_raw)
        X_test = transform_bottleneck(bottleneck, X_test_raw)

        for name, fmap in feature_maps.items():
            logger.info(f"  Feature Map: {name}")

            kernel = _build_kernel(fmap, noisy)
            qsvc = QSVC(quantum_kernel=kernel)
            qsvc.fit(X_train, y_train)

            y_pred = qsvc.predict(X_test)
            try:
                y_prob = qsvc.predict_proba(X_test)[:, 1]
            except (AttributeError, NotImplementedError):
                y_prob = None

            fold_metrics = compute_metrics(y_test, y_pred, y_prob)
            metrics_by_map[name].append(fold_metrics)

    all_results = {}
    for name, metrics_list in metrics_by_map.items():
        aggregated = {}
        for key in metrics_list[0].keys():
            values = [m[key] for m in metrics_list]
            aggregated[f"{key}_mean"] = np.mean(values)
            aggregated[f"{key}_std"] = np.std(values)
        all_results[name] = aggregated

    format_results_table(all_results)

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