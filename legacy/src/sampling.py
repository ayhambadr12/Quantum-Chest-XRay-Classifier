"""
Shared sampling utilities. Kept separate so that both classical_baseline.py
and quantum_classifier.py draw the SAME balanced subsample (same seed, same
selection logic) without needing to pass files between them -- deterministic
by construction rather than by convention.
"""

import numpy as np

from src.config import RANDOM_STATE, SUBSAMPLE_SIZE


def make_balanced_subsample(
    X: np.ndarray,
    y: np.ndarray,
    groups: np.ndarray,
    size: int = SUBSAMPLE_SIZE,
    seed: int = RANDOM_STATE,
):
    """
    Draws a class-balanced subsample from RAW (pre-bottleneck) features.

    Args:
        X: raw feature matrix (e.g. 1024-D CheXNet features)
        y: labels (0/1)
        groups: patient-group ids, same length/order as X and y
        size: total subsample size (split evenly between classes)
        seed: fixed seed -- must match across all callers for the subsample
              to be reproducible/identical between classical and quantum runs

    Returns:
        (X_sub, y_sub, groups_sub)
    """
    rng = np.random.RandomState(seed)
    normal_idx = np.where(y == 0)[0]
    pneumonia_idx = np.where(y == 1)[0]

    sub_normal = rng.choice(normal_idx, size // 2, replace=False)
    sub_pneumonia = rng.choice(pneumonia_idx, size // 2, replace=False)
    sub_idx = np.hstack([sub_normal, sub_pneumonia])
    rng.shuffle(sub_idx)

    groups = np.asarray(groups)
    return X[sub_idx], y[sub_idx], groups[sub_idx]