"""
Patient-Disjoint Splitting Utilities for Hybrid Quantum-Classical Pipeline.

Guarantees ZERO patient-level leakage across pools:
- Pool A (~2000-3800 images): Trains ONLY the supervised neural bottleneck (PyTorch).
- Pool B (800 images, 800 distinct patients, balanced): Fits Quantum & Classical SVM and Platt calibrator.
  The bottleneck has NEVER seen any images or labels from these patients.
- Pool C / Test (400 images, 400 distinct patients, balanced): Held-out final evaluation.
  Neither the bottleneck, nor the SVMs, nor the Platt calibrator have seen these patients.
"""

from collections import defaultdict
from typing import Dict, List, Tuple
import numpy as np


def get_patient_disjoint_3pool_split(
    y_raw: np.ndarray,
    groups_raw: np.ndarray,
    seed: int = 42,
    n_pool_b: int = 800,
    n_pool_c: int = 400,
    use_all_pool_a_images: bool = True,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, Dict[str, any]]:
    """
    Constructs three strictly patient-disjoint pools.

    Args:
        y_raw: Array of image labels (0 for Normal, 1 for Pneumonia).
        groups_raw: Array of patient group IDs corresponding to each image.
        seed: Random seed for shuffling patient IDs.
        n_pool_b: Number of images for Pool B (split evenly between classes, 1 scan per patient).
        n_pool_c: Number of images for Pool C / Test (split evenly between classes, 1 scan per patient).
        use_all_pool_a_images: If True, uses all scans for Pool A patients.
                               If False, uses 1 scan per patient in Pool A.

    Returns:
        (idx_pool_a, idx_pool_b, idx_pool_c, split_metadata)
    """
    patient_to_indices = defaultdict(list)
    for idx, (g, label) in enumerate(zip(groups_raw, y_raw)):
        patient_to_indices[(label, g)].append(idx)

    normal_pids = np.array([g for (label, g) in patient_to_indices if label == 0])
    pneumonia_pids = np.array([g for (label, g) in patient_to_indices if label == 1])

    n_c_norm = n_pool_c // 2
    n_c_pneum = n_pool_c // 2
    n_b_norm = n_pool_b // 2
    n_b_pneum = n_pool_b // 2

    assert len(normal_pids) >= (n_c_norm + n_b_norm), "Not enough unique Normal patients."
    assert len(pneumonia_pids) >= (n_c_pneum + n_b_pneum), "Not enough unique Pneumonia patients."

    rng = np.random.RandomState(seed)
    rng.shuffle(normal_pids)
    rng.shuffle(pneumonia_pids)

    # 1. Pool C (Held-out Test set)
    c_norm_p = normal_pids[:n_c_norm]
    c_pneum_p = pneumonia_pids[:n_c_pneum]

    # 2. Pool B (SVM & Calibration fitting)
    b_norm_p = normal_pids[n_c_norm : n_c_norm + n_b_norm]
    b_pneum_p = pneumonia_pids[n_c_pneum : n_c_pneum + n_b_pneum]

    # 3. Pool A (Bottleneck representation training only)
    a_norm_p = normal_pids[n_c_norm + n_b_norm :]
    a_pneum_p = pneumonia_pids[n_c_pneum + n_b_pneum :]

    # Select representative 1 scan per patient for Pool C and Pool B
    idx_pool_c = [patient_to_indices[(0, p)][0] for p in c_norm_p] + [
        patient_to_indices[(1, p)][0] for p in c_pneum_p
    ]
    idx_pool_b = [patient_to_indices[(0, p)][0] for p in b_norm_p] + [
        patient_to_indices[(1, p)][0] for p in b_pneum_p
    ]

    # For Pool A, either use all scans or 1 scan per patient
    idx_pool_a = []
    if use_all_pool_a_images:
        for p in a_norm_p:
            idx_pool_a.extend(patient_to_indices[(0, p)])
        for p in a_pneum_p:
            idx_pool_a.extend(patient_to_indices[(1, p)])
    else:
        for p in a_norm_p:
            idx_pool_a.append(patient_to_indices[(0, p)][0])
        for p in a_pneum_p:
            idx_pool_a.append(patient_to_indices[(1, p)][0])

    idx_pool_a = np.array(idx_pool_a)
    idx_pool_b = np.array(idx_pool_b)
    idx_pool_c = np.array(idx_pool_c)

    rng.shuffle(idx_pool_a)
    rng.shuffle(idx_pool_b)
    rng.shuffle(idx_pool_c)

    # Strict Patient Leakage Verification
    set_a = set(groups_raw[idx_pool_a])
    set_b = set(groups_raw[idx_pool_b])
    set_c = set(groups_raw[idx_pool_c])

    overlap_ab = len(set_a.intersection(set_b))
    overlap_ac = len(set_a.intersection(set_c))
    overlap_bc = len(set_b.intersection(set_c))

    assert overlap_ab == 0, f"Leakage between Pool A and Pool B: {overlap_ab} shared patients!"
    assert overlap_ac == 0, f"Leakage between Pool A and Pool C: {overlap_ac} shared patients!"
    assert overlap_bc == 0, f"Leakage between Pool B and Pool C: {overlap_bc} shared patients!"

    meta = {
        'seed': seed,
        'pool_a_images': len(idx_pool_a),
        'pool_a_patients': len(set_a),
        'pool_a_normal': int(np.sum(y_raw[idx_pool_a] == 0)),
        'pool_a_pneumonia': int(np.sum(y_raw[idx_pool_a] == 1)),
        'pool_b_images': len(idx_pool_b),
        'pool_b_patients': len(set_b),
        'pool_b_normal': int(np.sum(y_raw[idx_pool_b] == 0)),
        'pool_b_pneumonia': int(np.sum(y_raw[idx_pool_b] == 1)),
        'pool_c_images': len(idx_pool_c),
        'pool_c_patients': len(set_c),
        'pool_c_normal': int(np.sum(y_raw[idx_pool_c] == 0)),
        'pool_c_pneumonia': int(np.sum(y_raw[idx_pool_c] == 1)),
        'zero_leakage_verified': True,
    }

    return idx_pool_a, idx_pool_b, idx_pool_c, meta


if __name__ == '__main__':
    from pathlib import Path
    proj_root = Path(__file__).resolve().parent.parent
    y = np.load(proj_root / 'features' / 'y_labels.npy')
    g = np.load(proj_root / 'features' / 'patient_groups.npy', allow_pickle=True)
    a, b, c, meta = get_patient_disjoint_3pool_split(y, g, seed=42)
    print("Partition verified successfully:")
    for k, v in meta.items():
        print(f"  {k}: {v}")
