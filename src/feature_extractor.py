"""
Feature extraction module using CheXNet (DenseNet-121) pretrained on chest X-rays.

Output: 1024-dimensional feature vector per image, plus per-image patient
group id (for leakage-safe grouped CV downstream). NOTE: no bottleneck /
PCA step happens here anymore -- dimensionality reduction now happens
per-CV-fold inside classical_baseline.py / quantum_classifier.py to avoid
label leakage. This module only produces the raw 1024-D features.
"""

import numpy as np
import torch
import torch.nn as nn
import torchxrayvision as xrv

from src.config import FEATURES_DIR, ensure_dirs
from src.data_loader import load_all_data, load_all_filenames


def extract_features() -> None:
    """
    Extracts features from all X-ray images using CheXNet DenseNet-121
    and saves them to disk, along with per-image labels and patient groups.

    Output files:
        - X_features.npy: shape (N, 1024)
        - y_labels.npy: shape (N,)
        - patient_groups.npy: shape (N,), dtype=object (string patient ids)
    """
    ensure_dirs()

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")

    try:
        data_loader, _, groups = load_all_data()
    except Exception as e:
        print(f"Failed to load data: {e}")
        return

    print("Loading CheXNet DenseNet-121 (pretrained on chest X-ray datasets)...")
    model = xrv.models.DenseNet(weights="densenet121-res224-all")
    model.to(device)
    model.eval()

    all_features = []
    all_labels = []

    print("Starting feature extraction with CheXNet...")
    with torch.no_grad():
        for batch_idx, (images, labels) in enumerate(data_loader):
            images = images.to(device)

            feature_maps = model.features(images)
            feature_maps = nn.functional.relu(feature_maps)
            features = nn.functional.adaptive_avg_pool2d(feature_maps, (1, 1))
            features = features.view(features.size(0), -1)

            all_features.append(features.cpu().numpy())
            all_labels.append(labels.numpy())

            if (batch_idx + 1) % 10 == 0:
                processed = min((batch_idx + 1) * images.size(0), len(data_loader.dataset))
                total = len(data_loader.dataset)
                print(f"  Processed {processed}/{total} images ({100*processed/total:.1f}%)")

    print("Finished extracting features.")

    X_features = np.vstack(all_features)
    y_labels = np.concatenate(all_labels)
    groups_arr = np.array(groups, dtype=object)

    # data_loader.py builds `groups` by walking dataset.samples in the same
    # order ConcatDataset/DataLoader(shuffle=False) iterate -- this should
    # always hold, but assert it rather than silently mis-aligning labels
    # and patient ids if that assumption ever breaks.
    assert len(groups_arr) == len(y_labels), (
        f"Mismatch: {len(groups_arr)} patient groups vs {len(y_labels)} labels. "
        "DataLoader ordering assumption (shuffle=False) may have broken -- "
        "do not proceed until this is aligned, CV grouping will be silently wrong."
    )

    print(f"Features shape: {X_features.shape}")
    print(f"Labels shape: {y_labels.shape}")
    print(f"Unique patients: {len(set(groups))}")

    filenames = np.array(load_all_filenames(), dtype=object)
    assert len(filenames) == len(y_labels), "filename/label count mismatch"

    # ---- sanity checks: catch degenerate features before anything else runs ----
    sd = X_features.std(axis=0)
    n_const = int((sd == 0).sum())
    print(f"Pixel-scale check: feature range [{X_features.min():.4f}, {X_features.max():.4f}], "
          f"mean {X_features.mean():.4f}")
    print(f"Constant (dead) features: {n_const} of {X_features.shape[1]}  "
          f"(before the normalization fix this was 879)")
    print(f"Median per-feature std: {np.median(sd):.5f}")
    if n_const > 0.5 * X_features.shape[1]:
        print("WARNING: more than half of the features are constant - "
              "check image normalization before trusting any results.")

    np.save(FEATURES_DIR / "image_filenames.npy", filenames)
    np.save(FEATURES_DIR / "X_features.npy", X_features)
    np.save(FEATURES_DIR / "y_labels.npy", y_labels)
    np.save(FEATURES_DIR / "patient_groups.npy", groups_arr)

    print(f"Saved features to {FEATURES_DIR / 'X_features.npy'}")
    print(f"Saved labels to {FEATURES_DIR / 'y_labels.npy'}")
    print(f"Saved patient groups to {FEATURES_DIR / 'patient_groups.npy'}")


if __name__ == '__main__':
    extract_features()