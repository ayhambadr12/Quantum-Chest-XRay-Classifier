"""
Feature extraction module using CheXNet (DenseNet-121) pretrained on chest X-rays.

Uses TorchXRayVision library which provides DenseNet-121 trained on multiple
chest X-ray datasets (CheXpert, NIH, MIMIC, PadChest, etc.).

This is superior to ImageNet-pretrained models because the features are
domain-specific — the network already understands lung textures, opacities,
and pathological patterns from chest radiographs.

Output: 1024-dimensional feature vector per image.
"""

import numpy as np
import torch
import torch.nn as nn
import torchxrayvision as xrv

from src.config import FEATURES_DIR, ensure_dirs
from src.data_loader import load_all_data


def extract_features() -> None:
    """
    Extracts features from all X-ray images using CheXNet DenseNet-121
    (pretrained on chest X-ray datasets) and saves them to disk.
    
    Architecture:
        X-ray (1, 224, 224) -> DenseNet-121 features -> Global Avg Pool -> 1024-dim vector
    
    Output files:
        - X_features.npy: shape (N, 1024)
        - y_labels.npy: shape (N,)
    """
    ensure_dirs()
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    try:
        data_loader, _ = load_all_data()
    except Exception as e:
        print(f"Failed to load data: {e}")
        return
    
    # Load CheXNet DenseNet-121 pretrained on all available chest X-ray datasets
    # Weights: "densenet121-res224-all" -- trained on CheXpert, NIH, MIMIC, PadChest, etc.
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
            
            # Extract feature maps from DenseNet-121
            # model.features() returns shape: (batch, 1024, 7, 7)
            feature_maps = model.features(images)
            
            # Apply ReLU + Global Average Pooling -> (batch, 1024)
            feature_maps = nn.functional.relu(feature_maps)
            features = nn.functional.adaptive_avg_pool2d(feature_maps, (1, 1))
            features = features.view(features.size(0), -1)  # (batch, 1024)
            
            all_features.append(features.cpu().numpy())
            all_labels.append(labels.numpy())
            
            if (batch_idx + 1) % 10 == 0:
                processed = min((batch_idx + 1) * images.size(0), len(data_loader.dataset))
                total = len(data_loader.dataset)
                print(f"  Processed {processed}/{total} images ({100*processed/total:.1f}%)")
                
    print("Finished extracting features.")
    
    X_features = np.vstack(all_features)
    y_labels = np.concatenate(all_labels)
    
    print(f"Features shape: {X_features.shape}")   # Expected: (5863, 1024)
    print(f"Labels shape: {y_labels.shape}")         # Expected: (5863,)
    
    features_path = FEATURES_DIR / "X_features.npy"
    labels_path = FEATURES_DIR / "y_labels.npy"
    
    np.save(features_path, X_features)
    np.save(labels_path, y_labels)
    
    print(f"Saved features to {features_path}")
    print(f"Saved labels to {labels_path}")


if __name__ == '__main__':
    extract_features()
