"""
Data loading module for Chest X-Ray images.
Prepares images for TorchXRayVision CheXNet (DenseNet-121).
"""

import collections
from typing import Tuple, List

import torch
import numpy as np
from torch.utils.data import DataLoader, ConcatDataset
from torchvision import datasets, transforms

from src.config import DATA_DIR, IMAGE_SIZE, BATCH_SIZE, CLASSES

# TorchXRayVision expects:
# - Single channel grayscale (1, 224, 224)
# - Pixel values normalized to [-1, 1]


def get_xrv_transforms() -> transforms.Compose:
    """
    Returns the transform pipeline for TorchXRayVision models.
    
    TorchXRayVision DenseNet-121 expects:
    - Grayscale images (1 channel)
    - Resized to 224x224
    - Normalized to [-1, 1] range
    """
    return transforms.Compose([
        transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
        transforms.Grayscale(num_output_channels=1),  # CheXNet expects grayscale
        transforms.ToTensor(),                          # Converts to [0, 1]
        transforms.Normalize(mean=[0.5], std=[0.5])     # Maps [0,1] -> [-1, 1]
    ])


def load_all_data() -> Tuple[DataLoader, List[int]]:
    """
    Loads all datasets (train, val, test) from DATA_DIR, merges them, 
    and reports class distribution.
    
    Returns:
        Tuple[DataLoader, List[int]]: DataLoader containing all images, and a list of labels.
    """
    transform = get_xrv_transforms()

    subsets = ['train', 'val', 'test']
    all_datasets = []
    
    for subset in subsets:
        subset_path = DATA_DIR / subset
        if subset_path.exists():
            dataset = datasets.ImageFolder(root=str(subset_path), transform=transform)
            all_datasets.append(dataset)
        else:
            print(f"Warning: Dataset path does not exist: {subset_path}")
            
    if not all_datasets:
        raise FileNotFoundError(f"No valid datasets found in {DATA_DIR}")

    merged_dataset = ConcatDataset(all_datasets)
    
    # Extract labels to compute class distribution
    all_labels = []
    for dataset in all_datasets:
        all_labels.extend([target for _, target in dataset.samples])
    
    class_counts = collections.Counter(all_labels)
    normal_count = class_counts[0]
    pneumonia_count = class_counts[1]
    
    print("--- Class Distribution ---")
    print(f"{CLASSES[0]} (0): {normal_count}")
    print(f"{CLASSES[1]} (1): {pneumonia_count}")
    print(f"Total: {len(all_labels)}")
    if normal_count > 0:
         print(f"Imbalance ratio (Pneumonia:Normal): {pneumonia_count/normal_count:.2f}")
    
    data_loader = DataLoader(merged_dataset, batch_size=BATCH_SIZE, shuffle=False)
    
    return data_loader, all_labels

if __name__ == '__main__':
    try:
        loader, labels = load_all_data()
        print(f"Successfully loaded {len(labels)} images.")
        # Verify a batch shape
        for images, labs in loader:
            print(f"Batch shape: {images.shape}")  # Should be (batch, 1, 224, 224)
            print(f"Pixel range: [{images.min():.2f}, {images.max():.2f}]")  # Should be ~[-1, 1]
            break
    except Exception as e:
        print(f"Error loading data: {e}")
