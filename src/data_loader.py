"""
Data loading module for Chest X-Ray images.
Prepares images for TorchXRayVision CheXNet (DenseNet-121).
"""

import collections
import os
import re
from typing import List, Tuple

from torch.utils.data import ConcatDataset, DataLoader
from torchvision import datasets, transforms

from src.config import BATCH_SIZE, CLASSES, DATA_DIR, IMAGE_SIZE

# TorchXRayVision expects:
# - Single channel grayscale (1, 224, 224)
# - Pixel values normalized to [-1, 1]
#
# NOTE: verify this against the actual preprocessing torchxrayvision's
# pretrained DenseNet expects (xrv.datasets.normalize / XRayResizer) --
# generic torchvision Normalize(0.5, 0.5) may not match what the model
# was trained on. Flagged separately; not fixed in this pass.


def get_xrv_transforms() -> transforms.Compose:
    """
    Returns the transform pipeline for TorchXRayVision models.
    """
    return transforms.Compose([
        transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
        transforms.Grayscale(num_output_channels=1),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.5], std=[0.5]),
    ])


def extract_patient_id(filepath: str) -> str:
    """
    Extracts a stable per-patient identifier from Kaggle chest_xray filenames.

    Pneumonia filenames look like: person1946_bacteria_4874.jpeg
      -> multiple images per patient, must be grouped.
    Normal filenames look like:    NORMAL2-IM-1440-0001.jpeg / IM-0115-0001.jpeg
      -> falls back to filename stem as its own group.

    VERIFY THIS against your actual file listing before trusting the CV
    split. If NORMAL images repeat patients under a naming pattern this
    regex doesn't catch, they'll incorrectly be treated as independent
    patients and grouping won't protect against that leak.
    """
    fname = os.path.basename(filepath)
    m = re.match(r'person(\d+)_', fname)
    if m:
        return f"person{m.group(1)}"
    return os.path.splitext(fname)[0]


def load_all_data() -> Tuple[DataLoader, List[int], List[str]]:
    """
    Loads all datasets (train, val, test) from DATA_DIR, merges them,
    and reports class distribution.

    Returns:
        DataLoader over all images (shuffle=False),
        list of int labels (same order as the DataLoader iterates),
        list of patient-group ids (same order).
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

    # ConcatDataset preserves the order of the datasets passed to it, and
    # each ImageFolder iterates .samples in a fixed order -- this matches
    # the order the DataLoader below will produce with shuffle=False.
    all_labels = []
    all_groups = []
    for dataset in all_datasets:
        for path, target in dataset.samples:
            all_labels.append(target)
            all_groups.append(extract_patient_id(path))

    class_counts = collections.Counter(all_labels)
    normal_count = class_counts[0]
    pneumonia_count = class_counts[1]
    n_unique_patients = len(set(all_groups))

    print("--- Class Distribution ---")
    print(f"{CLASSES[0]} (0): {normal_count}")
    print(f"{CLASSES[1]} (1): {pneumonia_count}")
    print(f"Total images: {len(all_labels)}")
    print(f"Unique patient groups: {n_unique_patients}")
    if normal_count > 0:
        print(f"Imbalance ratio (Pneumonia:Normal): {pneumonia_count/normal_count:.2f}")

    data_loader = DataLoader(merged_dataset, batch_size=BATCH_SIZE, shuffle=False)

    return data_loader, all_labels, all_groups


if __name__ == '__main__':
    try:
        loader, labels, groups = load_all_data()
        print(f"Successfully loaded {len(labels)} images across {len(set(groups))} patients.")
        for images, labs in loader:
            print(f"Batch shape: {images.shape}")
            print(f"Pixel range: [{images.min():.2f}, {images.max():.2f}]")
            break
    except Exception as e:
        print(f"Error loading data: {e}")