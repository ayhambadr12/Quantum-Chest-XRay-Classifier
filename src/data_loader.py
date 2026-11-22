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
# - Pixel values in [-1024, 1024]   (xrv.datasets.normalize(img, 255) does
#   (2 * (img / 255) - 1) * 1024).  A plain [-1, 1] scaling makes every image
#   look almost flat to the network and collapses the extracted features.
XRV_MAXVAL = 1024.0


def get_xrv_transforms() -> transforms.Compose:
    """
    Returns the transform pipeline for TorchXRayVision models.
    """
    return transforms.Compose([
        transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
        transforms.Grayscale(num_output_channels=1),
        transforms.ToTensor(),                                   # [0, 1]
        transforms.Lambda(lambda t: (2.0 * t - 1.0) * XRV_MAXVAL),  # [-1024, 1024]
    ])


def extract_patient_id(filepath: str) -> str:
    """
    Extracts a stable per-PATIENT identifier from Kaggle chest_xray filenames.

    Pneumonia: person1946_bacteria_4874.jpeg      -> person1946
    Normal:    IM-0115-0001.jpeg                  -> IM-0115
               IM-0429-0001-0002.jpeg             -> IM-0429
               NORMAL2-IM-1440-0001.jpeg          -> NORMAL2-IM-1440

    (Before: Normal images used the full filename as their own "patient", so
    several images of one patient could land in different pools/folds.)

    ASSUMPTION: 'IM-XXXX' identifies the patient and the numeric suffixes are
    image/study indices. Treating same-prefix images as one patient can only
    be conservative (it never splits a patient).
    """
    fname = os.path.basename(filepath)
    m = re.match(r'person(\d+)_', fname)
    if m:
        return f"person{m.group(1)}"
    stem = os.path.splitext(fname)[0]
    m = re.match(r'^(NORMAL2-IM-\d+|IM-\d+)', stem)
    if m:
        return m.group(1)
    raise ValueError(f"Unrecognised filename pattern, cannot derive patient id: {fname}")


def load_all_filenames() -> List[str]:
    """Image filenames in EXACTLY the same order as load_all_data() iterates."""
    names = []
    for subset in ['train', 'val', 'test']:
        subset_path = DATA_DIR / subset
        if subset_path.exists():
            ds = datasets.ImageFolder(root=str(subset_path))
            names.extend(os.path.basename(path) for path, _ in ds.samples)
    return names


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
            print(f"Pixel range: [{images.min():.1f}, {images.max():.1f}]  (expected about [-1024, 1024])")
            break
    except Exception as e:
        print(f"Error loading data: {e}")