"""
Configuration settings for the Hybrid Quantum-Classical Chest X-Ray Pneumonia Classifier.
Uses relative paths so the project works on any machine.
"""

import os
from pathlib import Path

# Paths — relative to project root
# This works whether you run from project root or from notebooks/
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data" / "chest_xray"
FEATURES_DIR = BASE_DIR / "features"
RESULTS_DIR = BASE_DIR / "results"
FIGURES_DIR = RESULTS_DIR / "figures"

# Hyperparameters
IMAGE_SIZE = 224
BATCH_SIZE = 32
N_PCA_COMPONENTS = 8
N_QUBITS = 8
RANDOM_STATE = 42
N_FOLDS = 5
SUBSAMPLE_SIZE = 500

# Classes
CLASSES = ['NORMAL', 'PNEUMONIA']

# ImageNet normalization constants (kept for reference)
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]

def ensure_dirs() -> None:
    """Creates all required directories if they don't exist."""
    directories = [FEATURES_DIR, RESULTS_DIR, FIGURES_DIR]
    for directory in directories:
        directory.mkdir(parents=True, exist_ok=True)
        print(f"Ensured directory exists: {directory}")

if __name__ == '__main__':
    ensure_dirs()
