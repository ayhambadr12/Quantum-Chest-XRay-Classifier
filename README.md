# Hybrid Quantum-Classical Classification of Chest X-Rays for Pneumonia Detection

A comparative study of quantum feature maps for medical image classification.

## Architecture

```
Chest X-Ray → CheXNet DenseNet-121 (1024-dim) → PCA (8-dim) → QSVC → Pneumonia/Normal
```

## Quick Start

### 1. Install dependencies
```bash
pip install -r requirements.txt
```

### 2. Download dataset
Download from [Kaggle Chest X-Ray Pneumonia Dataset](https://www.kaggle.com/datasets/paultimothymooney/chest-xray-pneumonia) and extract to `data/chest_xray/`.

### 3. Run the pipeline
```bash
# Step 1: Extract CNN features
python -m src.feature_extractor

# Step 2: PCA reduction
python -m src.pca_reducer

# Step 3: Classical baseline
python -m src.classical_baseline

# Step 4: Quantum classification (ideal)
python -m src.quantum_classifier
```

## Project Structure

```
├── data/chest_xray/       # Kaggle dataset
├── src/
│   ├── config.py          # Paths & hyperparameters
│   ├── data_loader.py     # Image loading & preprocessing
│   ├── feature_extractor.py  # CheXNet DenseNet-121 feature extraction
│   ├── pca_reducer.py     # PCA dimensionality reduction
│   ├── classical_baseline.py # SVM baseline
│   ├── quantum_classifier.py # QSVC with 4 feature maps
│   ├── noise_model.py     # Depolarizing noise
│   ├── evaluation.py      # Metrics computation
│   └── visualization.py   # Paper-quality plots
├── features/              # Saved feature arrays
├── results/               # Results CSVs & figures
└── requirements.txt
```

## Classifiers Compared

| Classifier | Feature Map | Entanglement |
|-----------|------------|-------------|
| Classical SVM | RBF kernel | N/A |
| QSVC + ZFeatureMap | Z-rotations | None |
| QSVC + ZZFeatureMap | ZZ-interactions | Linear |
| QSVC + PauliFeatureMap(Z) | Pauli-Z | Linear |
| QSVC + PauliFeatureMap(ZX) | Pauli-Z,X | Linear |
