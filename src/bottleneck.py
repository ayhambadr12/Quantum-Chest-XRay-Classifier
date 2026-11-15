"""
Supervised feature bottleneck: 1024-D CheXNet features -> 8-D quantum-ready features.

IMPORTANT: To avoid label leakage, a bottleneck model must be fit ONLY on the
training portion of a CV fold, then used to transform (not refit on) the
held-out test portion. Never fit this on the full dataset before evaluating
downstream classifiers -- doing so leaks test labels into the features
themselves, regardless of how careful the downstream CV split is.

Usage pattern inside a CV loop:

    bottleneck = fit_bottleneck(X_train_raw, y_train, seed=RANDOM_STATE + fold)
    X_train = transform_bottleneck(bottleneck, X_train_raw)
    X_test  = transform_bottleneck(bottleneck, X_test_raw)   # test labels unused
"""

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset

from src.config import RANDOM_STATE


class QuantumFeatureBottleneck(nn.Module):
    """Compresses 1024-D CheXNet features into `bottleneck_dim` dims in [0, pi]."""

    def __init__(self, in_features: int = 1024, bottleneck_dim: int = 8):
        super().__init__()
        self.projection = nn.Sequential(
            nn.Linear(in_features, 256),
            nn.BatchNorm1d(256),
            nn.LeakyReLU(0.1),
            nn.Dropout(0.3),
            nn.Linear(256, 64),
            nn.BatchNorm1d(64),
            nn.LeakyReLU(0.1),
            nn.Dropout(0.2),
            nn.Linear(64, bottleneck_dim),
            nn.Sigmoid(),  # outputs strictly in [0, 1]
        )
        self.classifier = nn.Linear(bottleneck_dim, 2)

    def forward(self, x):
        bottleneck_pi = self.projection(x) * torch.pi
        logits = self.classifier(bottleneck_pi)
        return bottleneck_pi, logits


def fit_bottleneck(
    X_train: np.ndarray,
    y_train: np.ndarray,
    bottleneck_dim: int = 8,
    epochs: int = 40,
    batch_size: int = 32,
    lr: float = 1e-3,
    weight_decay: float = 1e-4,
    device: torch.device = None,
    seed: int = RANDOM_STATE,
    verbose: bool = False,
    class_weights: torch.Tensor = None,
) -> QuantumFeatureBottleneck:
    """
    Trains a FRESH QuantumFeatureBottleneck on TRAINING DATA ONLY.

    Call this once per CV fold, on that fold's training split. Never call
    it on data that includes samples you intend to evaluate on -- the whole
    point of this function existing separately from a "fit on everything"
    script is to make that mistake structurally harder to make.
    """
    if device is None:
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    torch.manual_seed(seed)

    X_tensor = torch.tensor(X_train, dtype=torch.float32)
    y_tensor = torch.tensor(y_train, dtype=torch.long)
    loader = DataLoader(
        TensorDataset(X_tensor, y_tensor),
        batch_size=batch_size,
        shuffle=True,
        generator=torch.Generator().manual_seed(seed),
    )

    model = QuantumFeatureBottleneck(
        in_features=X_train.shape[1], bottleneck_dim=bottleneck_dim
    ).to(device)
    if class_weights is not None:
        criterion = nn.CrossEntropyLoss(weight=class_weights.to(device))
    else:
        criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    model.train()
    for epoch in range(epochs):
        running_loss, correct, total = 0.0, 0, 0
        for inputs, targets in loader:
            inputs, targets = inputs.to(device), targets.to(device)
            optimizer.zero_grad()
            _, logits = model(inputs)
            loss = criterion(logits, targets)
            loss.backward()
            optimizer.step()

            running_loss += loss.item() * inputs.size(0)
            preds = logits.argmax(dim=1)
            correct += (preds == targets).sum().item()
            total += targets.size(0)

        scheduler.step()

        if verbose and ((epoch + 1) % 10 == 0 or epoch == epochs - 1):
            print(f"    [bottleneck] epoch {epoch+1}/{epochs} "
                  f"loss={running_loss/total:.4f} acc={correct/total*100:.2f}%")

    model.eval()
    return model


def transform_bottleneck(
    model: QuantumFeatureBottleneck, X: np.ndarray, device: torch.device = None
) -> np.ndarray:
    """Applies an ALREADY-FITTED bottleneck to produce 8-D features in [0, pi].

    This never touches labels -- safe to call on test data.
    """
    if device is None:
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model.eval()
    with torch.no_grad():
        X_tensor = torch.tensor(X, dtype=torch.float32).to(device)
        bottleneck_pi, _ = model(X_tensor)
    return bottleneck_pi.cpu().numpy()