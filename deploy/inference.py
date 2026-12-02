"""
inference.py -- standalone predictor loading deployment artifacts written by scripts/save_models.py.

    from inference import Predictor            # (works standalone inside deploy/ or from repo root)
    p = Predictor("deploy/models")             # loads CheXNet lazily on first image
    p.predict_image("xray.jpeg")               # -> dict with quantum + rbf results
    p.predict_features(X)                      # raw 1024-D CheXNet features (n, 1024) -> list of dicts

Image preprocessing resizes to 224x224 grayscale and scales to [-1024, 1024] so serving matches
TorchXRayVision training exactly without requiring src/ at runtime.
"""
import json
import sys
from pathlib import Path

import joblib
import numpy as np

DEPLOY_DIR = Path(__file__).resolve().parent
ROOT = DEPLOY_DIR.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

LABELS = {0: "NORMAL", 1: "PNEUMONIA"}
XRV_MAXVAL = 1024.0
IMAGE_SIZE = 224


def _get_xrv_transforms():
    from torchvision import transforms
    return transforms.Compose([
        transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
        transforms.Grayscale(num_output_channels=1),
        transforms.ToTensor(),
        transforms.Lambda(lambda t: (2.0 * t - 1.0) * XRV_MAXVAL),
    ])


def _build_bottleneck_class():
    import torch
    import torch.nn as nn

    class QuantumFeatureBottleneck(nn.Module):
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
                nn.Sigmoid(),
            )
            self.classifier = nn.Linear(bottleneck_dim, 2)

        def forward(self, x):
            bottleneck_pi = self.projection(x) * torch.pi
            logits = self.classifier(bottleneck_pi)
            return bottleneck_pi, logits

    return QuantumFeatureBottleneck


def _transform_bottleneck(model, X, device=None):
    import torch
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.eval()
    with torch.no_grad():
        x_t = torch.tensor(X, dtype=torch.float32).to(device)
        bottleneck_pi, _ = model(x_t)
    return bottleneck_pi.cpu().numpy()


class Predictor:
    def __init__(self, model_dir=None, device=None, load_extractor=True):
        self.dir = Path(model_dir) if model_dir else DEPLOY_DIR / "models"
        with open(self.dir / "model_info.json", "r", encoding="utf-8") as f:
            self.info = json.load(f)
        self.scaler = joblib.load(self.dir / "input_scaler.joblib")
        self.svm_q = joblib.load(self.dir / "quantum_svm.joblib")
        self.svm_r = joblib.load(self.dir / "rbf_svm.joblib")
        self.platt_q = joblib.load(self.dir / "platt_quantum.joblib")
        self.platt_r = joblib.load(self.dir / "platt_rbf.joblib")
        self.psiB = np.load(self.dir / "quantum_train_states.npy")
        q = self.info["quantum"]
        self.alpha = q["alpha"]
        from qiskit.circuit.library import zz_feature_map
        self.fmap = zz_feature_map(feature_dimension=8, reps=q["reps"], entanglement="linear")
        self._load_bottleneck(device)
        self._xrv = None
        if load_extractor:
            self._load_extractor()

    def _load_bottleneck(self, device):
        self._transform = _transform_bottleneck
        self.device = None
        if self.info["bottleneck_format"] == "torch":
            import torch
            BottleneckCls = _build_bottleneck_class()
            self.device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
            m = BottleneckCls(in_features=1024, bottleneck_dim=self.info["bottleneck_dim"])
            m.load_state_dict(torch.load(self.dir / "bottleneck.pth", map_location=self.device, weights_only=True))
            self.bottleneck = m.to(self.device).eval()
        else:
            self.bottleneck = joblib.load(self.dir / "bottleneck.joblib")

    def _bottleneck_features(self, X):
        Xs = self.scaler.transform(np.asarray(X, dtype=np.float64))
        if self.device is not None:
            return self._transform(self.bottleneck, Xs, device=self.device)
        return self._transform(self.bottleneck, Xs)

    def _load_extractor(self):
        import torch
        import torchxrayvision as xrv
        self._dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self._xrv = xrv.models.DenseNet(weights="densenet121-res224-all").to(self._dev).eval()
        self._tf = _get_xrv_transforms()

    def extract_features(self, image):
        """image: path or PIL image -> (1, 1024) CheXNet feature vector."""
        import torch
        import torch.nn as nn
        from PIL import Image
        if self._xrv is None:
            self._load_extractor()
        img = image if hasattr(image, "convert") else Image.open(image)
        x = self._tf(img.convert("RGB")).unsqueeze(0).to(self._dev)
        with torch.no_grad():
            f = nn.functional.relu(self._xrv.features(x))
            f = nn.functional.adaptive_avg_pool2d(f, (1, 1)).view(1, -1)
        return f.cpu().numpy()

    def _quantum_decision(self, Z):
        from qiskit.quantum_info import Statevector
        psi = np.array([Statevector(self.fmap.assign_parameters(self.alpha * z)).data for z in Z])
        K = np.abs(psi @ self.psiB.conj().T) ** 2
        return self.svm_q.decision_function(K)

    def predict_features(self, X):
        X = np.atleast_2d(X)
        Z = self._bottleneck_features(X)
        dq = self._quantum_decision(Z)
        dr = self.svm_r.decision_function(Z)
        pq = self.platt_q.predict_proba(dq.reshape(-1, 1))[:, 1]
        pr = self.platt_r.predict_proba(dr.reshape(-1, 1))[:, 1]
        out = []
        for i in range(len(Z)):
            out.append(dict(
                quantum=dict(probability_pneumonia=float(pq[i]), label=LABELS[int(pq[i] >= 0.5)], decision=float(dq[i])),
                rbf=dict(probability_pneumonia=float(pr[i]), label=LABELS[int(pr[i] >= 0.5)], decision=float(dr[i])),
                models_agree=bool((pq[i] >= 0.5) == (pr[i] >= 0.5)),
                disclaimer=self.info["disclaimer"]))
        return out

    def predict_image(self, image):
        return self.predict_features(self.extract_features(image))[0]


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("image")
    ap.add_argument("--models", default=None)
    a = ap.parse_args()
    print(json.dumps(Predictor(a.models).predict_image(a.image), indent=2))
