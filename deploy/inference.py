"""
inference.py -- loads the deployment artifacts written by scripts/save_models.py and predicts.

    from inference import Predictor            # (add the deploy/ folder to sys.path)
    p = Predictor("deploy/models")             # loads CheXNet lazily on first image
    p.predict_image("xray.jpeg")               # -> dict with quantum + rbf results
    p.predict_features(X)                      # raw 1024-D CheXNet features (n, 1024) -> list of dicts

Image preprocessing is imported from src.data_loader (resize 224, grayscale, scale to [-1024, 1024]) so serving matches
training exactly.
"""
import json
import sys
from pathlib import Path

import joblib
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

LABELS = {0: "NORMAL", 1: "PNEUMONIA"}


class Predictor:
    def __init__(self, model_dir=None, device=None, load_extractor=True):
        self.dir = Path(model_dir) if model_dir else ROOT / "deploy" / "models"
        self.info = json.load(open(self.dir / "model_info.json"))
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
        self._extractor = None
        self._xrv = None
        if load_extractor:
            self._load_extractor()

    # ---- bottleneck
    def _load_bottleneck(self, device):
        from src.bottleneck import transform_bottleneck
        self._transform = transform_bottleneck
        self.device = None
        if self.info["bottleneck_format"] == "torch":
            import torch
            from src.bottleneck import QuantumFeatureBottleneck
            self.device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
            m = QuantumFeatureBottleneck(in_features=1024, bottleneck_dim=self.info["bottleneck_dim"])
            m.load_state_dict(torch.load(self.dir / "bottleneck.pth", map_location=self.device, weights_only=True))
            self.bottleneck = m.to(self.device).eval()
        else:
            self.bottleneck = joblib.load(self.dir / "bottleneck.joblib")

    def _bottleneck_features(self, X):
        Xs = self.scaler.transform(np.asarray(X, dtype=np.float64))
        if self.device is not None:
            return self._transform(self.bottleneck, Xs, device=self.device)
        return self._transform(self.bottleneck, Xs)

    # ---- CheXNet feature extraction from an image
    def _load_extractor(self):
        import torch
        import torchxrayvision as xrv
        from src.data_loader import get_xrv_transforms
        self._dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self._xrv = xrv.models.DenseNet(weights="densenet121-res224-all").to(self._dev).eval()
        self._tf = get_xrv_transforms()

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

    # ---- prediction
    def _quantum_decision(self, Z):
        from qiskit.quantum_info import Statevector
        psi = np.array([Statevector(self.fmap.assign_parameters(self.alpha * z)).data for z in Z])
        K = np.abs(psi @ self.psiB.conj().T) ** 2           # (n, n_train)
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
