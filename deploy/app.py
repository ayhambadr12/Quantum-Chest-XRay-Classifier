#!/usr/bin/env python3
"""
Hybrid Quantum-Classical Chest X-Ray Classifier - Flask API.
Deployed on Google Cloud Run with Gunicorn.

Inference Pipeline:
Chest X-Ray -> CheXNet DenseNet-121 (1024-D)
            -> Supervised Neural Bottleneck (1024 -> 256 -> 64 -> 8, [0, pi])
            -> Dual Inference:
               1. Classical SVM (RBF Kernel, predict_proba)
               2. Quantum SVM (ZZFeatureMap + FidelityQuantumKernel + QSVC)

Endpoints:
- GET  /                  : HTML landing page with documentation and interactive playground
- GET  /health            : Health check endpoint
- POST /predict           : Dual classical + quantum prediction
- POST /predict/classical : Fast classical-only prediction
- POST /predict/quantum   : Quantum-only prediction
"""

import os
import sys
import time
import json
import logging
from pathlib import Path
from typing import Tuple, Dict, Any

import numpy as np
from PIL import Image

import torch
import torch.nn as nn
from torchvision import transforms
import torchxrayvision as xrv
import joblib

from flask import Flask, request, jsonify, render_template_string

# Qiskit 2.x API
from qiskit.circuit.library import zz_feature_map
from qiskit_machine_learning.kernels import FidelityQuantumKernel

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - [%(levelname)s] - %(message)s',
    datefmt='%Y-%m-%d %H:%M:%S',
)
logger = logging.getLogger(__name__)

# Initialize Flask app
app = Flask(__name__)
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024  # 16 MB max upload


@app.after_request
def enable_cors(response):
    response.headers['Access-Control-Allow-Origin'] = '*'
    response.headers['Access-Control-Allow-Methods'] = 'GET, POST, OPTIONS'
    response.headers['Access-Control-Allow-Headers'] = 'Content-Type, Authorization'
    return response


@app.route("/<path:path>", methods=["OPTIONS"])
@app.route("/", methods=["OPTIONS"])
def handle_options(path=""):
    return "", 204

# Paths
DEPLOY_DIR = Path(__file__).resolve().parent
MODELS_DIR = DEPLOY_DIR / "models"


# =============================================================================
# Bottleneck Architecture (Self-Contained)
# =============================================================================
class QuantumFeatureBottleneck(nn.Module):
    """
    Compresses 1024-D CheXNet features into 8-D quantum-ready features in [0, pi].
    Outputs strictly scaled by pi to match quantum rotation angles.
    """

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
            nn.Sigmoid(),  # outputs in [0, 1]
        )
        self.classifier = nn.Linear(bottleneck_dim, 2)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        bottleneck_pi = self.projection(x) * torch.pi
        logits = self.classifier(bottleneck_pi)
        return bottleneck_pi, logits


# =============================================================================
# Global Model Registry & Loading
# =============================================================================
chexnet_model = None
bottleneck_model = None
classical_svm = None
quantum_svm = None
platt_calibrator = None
saved_training_features = None  # (N, 8)
saved_training_labels = None    # (N,)
quantum_kernel = None
image_transform = None
model_info = {}
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')


def initialize_models():
    """Loads all models and precomputes runtime structures at application startup."""
    global chexnet_model, bottleneck_model, classical_svm, quantum_svm
    global saved_training_features, saved_training_labels, quantum_kernel
    global image_transform, model_info

    logger.info("Initializing models on device: %s", device)

    # 1. Image preprocessing pipeline
    image_transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.Grayscale(num_output_channels=1),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.5], std=[0.5]),
    ])

    # 2. CheXNet Feature Extractor
    logger.info("Loading CheXNet DenseNet-121 weights (torchxrayvision)...")
    chexnet_model = xrv.models.DenseNet(weights="densenet121-res224-all")
    chexnet_model.to(device)
    chexnet_model.eval()

    # 3. Supervised Bottleneck
    bottleneck_path = MODELS_DIR / "bottleneck.pth"
    bottleneck_model = QuantumFeatureBottleneck(in_features=1024, bottleneck_dim=8)
    if bottleneck_path.exists():
        logger.info("Loading trained bottleneck from %s", bottleneck_path)
        bottleneck_model.load_state_dict(
            torch.load(bottleneck_path, map_location=device, weights_only=True)
        )
    else:
        logger.warning(
            "Bottleneck weights not found at %s. Please run scripts/save_models.py to train.",
            bottleneck_path,
        )
    bottleneck_model.to(device)
    bottleneck_model.eval()

    # 4. Classical SVM
    classical_svm_path = MODELS_DIR / "classical_svm.pkl"
    if classical_svm_path.exists():
        logger.info("Loading Classical SVM from %s", classical_svm_path)
        classical_svm = joblib.load(classical_svm_path)
    else:
        logger.warning("Classical SVM not found at %s", classical_svm_path)

    # 5. Quantum SVM & Support Features
    quantum_svm_path = MODELS_DIR / "quantum_svm.pkl"
    quantum_sv_path = MODELS_DIR / "quantum_support_vectors.npy"
    quantum_labels_path = MODELS_DIR / "quantum_training_labels.npy"

    if quantum_svm_path.exists() and quantum_sv_path.exists():
        logger.info("Loading Quantum SVM and training features...")
        quantum_svm = joblib.load(quantum_svm_path)
        saved_training_features = np.load(quantum_sv_path)
        if quantum_labels_path.exists():
            saved_training_labels = np.load(quantum_labels_path)
        logger.info(
            "Loaded %d quantum training vectors (dim=%d)",
            saved_training_features.shape[0],
            saved_training_features.shape[1],
        )
    else:
        logger.warning("Quantum SVM artifacts missing in %s", MODELS_DIR)

    # 5.5 Platt Calibrator
    global platt_calibrator
    platt_path = MODELS_DIR / "platt_calibrator.pkl"
    if platt_path.exists():
        logger.info("Loading Platt Calibrator from %s", platt_path)
        platt_calibrator = joblib.load(platt_path)
    else:
        logger.info("Platt Calibrator file not found; will use default fitted parameters (A=2.87, B=-0.05).")

    # 6. Quantum Kernel (Qiskit 2.x ZZFeatureMap)
    logger.info("Initializing Qiskit ZZFeatureMap (dim=8, reps=2, linear)...")
    fmap = zz_feature_map(feature_dimension=8, reps=2, entanglement='linear')
    quantum_kernel = FidelityQuantumKernel(feature_map=fmap)

    # 7. Metadata
    info_path = MODELS_DIR / "model_info.json"
    if info_path.exists():
        with open(info_path, "r", encoding="utf-8") as f:
            model_info = json.load(f)
        logger.info("Loaded model metadata info.")
    else:
        model_info = {"status": "uninitialized", "note": "Run scripts/save_models.py"}

    logger.info("Initialization completed successfully.")


# Run initialization on module import
initialize_models()


# =============================================================================
# Helper Functions
# =============================================================================
def extract_features_from_image(image_file) -> np.ndarray:
    """
    Validates, preprocesses, and extracts 8-D bottleneck features from an uploaded image.
    Returns:
        np.ndarray of shape (1, 8) in [0, pi]
    """
    if chexnet_model is None or bottleneck_model is None:
        raise RuntimeError("Models are not loaded. Ensure deploy/models/ contains trained artifacts.")

    try:
        image = Image.open(image_file).convert("RGB")
    except Exception as e:
        raise ValueError(f"Invalid image file: {str(e)}") from e

    # Preprocess
    img_tensor = image_transform(image).unsqueeze(0).to(device)  # (1, 1, 224, 224)

    with torch.no_grad():
        # CheXNet DenseNet-121 features
        feat_maps = chexnet_model.features(img_tensor)
        feat_maps = nn.functional.relu(feat_maps)
        pooled = nn.functional.adaptive_avg_pool2d(feat_maps, (1, 1))
        features_1024 = pooled.view(pooled.size(0), -1)  # (1, 1024)

        # Supervised Bottleneck
        bottleneck_8d, _ = bottleneck_model(features_1024)
        features_8d_np = bottleneck_8d.cpu().numpy()  # (1, 8)

    return features_8d_np


def run_classical_inference(features_8d: np.ndarray) -> Dict[str, Any]:
    """Runs prediction using the RBF Classical SVM."""
    if classical_svm is None:
        raise RuntimeError("Classical SVM model is not available.")

    probs = classical_svm.predict_proba(features_8d)[0]
    pred_idx = int(classical_svm.predict(features_8d)[0])
    pred_label = "PNEUMONIA" if pred_idx == 1 else "NORMAL"
    confidence = float(round(float(probs[pred_idx]), 2))

    return {
        "prediction": pred_label,
        "confidence": confidence,
        "probabilities": {
            "NORMAL": float(round(float(probs[0]), 4)),
            "PNEUMONIA": float(round(float(probs[1]), 4)),
        },
    }


def run_quantum_inference(features_8d: np.ndarray) -> Dict[str, Any]:
    """Runs prediction using the ZZFeatureMap Quantum Kernel SVM."""
    if quantum_svm is None or saved_training_features is None or quantum_kernel is None:
        raise RuntimeError("Quantum SVM model or training features are not available.")

    # Compute kernel between the new sample (1, 8) and all training vectors (N, 8)
    K_test = quantum_kernel.evaluate(x_vec=features_8d, y_vec=saved_training_features)  # (1, N)

    pred_idx = int(quantum_svm.predict(K_test)[0])
    decision_score = float(quantum_svm.decision_function(K_test)[0])
    pred_label = "PNEUMONIA" if pred_idx == 1 else "NORMAL"

    # Platt calibrated probability (matching 5-fold CV evaluation)
    if platt_calibrator is not None:
        prob_pneumonia = float(platt_calibrator.predict_proba([[decision_score]])[0, 1])
    else:
        # Fallback to fitted Platt parameters (A=2.87, B=-0.05)
        prob_pneumonia = float(1.0 / (1.0 + np.exp(-(2.87 * decision_score - 0.05))))
    confidence = prob_pneumonia if pred_idx == 1 else (1.0 - prob_pneumonia)
    confidence = float(round(confidence, 2))

    return {
        "prediction": pred_label,
        "confidence": confidence,
        "method": "ZZFeatureMap + QSVC",
        "decision_margin": float(round(decision_score, 4)),
    }


# =============================================================================
# API Endpoints
# =============================================================================
@app.route("/health", methods=["GET"])
def health():
    """Health check endpoint for GCP Cloud Run and container liveness probes."""
    models_ready = (
        chexnet_model is not None
        and bottleneck_model is not None
        and classical_svm is not None
        and quantum_svm is not None
        and saved_training_features is not None
    )
    return jsonify({
        "status": "healthy" if models_ready else "degraded",
        "models_loaded": models_ready,
        "device": str(device),
        "subsample_vectors": len(saved_training_features) if saved_training_features is not None else 0,
    }), 200


@app.route("/predict", methods=["POST"])
def predict():
    """
    Dual inference endpoint: runs both Classical SVM and Quantum QSVC.
    Accepts: multipart/form-data with file field 'image'.
    """
    start_time = time.time()

    if "image" not in request.files:
        return jsonify({"error": "No image file provided in request. Expected form-data field 'image'."}), 400

    image_file = request.files["image"]
    if image_file.filename == "":
        return jsonify({"error": "Empty filename provided in upload."}), 400

    try:
        features_8d = extract_features_from_image(image_file)
        classical_result = run_classical_inference(features_8d)
        quantum_result = run_quantum_inference(features_8d)
        agreement = bool(classical_result["prediction"] == quantum_result["prediction"])

        elapsed_ms = int(round((time.time() - start_time) * 1000))

        # Format strictly matching the user requirement
        response_data = {
            "classical": {
                "prediction": classical_result["prediction"],
                "confidence": classical_result["confidence"],
                "probabilities": classical_result["probabilities"],
            },
            "quantum": {
                "prediction": quantum_result["prediction"],
                "confidence": quantum_result["confidence"],
                "method": quantum_result["method"],
            },
            "agreement": agreement,
            "processing_time_ms": elapsed_ms,
        }
        return jsonify(response_data), 200

    except ValueError as ve:
        return jsonify({"error": str(ve)}), 400
    except RuntimeError as re:
        return jsonify({"error": str(re)}), 503
    except Exception as e:
        logger.exception("Unexpected error during dual inference: %s", e)
        return jsonify({"error": f"Internal inference error: {str(e)}"}), 500


@app.route("/predict/classical", methods=["POST"])
def predict_classical():
    """Fast classical-only inference endpoint."""
    start_time = time.time()

    if "image" not in request.files:
        return jsonify({"error": "No image file provided in request. Expected form-data field 'image'."}), 400

    image_file = request.files["image"]
    if image_file.filename == "":
        return jsonify({"error": "Empty filename provided in upload."}), 400

    try:
        features_8d = extract_features_from_image(image_file)
        classical_result = run_classical_inference(features_8d)
        elapsed_ms = int(round((time.time() - start_time) * 1000))

        response_data = {
            "classical": classical_result,
            "processing_time_ms": elapsed_ms,
        }
        return jsonify(response_data), 200

    except ValueError as ve:
        return jsonify({"error": str(ve)}), 400
    except RuntimeError as re:
        return jsonify({"error": str(re)}), 503
    except Exception as e:
        logger.exception("Unexpected error during classical inference: %s", e)
        return jsonify({"error": f"Internal inference error: {str(e)}"}), 500


@app.route("/predict/quantum", methods=["POST"])
def predict_quantum():
    """Quantum-only inference endpoint."""
    start_time = time.time()

    if "image" not in request.files:
        return jsonify({"error": "No image file provided in request. Expected form-data field 'image'."}), 400

    image_file = request.files["image"]
    if image_file.filename == "":
        return jsonify({"error": "Empty filename provided in upload."}), 400

    try:
        features_8d = extract_features_from_image(image_file)
        quantum_result = run_quantum_inference(features_8d)
        elapsed_ms = int(round((time.time() - start_time) * 1000))

        response_data = {
            "quantum": {
                "prediction": quantum_result["prediction"],
                "confidence": quantum_result["confidence"],
                "method": quantum_result["method"],
            },
            "processing_time_ms": elapsed_ms,
        }
        return jsonify(response_data), 200

    except ValueError as ve:
        return jsonify({"error": str(ve)}), 400
    except RuntimeError as re:
        return jsonify({"error": str(re)}), 503
    except Exception as e:
        logger.exception("Unexpected error during quantum inference: %s", e)
        return jsonify({"error": f"Internal inference error: {str(e)}"}), 500


# =============================================================================
# Landing Page Template (HTML/CSS/JS)
# =============================================================================
LANDING_HTML = """
<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8">
  <meta name="viewport" content="width=device-width, initial-scale=1.0">
  <title>Hybrid Quantum-Classical Chest X-Ray Classifier</title>
  <link rel="preconnect" href="https://fonts.googleapis.com">
  <link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
  <link href="https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&family=JetBrains+Mono:wght@400;500&display=swap" rel="stylesheet">
  <style>
    :root {
      --bg: #0b0f19;
      --card-bg: #111827;
      --card-border: #1f2937;
      --card-hover: #1e293b;
      --text: #f3f4f6;
      --text-muted: #9ca3af;
      --primary: #38bdf8;
      --primary-dark: #0284c7;
      --accent: #818cf8;
      --success: #10b981;
      --warning: #f59e0b;
      --danger: #ef4444;
      --code-bg: #030712;
    }
    * { box-sizing: border-box; margin: 0; padding: 0; }
    body {
      font-family: 'Inter', system-ui, -apple-system, sans-serif;
      background-color: var(--bg);
      color: var(--text);
      line-height: 1.6;
      padding: 0;
      margin: 0;
    }
    .header {
      background: linear-gradient(135deg, #0f172a 0%, #1e1b4b 100%);
      border-bottom: 1px solid var(--card-border);
      padding: 3rem 1.5rem;
      text-align: center;
    }
    .badge {
      display: inline-block;
      padding: 0.25rem 0.75rem;
      font-size: 0.8rem;
      font-weight: 600;
      border-radius: 9999px;
      background: rgba(56, 189, 248, 0.15);
      color: var(--primary);
      border: 1px solid rgba(56, 189, 248, 0.3);
      margin-bottom: 1rem;
      text-transform: uppercase;
      letter-spacing: 0.05em;
    }
    h1 {
      font-size: 2.25rem;
      font-weight: 700;
      color: #ffffff;
      margin-bottom: 0.75rem;
      letter-spacing: -0.025em;
    }
    .subtitle {
      font-size: 1.1rem;
      color: var(--text-muted);
      max-width: 720px;
      margin: 0 auto;
    }
    .container {
      max-width: 1100px;
      margin: 2.5rem auto;
      padding: 0 1.5rem;
      display: flex;
      flex-direction: column;
      gap: 2.5rem;
    }
    .card {
      background: var(--card-bg);
      border: 1px solid var(--card-border);
      border-radius: 12px;
      padding: 1.75rem;
      box-shadow: 0 10px 25px -5px rgba(0, 0, 0, 0.3);
    }
    h2 {
      font-size: 1.35rem;
      font-weight: 600;
      margin-bottom: 1.25rem;
      color: #ffffff;
      display: flex;
      align-items: center;
      gap: 0.5rem;
    }
    h2::before {
      content: '';
      display: inline-block;
      width: 4px;
      height: 1.2rem;
      background: var(--primary);
      border-radius: 2px;
    }
    pre {
      background: var(--code-bg);
      border: 1px solid #1e293b;
      border-radius: 8px;
      padding: 1.25rem;
      overflow-x: auto;
      font-family: 'JetBrains Mono', monospace;
      font-size: 0.9rem;
      color: #e2e8f0;
      line-height: 1.5;
    }
    code {
      font-family: 'JetBrains Mono', monospace;
      color: var(--primary);
    }
    .table-container {
      overflow-x: auto;
    }
    table {
      width: 100%;
      border-collapse: collapse;
      text-align: left;
      font-size: 0.95rem;
    }
    th, td {
      padding: 0.85rem 1rem;
      border-bottom: 1px solid var(--card-border);
    }
    th {
      background: #0f172a;
      color: var(--text-muted);
      font-weight: 600;
      text-transform: uppercase;
      font-size: 0.75rem;
      letter-spacing: 0.05em;
    }
    tr:hover td {
      background: var(--card-hover);
    }
    .highlight-pill {
      background: rgba(16, 185, 129, 0.15);
      color: var(--success);
      padding: 0.2rem 0.5rem;
      border-radius: 6px;
      font-weight: 600;
      font-size: 0.85rem;
    }
    /* Playground */
    .upload-box {
      border: 2px dashed #334155;
      border-radius: 10px;
      padding: 2.5rem 1.5rem;
      text-align: center;
      cursor: pointer;
      transition: all 0.2s ease;
      background: rgba(15, 23, 42, 0.5);
    }
    .upload-box:hover, .upload-box.dragover {
      border-color: var(--primary);
      background: rgba(56, 189, 248, 0.05);
    }
    .btn {
      background: var(--primary);
      color: #0b0f19;
      border: none;
      padding: 0.75rem 1.5rem;
      font-size: 0.95rem;
      font-weight: 600;
      border-radius: 8px;
      cursor: pointer;
      transition: background 0.2s ease;
      display: inline-flex;
      align-items: center;
      gap: 0.5rem;
      margin-top: 1rem;
    }
    .btn:hover { background: var(--primary-dark); color: #fff; }
    .btn:disabled { opacity: 0.5; cursor: not-allowed; }
    .results-grid {
      display: grid;
      grid-template-columns: 1fr 1fr;
      gap: 1.5rem;
      margin-top: 1.5rem;
    }
    @media (max-width: 768px) {
      .results-grid { grid-template-columns: 1fr; }
    }
    .model-card {
      background: #0f172a;
      border: 1px solid var(--card-border);
      border-radius: 8px;
      padding: 1.25rem;
    }
    .model-card h3 {
      font-size: 1.1rem;
      color: var(--primary);
      margin-bottom: 0.75rem;
    }
    .status-badge {
      display: inline-block;
      padding: 0.35rem 0.75rem;
      font-weight: 700;
      border-radius: 6px;
      font-size: 1rem;
      margin-top: 0.5rem;
    }
    .status-normal { background: rgba(16, 185, 129, 0.2); color: #34d399; }
    .status-pneumonia { background: rgba(239, 68, 68, 0.2); color: #f87171; }
    .footer {
      border-top: 1px solid var(--card-border);
      padding: 2.5rem 1.5rem;
      text-align: center;
      color: var(--text-muted);
      font-size: 0.9rem;
      background: #080c14;
      margin-top: 3rem;
    }
    .spinner {
      border: 3px solid rgba(255, 255, 255, 0.1);
      border-top: 3px solid var(--primary);
      border-radius: 50%;
      width: 20px;
      height: 20px;
      animation: spin 0.8s linear infinite;
      display: inline-block;
    }
    @keyframes spin { 0% { transform: rotate(0deg); } 100% { transform: rotate(360deg); } }
  </style>
</head>
<body>

  <header class="header">
    <span class="badge">Quantum Machine Learning API</span>
    <h1>Hybrid Quantum-Classical Chest X-Ray Classifier</h1>
    <p class="subtitle">
      Automated pneumonia detection combining pre-trained CheXNet DenseNet-121 visual features, 
      a supervised quantum bottleneck, and a Qiskit 2.x ZZFeatureMap quantum kernel classifier.
    </p>
  </header>

  <main class="container">

    <!-- Interactive Inference Demo -->
    <section class="card">
      <h2>Live Model Playground</h2>
      <p style="color: var(--text-muted); margin-bottom: 1rem;">
        Upload a chest X-ray image (JPEG/PNG) to evaluate with both the Classical RBF SVM and the Quantum Kernel SVM.
      </p>

      <div class="upload-box" id="dropArea" onclick="document.getElementById('fileInput').click()">
        <input type="file" id="fileInput" accept="image/png, image/jpeg" style="display: none;" onchange="handleFileSelect(this.files)">
        <svg width="40" height="40" fill="none" stroke="currentColor" stroke-width="1.5" viewBox="0 0 24 24" style="margin: 0 auto 0.75rem auto; color: var(--primary);">
          <path stroke-linecap="round" stroke-linejoin="round" d="M3 16.5v2.25A2.25 2.25 0 005.25 21h13.5A2.25 2.25 0 0021 18.75V16.5m-13.5-9L12 3m0 0l4.5 4.5M12 3v13.5"/>
        </svg>
        <p id="fileName" style="font-weight: 500;">Click to select or drag and drop a Chest X-Ray image here</p>
        <p style="font-size: 0.85rem; color: var(--text-muted); margin-top: 0.25rem;">Supports JPEG, PNG up to 16MB</p>
      </div>

      <div style="text-align: center;">
        <button id="classifyBtn" class="btn" onclick="submitPrediction()" disabled>
          <span>Run Hybrid Classification</span>
        </button>
      </div>

      <div id="resultsArea" style="display: none; margin-top: 1.5rem;">
        <div style="display: flex; justify-content: space-between; align-items: center; margin-bottom: 0.75rem;">
          <h3 style="font-size: 1.1rem; color: #fff;">Inference Results</h3>
          <span id="timeBadge" style="font-size: 0.85rem; color: var(--text-muted);"></span>
        </div>
        <div class="results-grid">
          <!-- Classical Result -->
          <div class="model-card">
            <h3>Classical Path (RBF SVM)</h3>
            <p style="font-size: 0.85rem; color: var(--text-muted);">CheXNet 1024-D &rarr; Bottleneck 8-D &rarr; Scikit-Learn RBF</p>
            <div id="classicalBadge" class="status-badge" style="margin: 1rem 0;">--</div>
            <p>Confidence: <strong id="classicalConf">--</strong></p>
            <p style="font-size: 0.85rem; color: var(--text-muted); margin-top: 0.5rem;" id="classicalProbs">--</p>
          </div>
          <!-- Quantum Result -->
          <div class="model-card">
            <h3>Quantum Path (ZZFeatureMap QSVC)</h3>
            <p style="font-size: 0.85rem; color: var(--text-muted);">CheXNet 1024-D &rarr; Bottleneck 8-D &rarr; Qiskit 2.x ZZKernel</p>
            <div id="quantumBadge" class="status-badge" style="margin: 1rem 0;">--</div>
            <p>Confidence: <strong id="quantumConf">--</strong></p>
            <p style="font-size: 0.85rem; color: var(--text-muted); margin-top: 0.5rem;" id="quantumMethod">Method: ZZFeatureMap + QSVC</p>
          </div>
        </div>
        <div id="agreementBox" style="margin-top: 1rem; padding: 0.85rem; border-radius: 8px; text-align: center; font-weight: 600;"></div>
      </div>
    </section>

    <!-- Architecture Section -->
    <section class="card">
      <h2>Pipeline Architecture</h2>
      <pre>
┌────────────────────────┐
│   Chest X-Ray Image    │  (Grayscale 224x224, Normalized [-1, 1])
└───────────┬────────────┘
            │
            ▼
┌────────────────────────┐
│  CheXNet DenseNet-121  │  (Pre-trained 121-layer CNN, feature pool &rarr; 1024-D)
└───────────┬────────────┘
            │
            ▼
┌────────────────────────┐
│ Supervised Bottleneck  │  (1024 &rarr; 256 &rarr; 64 &rarr; 8, Sigmoid &times; &pi; &rarr; [0, &pi;])
└───────────┬────────────┘
            │
      ┌─────┴──────────────────────────────┐
      │                                    │
      ▼                                    ▼
┌────────────────────────┐   ┌──────────────────────────────────────────┐
│     Classical Path     │   │               Quantum Path               │
│  Scikit-Learn RBF SVM  │   │   Qiskit 2.x ZZFeatureMap (8-qubits, d=2)│
│  Calibrated Probabilities │ │   FidelityQuantumKernel Evaluation       │
│  Prediction: NORMAL /  │   │   Precomputed SVC Decision Boundary      │
│              PNEUMONIA │   │   Prediction: NORMAL / PNEUMONIA         │
└────────────────────────┘   └──────────────────────────────────────────┘
      </pre>
    </section>

    <!-- Benchmark Results Table -->
    <section class="card">
      <h2>Cross-Validation Benchmark Summary</h2>
      <p style="color: var(--text-muted); margin-bottom: 1rem;">
        Grouped 5-fold cross-validation by patient ID to ensure leakage-free evaluation.
      </p>
      <div class="table-container">
        <table>
          <thead>
            <tr>
              <th>Model</th>
              <th>Dataset Size</th>
              <th>Accuracy</th>
              <th>AUC-ROC</th>
              <th>F1-Score</th>
              <th>Hinge Loss</th>
            </tr>
          </thead>
          <tbody>
            <tr>
              <td><strong>Classical SVM (Full)</strong></td>
              <td>5,863</td>
              <td><span class="highlight-pill">94.60% &plusmn; 0.71%</span></td>
              <td>95.68% &plusmn; 0.84%</td>
              <td>96.26% &plusmn; 0.51%</td>
              <td>0.342</td>
            </tr>
            <tr>
              <td><strong>Classical SVM (Subsample)</strong></td>
              <td>800</td>
              <td>91.88% &plusmn; 2.24%</td>
              <td>93.17% &plusmn; 2.19%</td>
              <td>91.91% &plusmn; 2.18%</td>
              <td>0.599</td>
            </tr>
            <tr>
              <td><strong>Quantum ZZFeatureMap (Ideal)</strong></td>
              <td>800</td>
              <td><span class="highlight-pill">91.75% &plusmn; 2.60%</span></td>
              <td>95.11% &plusmn; 1.84%</td>
              <td>91.70% &plusmn; 2.72%</td>
              <td>0.191</td>
            </tr>
            <tr>
              <td><strong>Quantum PauliFeatureMap (ZX)</strong></td>
              <td>800</td>
              <td>91.00% &plusmn; 2.42%</td>
              <td>94.65% &plusmn; 2.21%</td>
              <td>90.87% &plusmn; 2.44%</td>
              <td>0.222</td>
            </tr>
          </tbody>
        </table>
      </div>
    </section>

    <!-- API Reference & cURL Examples -->
    <section class="card">
      <h2>API Usage & Endpoints</h2>
      
      <p style="font-weight: 600; margin-top: 1rem; color: var(--primary);">1. Dual Prediction (Classical + Quantum)</p>
      <pre>curl -X POST -F "image=@chest_xray.jpeg" http://localhost:8080/predict</pre>
      
      <p style="font-weight: 600; margin-top: 1rem; color: var(--primary);">2. Classical Only (High Speed)</p>
      <pre>curl -X POST -F "image=@chest_xray.jpeg" http://localhost:8080/predict/classical</pre>

      <p style="font-weight: 600; margin-top: 1rem; color: var(--primary);">3. Quantum Only (ZZFeatureMap QSVC)</p>
      <pre>curl -X POST -F "image=@chest_xray.jpeg" http://localhost:8080/predict/quantum</pre>

      <p style="font-weight: 600; margin-top: 1rem; color: var(--primary);">4. Health Check</p>
      <pre>curl -X GET http://localhost:8080/health</pre>
    </section>

  </main>

  <footer class="footer">
    CheXNet + Supervised Bottleneck + QSVC | Qiskit 2.x
  </footer>

  <script>
    let selectedFile = null;

    function handleFileSelect(files) {
      if (!files || files.length === 0) return;
      selectedFile = files[0];
      document.getElementById('fileName').innerText = 'Selected: ' + selectedFile.name + ' (' + (selectedFile.size / 1024).toFixed(1) + ' KB)';
      document.getElementById('classifyBtn').disabled = false;
    }

    const dropArea = document.getElementById('dropArea');
    ['dragenter', 'dragover'].forEach(name => {
      dropArea.addEventListener(name, (e) => { e.preventDefault(); dropArea.classList.add('dragover'); }, false);
    });
    ['dragleave', 'drop'].forEach(name => {
      dropArea.addEventListener(name, (e) => { e.preventDefault(); dropArea.classList.remove('dragover'); }, false);
    });
    dropArea.addEventListener('drop', (e) => {
      const dt = e.dataTransfer;
      handleFileSelect(dt.files);
    });

    async function submitPrediction() {
      if (!selectedFile) return;

      const btn = document.getElementById('classifyBtn');
      btn.disabled = true;
      btn.innerHTML = '<span class="spinner"></span> <span>Running Inference...</span>';
      document.getElementById('resultsArea').style.display = 'none';

      const formData = new FormData();
      formData.append('image', selectedFile);

      try {
        const response = await fetch('/predict', {
          method: 'POST',
          body: formData
        });
        const data = await response.json();

        if (!response.ok) {
          alert('Prediction failed: ' + (data.error || 'Unknown error'));
          return;
        }

        // Populate results
        document.getElementById('resultsArea').style.display = 'block';
        document.getElementById('timeBadge').innerText = 'Inference Time: ' + data.processing_time_ms + ' ms';

        // Classical
        const cBadge = document.getElementById('classicalBadge');
        cBadge.innerText = data.classical.prediction;
        cBadge.className = 'status-badge ' + (data.classical.prediction === 'PNEUMONIA' ? 'status-pneumonia' : 'status-normal');
        document.getElementById('classicalConf').innerText = (data.classical.confidence * 100).toFixed(1) + '%';
        document.getElementById('classicalProbs').innerText = 'Normal: ' + (data.classical.probabilities.NORMAL * 100).toFixed(1) + '% | Pneumonia: ' + (data.classical.probabilities.PNEUMONIA * 100).toFixed(1) + '%';

        // Quantum
        const qBadge = document.getElementById('quantumBadge');
        qBadge.innerText = data.quantum.prediction;
        qBadge.className = 'status-badge ' + (data.quantum.prediction === 'PNEUMONIA' ? 'status-pneumonia' : 'status-normal');
        document.getElementById('quantumConf').innerText = (data.quantum.confidence * 100).toFixed(1) + '%';
        document.getElementById('quantumMethod').innerText = 'Method: ' + data.quantum.method;

        // Agreement
        const agreeBox = document.getElementById('agreementBox');
        if (data.agreement) {
          agreeBox.style.background = 'rgba(16, 185, 129, 0.15)';
          agreeBox.style.color = '#34d399';
          agreeBox.innerText = '✓ Models Agree on Diagnosis: ' + data.classical.prediction;
        } else {
          agreeBox.style.background = 'rgba(245, 158, 11, 0.15)';
          agreeBox.style.color = '#fbbf24';
          agreeBox.innerText = '⚠ Models Diverge: Classical suggests ' + data.classical.prediction + ', Quantum suggests ' + data.quantum.prediction;
        }

      } catch (err) {
        alert('Request error: ' + err.message);
      } finally {
        btn.disabled = false;
        btn.innerHTML = '<span>Run Hybrid Classification</span>';
      }
    }
  </script>
</body>
</html>
"""


@app.route("/", methods=["GET"])
def index():
    """Serves the project landing page with architecture diagram and usage instructions."""
    return render_template_string(LANDING_HTML)


# =============================================================================
# Main Entry Point
# =============================================================================
if __name__ == "__main__":
    port = int(os.environ.get("PORT", 7860))
    logger.info("Starting Flask application server on port %d...", port)
    app.run(host="0.0.0.0", port=port, debug=False)
