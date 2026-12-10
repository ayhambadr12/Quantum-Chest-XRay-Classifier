#!/usr/bin/env python3
"""
Hybrid Quantum-Classical Chest X-Ray Classifier - Research Prototype Interface & Flask API.
Deployed on Google Cloud Run with Gunicorn.

Inference Pipeline (Strict 3-Pool Leak-Free Architecture):
Chest X-Ray -> TorchXRayVision densenet121-res224-all (1024-D)
            -> Supervised Neural Bottleneck (1024 -> 256 -> 64 -> 8, [0, pi])
            -> Dual Calibrated Inference:
               1. Classical SVM (RBF Kernel, C=100, gamma=0.001 + Platt Calibration)
               2. Quantum SVM (ZZFeatureMap reps=2, alpha=0.5, linear + Simulated Statevector Fidelity Kernel + Platt Calibration)
"""

import os
import sys
import time
import json
import logging
from pathlib import Path
from typing import Dict, Any

from PIL import Image
from flask import Flask, request, jsonify, render_template_string, send_file

# Ensure project root / deploy directory is in sys.path
DEPLOY_DIR = Path(__file__).resolve().parent
ROOT = DEPLOY_DIR.parent
for p in (str(DEPLOY_DIR), str(ROOT)):
    if p not in sys.path:
        sys.path.insert(0, p)

try:
    from deploy.inference import Predictor
except ImportError:
    from inference import Predictor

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


# Initialize Predictor lazily or on startup
MODELS_DIR = DEPLOY_DIR / "models"
logger.info("Initializing Predictor from %s...", MODELS_DIR)
predictor = None
try:
    predictor = Predictor(MODELS_DIR)
    logger.info("Predictor initialized successfully.")
except Exception as e:
    logger.error("Failed to initialize Predictor: %s", e)


# =============================================================================
# Preset Samples Endpoint
# =============================================================================
@app.route("/sample/<sample_type>", methods=["GET"])
def get_sample(sample_type):
    """Provides curated sample chest X-rays for instant one-click UI evaluation."""
    samples = {
        "normal": DEPLOY_DIR / "samples/normal.jpeg",
        "bacterial": DEPLOY_DIR / "samples/bacterial.jpeg",
        "viral": DEPLOY_DIR / "samples/viral.jpeg",
    }
    path = samples.get(sample_type.lower())
    if path and path.exists():
        return send_file(path, mimetype="image/jpeg")
    return jsonify({"error": f"Sample '{sample_type}' not found."}), 404


# =============================================================================
# API Endpoints
# =============================================================================
@app.route("/health", methods=["GET"])
def health():
    """Health check endpoint for container liveness and monitoring probes."""
    ready = predictor is not None
    info = predictor.info if ready else {}
    q_info = info.get("quantum", {})
    pools_info = info.get("pools", {})
    return jsonify({
        "status": "healthy" if ready else "degraded",
        "models_loaded": ready,
        "device": str(getattr(predictor, "device", "cpu")),
        "pool_b_train_vectors": q_info.get("n_train", pools_info.get("pool_b", 0)),
        "pool_a_images": pools_info.get("pool_a_images", 0),
        "pool_c_images": pools_info.get("pool_c", 0),
        "quantum_feature_map": (
            f"{q_info.get('map', 'ZZ')}FeatureMap "
            f"(n={info.get('bottleneck_dim', 8)}, reps={q_info.get('reps', 2)}, "
            f"{q_info.get('entanglement', 'linear')}, simulated)"
        ),
        "feature_extractor": "TorchXRayVision densenet121-res224-all",
    }), 200


@app.route("/predict", methods=["POST"])
def predict():
    """
    Dual inference endpoint: runs both Classical RBF SVM and Quantum ZZFeatureMap QSVC.
    Accepts: multipart/form-data with file field 'image'.
    """
    start_time = time.time()

    if predictor is None:
        return jsonify({"error": "Predictor is not initialized on server."}), 503

    if "image" not in request.files:
        return jsonify({"error": "No image file provided in request. Expected form-data field 'image'."}), 400

    image_file = request.files["image"]
    if image_file.filename == "":
        return jsonify({"error": "Empty filename provided in upload."}), 400

    try:
        img = Image.open(image_file.stream).convert("RGB")
        res = predictor.predict_image(img)
        elapsed_ms = int(round((time.time() - start_time) * 1000))

        q = res["quantum"]
        r = res["rbf"]
        q_prob = q["probability_pneumonia"]
        r_prob = r["probability_pneumonia"]

        # Calculate ambiguity / uncertainty metric: 1.0 - 2.0 * |P - 0.5|
        # 0.0 means 100% certain (P=1.0 or 0.0), 1.0 means maximal uncertainty (P=0.50)
        q_uncertainty = round(float(1.0 - 2.0 * abs(q_prob - 0.5)), 4)
        r_uncertainty = round(float(1.0 - 2.0 * abs(r_prob - 0.5)), 4)

        q_conf = round(q_prob if q["label"] == "PNEUMONIA" else (1.0 - q_prob), 4)
        r_conf = round(r_prob if r["label"] == "PNEUMONIA" else (1.0 - r_prob), 4)

        response_data = {
            "classical": {
                "prediction": r["label"],
                "confidence": float(r_conf),
                "probabilities": {
                    "NORMAL": float(round(1.0 - r_prob, 4)),
                    "PNEUMONIA": float(round(r_prob, 4)),
                },
                "decision_margin": float(round(r["decision"], 4)),
                "uncertainty": float(r_uncertainty),
            },
            "quantum": {
                "prediction": q["label"],
                "confidence": float(q_conf),
                "probabilities": {
                    "NORMAL": float(round(1.0 - q_prob, 4)),
                    "PNEUMONIA": float(round(q_prob, 4)),
                },
                "method": f"ZZFeatureMap (reps={predictor.info['quantum']['reps']}, alpha={predictor.alpha}) + QSVC",
                "decision_margin": float(round(q["decision"], 4)),
                "uncertainty": float(q_uncertainty),
            },
            "agreement": bool(res["models_agree"]),
            "processing_time_ms": elapsed_ms,
            "disclaimer": res.get("disclaimer", ""),
        }
        return jsonify(response_data), 200

    except ValueError as ve:
        return jsonify({"error": str(ve)}), 400
    except Exception as e:
        logger.exception("Unexpected error during dual inference: %s", e)
        return jsonify({"error": f"Internal inference error: {str(e)}"}), 500


@app.route("/predict/classical", methods=["POST"])
def predict_classical():
    """Fast classical-only inference endpoint."""
    start_time = time.time()
    if predictor is None:
        return jsonify({"error": "Predictor is not initialized on server."}), 503

    if "image" not in request.files:
        return jsonify({"error": "No image file provided in request. Expected form-data field 'image'."}), 400

    image_file = request.files["image"]
    if image_file.filename == "":
        return jsonify({"error": "Empty filename provided in upload."}), 400

    try:
        img = Image.open(image_file.stream).convert("RGB")
        res = predictor.predict_image(img)
        elapsed_ms = int(round((time.time() - start_time) * 1000))
        r = res["rbf"]
        r_prob = r["probability_pneumonia"]
        r_conf = round(r_prob if r["label"] == "PNEUMONIA" else (1.0 - r_prob), 4)

        response_data = {
            "classical": {
                "prediction": r["label"],
                "confidence": float(r_conf),
                "probabilities": {
                    "NORMAL": float(round(1.0 - r_prob, 4)),
                    "PNEUMONIA": float(round(r_prob, 4)),
                },
                "decision_margin": float(round(r["decision"], 4)),
                "uncertainty": float(round(1.0 - 2.0 * abs(r_prob - 0.5), 4)),
            },
            "processing_time_ms": elapsed_ms,
            "disclaimer": res.get("disclaimer", ""),
        }
        return jsonify(response_data), 200

    except ValueError as ve:
        return jsonify({"error": str(ve)}), 400
    except Exception as e:
        logger.exception("Unexpected error during classical inference: %s", e)
        return jsonify({"error": f"Internal inference error: {str(e)}"}), 500


@app.route("/predict/quantum", methods=["POST"])
def predict_quantum():
    """Quantum-only inference endpoint."""
    start_time = time.time()
    if predictor is None:
        return jsonify({"error": "Predictor is not initialized on server."}), 503

    if "image" not in request.files:
        return jsonify({"error": "No image file provided in request. Expected form-data field 'image'."}), 400

    image_file = request.files["image"]
    if image_file.filename == "":
        return jsonify({"error": "Empty filename provided in upload."}), 400

    try:
        img = Image.open(image_file.stream).convert("RGB")
        res = predictor.predict_image(img)
        elapsed_ms = int(round((time.time() - start_time) * 1000))
        q = res["quantum"]
        q_prob = q["probability_pneumonia"]
        q_conf = round(q_prob if q["label"] == "PNEUMONIA" else (1.0 - q_prob), 4)

        response_data = {
            "quantum": {
                "prediction": q["label"],
                "confidence": float(q_conf),
                "probabilities": {
                    "NORMAL": float(round(1.0 - q_prob, 4)),
                    "PNEUMONIA": float(round(q_prob, 4)),
                },
                "method": f"ZZFeatureMap (reps={predictor.info['quantum']['reps']}, alpha={predictor.alpha}) + QSVC",
                "decision_margin": float(round(q["decision"], 4)),
                "uncertainty": float(round(1.0 - 2.0 * abs(q_prob - 0.5), 4)),
            },
            "processing_time_ms": elapsed_ms,
            "disclaimer": res.get("disclaimer", ""),
        }
        return jsonify(response_data), 200

    except ValueError as ve:
        return jsonify({"error": str(ve)}), 400
    except Exception as e:
        logger.exception("Unexpected error during quantum inference: %s", e)
        return jsonify({"error": f"Internal inference error: {str(e)}"}), 500


# =============================================================================
# Professional UI Template (HTML/CSS/JS)
# =============================================================================
LANDING_HTML = r"""
<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8">
  <meta name="viewport" content="width=device-width, initial-scale=1.0">
  <title>Hybrid Quantum-Classical Chest X-Ray Research Prototype</title>
  <link rel="preconnect" href="https://fonts.googleapis.com">
  <link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
  <link href="https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@300;400;500;600;700;800&family=JetBrains+Mono:wght@400;500;600&display=swap" rel="stylesheet">
  <style>
    :root {
      --bg-base: #06090e;
      --bg-surface: #0c121d;
      --bg-card: #111a29;
      --bg-card-subtle: #162235;
      --border-subtle: rgba(255, 255, 255, 0.08);
      --border-focus: #06b6d4;
      --primary: #06b6d4;
      --primary-hover: #0891b2;
      --primary-glow: rgba(6, 182, 212, 0.25);
      --secondary: #6366f1;
      --text-main: #f8fafc;
      --text-muted: #94a3b8;
      --text-dim: #64748b;
      --normal-color: #10b981;
      --normal-bg: rgba(16, 185, 129, 0.12);
      --pneumonia-color: #f43f5e;
      --pneumonia-bg: rgba(244, 63, 94, 0.12);
      --warning-color: #f59e0b;
      --warning-bg: rgba(245, 158, 11, 0.12);
      --radius-sm: 8px;
      --radius-md: 12px;
      --radius-lg: 16px;
    }

    * { box-sizing: border-box; margin: 0; padding: 0; }

    body {
      font-family: 'Plus Jakarta Sans', -apple-system, sans-serif;
      background-color: var(--bg-base);
      color: var(--text-main);
      line-height: 1.6;
      min-height: 100vh;
      display: flex;
      flex-direction: column;
    }

    /* Top Navigation Bar */
    .navbar {
      background: rgba(12, 18, 29, 0.85);
      backdrop-filter: blur(16px);
      border-bottom: 1px solid var(--border-subtle);
      position: sticky;
      top: 0;
      z-index: 100;
      padding: 0.85rem 2rem;
      display: flex;
      justify-content: space-between;
      align-items: center;
    }

    .brand {
      display: flex;
      align-items: center;
      gap: 0.85rem;
      text-decoration: none;
      color: var(--text-main);
    }

    .brand-icon {
      width: 38px;
      height: 38px;
      border-radius: 10px;
      background: linear-gradient(135deg, #06b6d4 0%, #6366f1 100%);
      display: flex;
      align-items: center;
      justify-content: center;
      box-shadow: 0 0 20px var(--primary-glow);
    }

    .brand-icon svg {
      width: 22px;
      height: 22px;
      stroke: #fff;
    }

    .brand-title {
      font-weight: 700;
      font-size: 1.05rem;
      letter-spacing: -0.01em;
    }

    .brand-tag {
      font-size: 0.7rem;
      text-transform: uppercase;
      letter-spacing: 0.08em;
      color: var(--primary);
      font-weight: 700;
    }

    .nav-status {
      display: flex;
      align-items: center;
      gap: 1.5rem;
    }

    .status-pill {
      display: inline-flex;
      align-items: center;
      gap: 0.5rem;
      padding: 0.35rem 0.85rem;
      background: rgba(6, 182, 212, 0.1);
      border: 1px solid rgba(6, 182, 212, 0.3);
      border-radius: 9999px;
      font-size: 0.8rem;
      font-weight: 600;
      color: var(--primary);
    }

    .status-pulse {
      width: 7px;
      height: 7px;
      border-radius: 50%;
      background: #10b981;
      box-shadow: 0 0 8px #10b981;
    }

    /* Tab Controls */
    .tabs-bar {
      display: flex;
      gap: 0.5rem;
      background: var(--bg-surface);
      border-bottom: 1px solid var(--border-subtle);
      padding: 0.5rem 2rem 0;
      overflow-x: auto;
    }

    .tab-btn {
      background: transparent;
      border: none;
      color: var(--text-muted);
      padding: 0.75rem 1.25rem;
      font-size: 0.9rem;
      font-weight: 600;
      font-family: inherit;
      cursor: pointer;
      border-bottom: 2px solid transparent;
      transition: all 0.2s ease;
      display: inline-flex;
      align-items: center;
      gap: 0.5rem;
    }

    .tab-btn:hover {
      color: var(--text-main);
    }

    .tab-btn.active {
      color: var(--primary);
      border-bottom-color: var(--primary);
      background: rgba(6, 182, 212, 0.05);
      border-radius: 8px 8px 0 0;
    }

    /* Main Container */
    .main-content {
      max-width: 1280px;
      width: 100%;
      margin: 0 auto;
      padding: 2.5rem 1.5rem;
      flex: 1;
    }

    .tab-panel {
      display: none;
    }

    .tab-panel.active {
      display: block;
      animation: fadeIn 0.3s ease;
    }

    @keyframes fadeIn {
      from { opacity: 0; transform: translateY(6px); }
      to { opacity: 1; transform: translateY(0); }
    }

    /* Grid Layout for Playground */
    .workspace-grid {
      display: grid;
      grid-template-columns: 440px 1fr;
      gap: 2rem;
      align-items: start;
    }

    @media (max-width: 1024px) {
      .workspace-grid { grid-template-columns: 1fr; }
    }

    /* Cards */
    .card {
      background: var(--bg-card);
      border: 1px solid var(--border-subtle);
      border-radius: var(--radius-lg);
      padding: 1.75rem;
      box-shadow: 0 10px 30px -10px rgba(0, 0, 0, 0.5);
    }

    .card-header {
      margin-bottom: 1.25rem;
    }

    .card-title {
      font-size: 1.2rem;
      font-weight: 700;
      color: #fff;
      display: flex;
      align-items: center;
      gap: 0.5rem;
    }

    .card-subtitle {
      font-size: 0.85rem;
      color: var(--text-muted);
      margin-top: 0.25rem;
    }

    /* Preset Chips */
    .presets-container {
      margin-bottom: 1.25rem;
    }

    .presets-label {
      font-size: 0.75rem;
      text-transform: uppercase;
      letter-spacing: 0.06em;
      color: var(--text-dim);
      font-weight: 700;
      margin-bottom: 0.5rem;
      display: block;
    }

    .preset-chips {
      display: flex;
      gap: 0.5rem;
      flex-wrap: wrap;
    }

    .chip-btn {
      background: var(--bg-card-subtle);
      border: 1px solid var(--border-subtle);
      border-radius: var(--radius-sm);
      color: var(--text-main);
      padding: 0.4rem 0.75rem;
      font-size: 0.8rem;
      font-weight: 500;
      cursor: pointer;
      transition: all 0.2s ease;
      display: inline-flex;
      align-items: center;
      gap: 0.4rem;
      font-family: inherit;
    }

    .chip-btn:hover {
      border-color: var(--primary);
      background: rgba(6, 182, 212, 0.1);
      color: var(--primary);
    }

    /* Dropzone */
    .dropzone {
      border: 2px dashed rgba(255, 255, 255, 0.15);
      border-radius: var(--radius-md);
      padding: 2.25rem 1.5rem;
      text-align: center;
      cursor: pointer;
      transition: all 0.25s ease;
      background: rgba(12, 18, 29, 0.4);
      position: relative;
    }

    .dropzone:hover, .dropzone.dragover {
      border-color: var(--primary);
      background: rgba(6, 182, 212, 0.05);
      box-shadow: 0 0 25px rgba(6, 182, 212, 0.15);
    }

    .dropzone-icon {
      width: 48px;
      height: 48px;
      margin: 0 auto 0.75rem;
      color: var(--primary);
    }

    .preview-container {
      display: none;
      position: relative;
      margin-top: 1rem;
      border-radius: var(--radius-md);
      overflow: hidden;
      border: 1px solid var(--border-subtle);
      background: #000;
    }

    .preview-image {
      width: 100%;
      max-height: 260px;
      object-fit: contain;
      display: block;
    }

    .preview-overlay {
      position: absolute;
      bottom: 0;
      left: 0;
      right: 0;
      background: linear-gradient(to top, rgba(0, 0, 0, 0.85), transparent);
      padding: 0.75rem 1rem;
      display: flex;
      justify-content: space-between;
      align-items: center;
      font-size: 0.8rem;
      color: #e2e8f0;
    }

    .clear-btn {
      background: rgba(239, 68, 68, 0.2);
      border: 1px solid rgba(239, 68, 68, 0.4);
      color: #f87171;
      padding: 0.25rem 0.6rem;
      border-radius: 6px;
      font-size: 0.75rem;
      font-weight: 600;
      cursor: pointer;
    }

    .action-btn {
      width: 100%;
      background: linear-gradient(135deg, #06b6d4 0%, #0284c7 100%);
      color: #ffffff;
      border: none;
      border-radius: var(--radius-md);
      padding: 0.85rem 1.5rem;
      font-size: 0.95rem;
      font-weight: 700;
      font-family: inherit;
      cursor: pointer;
      transition: all 0.2s ease;
      display: flex;
      align-items: center;
      justify-content: center;
      gap: 0.6rem;
      margin-top: 1.25rem;
      box-shadow: 0 4px 20px rgba(6, 182, 212, 0.3);
    }

    .action-btn:hover {
      box-shadow: 0 6px 25px rgba(6, 182, 212, 0.5);
      transform: translateY(-1px);
    }

    .action-btn:disabled {
      opacity: 0.4;
      cursor: not-allowed;
      transform: none;
      box-shadow: none;
    }

    /* Empty State */
    .empty-state {
      text-align: center;
      padding: 4.5rem 2rem;
      border: 1px dashed var(--border-subtle);
      border-radius: var(--radius-lg);
      background: rgba(12, 18, 29, 0.3);
    }

    .empty-icon {
      width: 56px;
      height: 56px;
      color: var(--text-dim);
      margin: 0 auto 1rem;
    }

    /* Results Header Banner */
    .results-banner {
      background: var(--bg-card-subtle);
      border: 1px solid var(--border-subtle);
      border-radius: var(--radius-md);
      padding: 1rem 1.25rem;
      display: flex;
      justify-content: space-between;
      align-items: center;
      margin-bottom: 1.5rem;
    }

    .results-badge {
      display: inline-flex;
      align-items: center;
      gap: 0.5rem;
      font-size: 0.85rem;
      font-weight: 600;
      color: var(--primary);
    }

    .results-latency {
      font-family: 'JetBrains Mono', monospace;
      font-size: 0.82rem;
      color: var(--text-muted);
    }

    /* Agreement Banner */
    .agreement-card {
      border-radius: var(--radius-md);
      padding: 1.25rem 1.5rem;
      margin-bottom: 1.5rem;
      display: flex;
      align-items: flex-start;
      gap: 1rem;
    }

    .agreement-card.agree {
      background: var(--normal-bg);
      border: 1px solid rgba(16, 185, 129, 0.3);
      color: #34d399;
    }

    .agreement-card.diverge {
      background: var(--warning-bg);
      border: 1px solid rgba(245, 158, 11, 0.35);
      color: #fbbf24;
    }

    .agreement-icon {
      width: 24px;
      height: 24px;
      flex-shrink: 0;
      margin-top: 2px;
    }

    .agreement-title {
      font-weight: 700;
      font-size: 1rem;
      margin-bottom: 0.25rem;
    }

    .agreement-desc {
      font-size: 0.85rem;
      color: var(--text-main);
      line-height: 1.5;
    }

    /* Dual Cards Grid */
    .dual-models-grid {
      display: grid;
      grid-template-columns: 1fr 1fr;
      gap: 1.5rem;
    }

    @media (max-width: 680px) {
      .dual-models-grid { grid-template-columns: 1fr; }
    }

    .model-box {
      background: var(--bg-surface);
      border: 1px solid var(--border-subtle);
      border-radius: var(--radius-md);
      padding: 1.5rem;
      position: relative;
      overflow: hidden;
    }

    .model-box.quantum {
      border-top: 3px solid var(--primary);
    }

    .model-box.classical {
      border-top: 3px solid var(--secondary);
    }

    .model-box-header {
      display: flex;
      justify-content: space-between;
      align-items: baseline;
      margin-bottom: 1rem;
    }

    .model-name {
      font-size: 1rem;
      font-weight: 700;
      color: #fff;
    }

    .model-type-pill {
      font-size: 0.72rem;
      font-family: 'JetBrains Mono', monospace;
      padding: 0.2rem 0.5rem;
      border-radius: 4px;
      background: var(--bg-card-subtle);
      color: var(--text-muted);
    }

    .diagnosis-badge {
      display: inline-block;
      padding: 0.4rem 0.9rem;
      border-radius: var(--radius-sm);
      font-weight: 800;
      font-size: 1.15rem;
      letter-spacing: 0.02em;
      margin-bottom: 1rem;
    }

    .diagnosis-badge.NORMAL {
      background: var(--normal-bg);
      color: var(--normal-color);
      border: 1px solid rgba(16, 185, 129, 0.3);
    }

    .diagnosis-badge.PNEUMONIA {
      background: var(--pneumonia-bg);
      color: var(--pneumonia-color);
      border: 1px solid rgba(244, 63, 94, 0.3);
    }

    .prob-bar-container {
      margin-top: 1rem;
    }

    .prob-labels {
      display: flex;
      justify-content: space-between;
      font-size: 0.8rem;
      font-weight: 600;
      margin-bottom: 0.4rem;
    }

    .prob-bar-bg {
      height: 10px;
      background: rgba(255, 255, 255, 0.08);
      border-radius: 9999px;
      overflow: hidden;
      display: flex;
    }

    .prob-bar-normal {
      background: var(--normal-color);
      height: 100%;
      transition: width 0.6s cubic-bezier(0.16, 1, 0.3, 1);
    }

    .prob-bar-pneumonia {
      background: var(--pneumonia-color);
      height: 100%;
      transition: width 0.6s cubic-bezier(0.16, 1, 0.3, 1);
    }

    .model-meta-table {
      margin-top: 1.25rem;
      width: 100%;
      font-size: 0.8rem;
      border-collapse: collapse;
    }

    .model-meta-table td {
      padding: 0.35rem 0;
      border-bottom: 1px solid rgba(255, 255, 255, 0.05);
    }

    .model-meta-table td:last-child {
      text-align: right;
      font-family: 'JetBrains Mono', monospace;
      color: var(--text-main);
    }

    .model-meta-table td:first-child {
      color: var(--text-dim);
    }

    /* Uncertainty Meter */
    .uncertainty-meter {
      margin-top: 1.5rem;
      background: var(--bg-surface);
      border: 1px solid var(--border-subtle);
      border-radius: var(--radius-md);
      padding: 1rem 1.25rem;
    }

    .uncertainty-header {
      display: flex;
      justify-content: space-between;
      font-size: 0.85rem;
      font-weight: 600;
      margin-bottom: 0.5rem;
    }

    .uncertainty-bar-bg {
      height: 6px;
      background: rgba(255, 255, 255, 0.08);
      border-radius: 9999px;
      overflow: hidden;
    }

    .uncertainty-bar-fill {
      height: 100%;
      background: linear-gradient(90deg, #10b981 0%, #f59e0b 60%, #ef4444 100%);
      transition: width 0.6s ease;
    }

    /* Clinical Disclaimer Box */
    .disclaimer-card {
      margin-top: 1.5rem;
      padding: 1rem 1.25rem;
      border-radius: var(--radius-md);
      background: rgba(148, 163, 184, 0.06);
      border: 1px solid rgba(148, 163, 184, 0.15);
      color: var(--text-muted);
      font-size: 0.82rem;
      line-height: 1.5;
    }

    /* Benchmark Table */
    .table-wrapper {
      overflow-x: auto;
      border-radius: var(--radius-md);
      border: 1px solid var(--border-subtle);
      margin-top: 1rem;
    }

    table {
      width: 100%;
      border-collapse: collapse;
      text-align: left;
      font-size: 0.88rem;
    }

    th {
      background: var(--bg-card-subtle);
      color: var(--text-muted);
      font-size: 0.75rem;
      font-weight: 700;
      text-transform: uppercase;
      letter-spacing: 0.06em;
      padding: 0.85rem 1rem;
      border-bottom: 1px solid var(--border-subtle);
    }

    td {
      padding: 0.85rem 1rem;
      border-bottom: 1px solid var(--border-subtle);
      color: var(--text-main);
    }

    tr:hover td {
      background: rgba(255, 255, 255, 0.02);
    }

    .metric-pill {
      background: rgba(6, 182, 212, 0.15);
      color: var(--primary);
      padding: 0.2rem 0.5rem;
      border-radius: 6px;
      font-family: 'JetBrains Mono', monospace;
      font-weight: 600;
      font-size: 0.8rem;
    }

    /* Code Snippets */
    pre {
      background: #020617;
      border: 1px solid var(--border-subtle);
      border-radius: var(--radius-md);
      padding: 1.25rem;
      overflow-x: auto;
      font-family: 'JetBrains Mono', monospace;
      font-size: 0.85rem;
      color: #e2e8f0;
      line-height: 1.5;
      margin-top: 0.75rem;
    }

    /* Spinner */
    .spinner {
      border: 2px solid rgba(255, 255, 255, 0.2);
      border-top: 2px solid #fff;
      border-radius: 50%;
      width: 18px;
      height: 18px;
      animation: spin 0.8s linear infinite;
    }

    @keyframes spin { 0% { transform: rotate(0deg); } 100% { transform: rotate(360deg); } }

    /* Footer */
    .footer {
      border-top: 1px solid var(--border-subtle);
      padding: 2rem 1.5rem;
      text-align: center;
      color: var(--text-dim);
      font-size: 0.85rem;
      background: var(--bg-surface);
      margin-top: auto;
    }
  </style>
</head>
<body>

  <!-- Navigation -->
  <header class="navbar">
    <a href="/" class="brand">
      <div class="brand-icon">
        <svg fill="none" viewBox="0 0 24 24" stroke-width="2">
          <circle cx="12" cy="12" r="3" fill="#fff"/>
          <ellipse cx="12" cy="12" rx="9" ry="4" transform="rotate(30 12 12)"/>
          <ellipse cx="12" cy="12" rx="9" ry="4" transform="rotate(-30 12 12)"/>
        </svg>
      </div>
      <div>
        <div class="brand-title">Q-ChestXRay <span style="font-weight: 400; color: var(--text-muted);">Research</span></div>
        <div class="brand-tag">Hybrid Quantum-Classical Prototype</div>
      </div>
    </a>
    <div class="nav-status">
      <div class="status-pill">
        <span class="status-pulse"></span>
        <span>Engine Active • 8-Qubit Simulated Statevector Kernel</span>
      </div>
    </div>
  </header>

  <!-- Tabs Navigation -->
  <nav class="tabs-bar">
    <button class="tab-btn active" onclick="switchTab('playground')">
      <svg width="16" height="16" fill="none" stroke="currentColor" stroke-width="2" viewBox="0 0 24 24"><path stroke-linecap="round" stroke-linejoin="round" d="M9 17.25v1.007a3 3 0 01-.879 2.122L7.5 21h9l-.621-.621A3 3 0 0115 18.257V17.25m6-12V15a2.25 2.25 0 01-2.25 2.25H5.25A2.25 2.25 0 013 15V5.25m18 0A2.25 2.25 0 0018.75 3H5.25A2.25 2.25 0 003 5.25m18 0V12a2.25 2.25 0 01-2.25 2.25H5.25A2.25 2.25 0 013 12V5.25"/></svg>
      <span>Model Playground</span>
    </button>
    <button class="tab-btn" onclick="switchTab('benchmark')">
      <svg width="16" height="16" fill="none" stroke="currentColor" stroke-width="2" viewBox="0 0 24 24"><path stroke-linecap="round" stroke-linejoin="round" d="M3 13.125C3 12.504 3.504 12 4.125 12h2.25c.621 0 1.125.504 1.125 1.125v6.75C7.5 20.496 6.996 21 6.375 21h-2.25A1.125 1.125 0 013 19.875v-6.75zM9.75 8.625c0-.621.504-1.125 1.125-1.125h2.25c.621 0 1.125.504 1.125 1.125v11.25c0 .621-.504 1.125-1.125 1.125h-2.25a1.125 1.125 0 01-1.125-1.125V8.625zM16.5 4.125c0-.621.504-1.125 1.125-1.125h2.25C20.496 3 21 3.504 21 4.125v15.75c0 .621-.504 1.125-1.125 1.125h-2.25a1.125 1.125 0 01-1.125-1.125V4.125z"/></svg>
      <span>Held-Out Benchmark (5 Seeds)</span>
    </button>
    <button class="tab-btn" onclick="switchTab('guidance')">
      <svg width="16" height="16" fill="none" stroke="currentColor" stroke-width="2" viewBox="0 0 24 24"><path stroke-linecap="round" stroke-linejoin="round" d="M11.25 11.25l.041-.02a.75.75 0 011.063.852l-.708 2.836a.75.75 0 001.063.853l.041-.021M21 12a9 9 0 11-18 0 9 9 0 0118 0zm-9-3.75h.008v.008H12V8.25z"/></svg>
      <span>Model Behavior & OOD Guide</span>
    </button>
    <button class="tab-btn" onclick="switchTab('api')">
      <svg width="16" height="16" fill="none" stroke="currentColor" stroke-width="2" viewBox="0 0 24 24"><path stroke-linecap="round" stroke-linejoin="round" d="M17.25 6.75L22.5 12l-5.25 5.25m-10.5 0L1.5 12l5.25-5.25m7.5-3l-4.5 16.5"/></svg>
      <span>REST API & Integration</span>
    </button>
  </nav>

  <!-- Main Container -->
  <main class="main-content">

    <!-- Persistent Research Disclaimer -->
    <div class="disclaimer-card" style="margin-top: 0; margin-bottom: 1.5rem; border-color: rgba(245, 158, 11, 0.35); background: rgba(245, 158, 11, 0.08); color: #fcd34d;">
      <strong>Research Prototype Notice:</strong> This is a research prototype, not a medical device. Models were trained on a balanced pediatric chest X-ray dataset; calibrated probabilities are valid for 50% prevalence only, and the quantum model is evaluated via classical statevector simulation.
    </div>

    <!-- TAB 1: MODEL PLAYGROUND -->
    <div id="tab-playground" class="tab-panel active">
      <div class="workspace-grid">
        
        <!-- Left: Upload & Presets -->
        <div class="card">
          <div class="card-header">
            <h2 class="card-title">Patient Radiograph</h2>
            <p class="card-subtitle">Upload a DICOM/JPEG radiograph or select a verified pediatric test sample.</p>
          </div>

          <!-- Quick Presets -->
          <div class="presets-container">
            <span class="presets-label">1-Click Test Presets</span>
            <div class="preset-chips">
              <button class="chip-btn" onclick="loadSamplePreset('normal')">
                <span style="color: var(--normal-color);">●</span> Normal Pediatric
              </button>
              <button class="chip-btn" onclick="loadSamplePreset('bacterial')">
                <span style="color: var(--pneumonia-color);">●</span> Bacterial Consolidation
              </button>
              <button class="chip-btn" onclick="loadSamplePreset('viral')">
                <span style="color: #a855f7;">●</span> Viral Interstitial
              </button>
            </div>
          </div>

          <!-- Dropzone -->
          <div class="dropzone" id="dropArea" onclick="document.getElementById('fileInput').click()">
            <input type="file" id="fileInput" accept="image/png, image/jpeg" style="display: none;" onchange="handleFileSelect(this.files)">
            <svg class="dropzone-icon" fill="none" viewBox="0 0 24 24" stroke="currentColor" stroke-width="1.5">
              <path stroke-linecap="round" stroke-linejoin="round" d="M3 16.5v2.25A2.25 2.25 0 005.25 21h13.5A2.25 2.25 0 0021 18.75V16.5m-13.5-9L12 3m0 0l4.5 4.5M12 3v13.5"/>
            </svg>
            <p style="font-weight: 600; font-size: 0.95rem;">Drag & drop image here</p>
            <p style="font-size: 0.8rem; color: var(--text-muted); margin-top: 0.25rem;">or click to browse local files (JPEG / PNG)</p>
          </div>

          <!-- Thumbnail Preview -->
          <div class="preview-container" id="previewContainer">
            <img id="previewImg" class="preview-image" src="" alt="Selected Radiograph Preview">
            <div class="preview-overlay">
              <span id="previewMeta">--</span>
              <button class="clear-btn" onclick="clearSelectedImage(event)">Remove</button>
            </div>
          </div>

          <!-- Submit Button -->
          <button id="classifyBtn" class="action-btn" onclick="submitInference()" disabled>
            <span>Run Dual Inference</span>
            <svg width="18" height="18" fill="none" stroke="currentColor" stroke-width="2" viewBox="0 0 24 24"><path stroke-linecap="round" stroke-linejoin="round" d="M13.5 4.5L21 12m0 0l-7.5 7.5M21 12H3"/></svg>
          </button>
        </div>

        <!-- Right: Prediction Output Stage -->
        <div class="card">
          <div class="card-header">
            <h2 class="card-title">Dual Model Prediction Output</h2>
            <p class="card-subtitle">Classical RBF Support Vector Machine vs. Simulated Qiskit Statevector Quantum Kernel.</p>
          </div>

          <!-- Empty State -->
          <div id="emptyResults" class="empty-state">
            <svg class="empty-icon" fill="none" viewBox="0 0 24 24" stroke="currentColor" stroke-width="1">
              <path stroke-linecap="round" stroke-linejoin="round" d="M9 17.25v1.007a3 3 0 01-.879 2.122L7.5 21h9l-.621-.621A3 3 0 0115 18.257V17.25m6-12V15a2.25 2.25 0 01-2.25 2.25H5.25A2.25 2.25 0 013 15V5.25m18 0A2.25 2.25 0 0018.75 3H5.25A2.25 2.25 0 003 5.25m18 0V12a2.25 2.25 0 01-2.25 2.25H5.25A2.25 2.25 0 013 12V5.25"/>
            </svg>
            <p style="font-weight: 600; color: var(--text-muted);">Awaiting Radiograph Input</p>
            <p style="font-size: 0.82rem; color: var(--text-dim); margin-top: 0.25rem;">Select a preset on the left or upload an image to view calibrated probabilities.</p>
          </div>

          <!-- Populated Results -->
          <div id="populatedResults" style="display: none;">
            
            <div class="results-banner">
              <div class="results-badge">
                <svg width="16" height="16" fill="none" stroke="currentColor" stroke-width="2" viewBox="0 0 24 24"><path stroke-linecap="round" stroke-linejoin="round" d="M4.5 12.75l6 6 9-13.5"/></svg>
                <span>Dual Inference Complete</span>
              </div>
              <div class="results-latency" id="timeBadge">Latency: -- ms</div>
            </div>

            <!-- Agreement / Divergence Triage Card -->
            <div id="agreementBox" class="agreement-card">
              <svg id="agreeIcon" class="agreement-icon" fill="none" viewBox="0 0 24 24" stroke="currentColor" stroke-width="2"></svg>
              <div>
                <div class="agreement-title" id="agreeTitle">--</div>
                <div class="agreement-desc" id="agreeDesc">--</div>
              </div>
            </div>

            <!-- Dual Arm Cards -->
            <div class="dual-models-grid">
              
              <!-- Classical Arm -->
              <div class="model-box classical">
                <div class="model-box-header">
                  <span class="model-name">Classical RBF SVM</span>
                  <span class="model-type-pill">Euclidean 8-D</span>
                </div>
                <div id="classicalBadge" class="diagnosis-badge">--</div>
                
                <div class="prob-bar-container">
                  <div class="prob-labels">
                    <span style="color: var(--normal-color);">Normal: <strong id="cProbNormal">--</strong></span>
                    <span style="color: var(--pneumonia-color);">Pneumonia: <strong id="cProbPneumonia">--</strong></span>
                  </div>
                  <div class="prob-bar-bg">
                    <div id="cBarNormal" class="prob-bar-normal" style="width: 50%;"></div>
                    <div id="cBarPneumonia" class="prob-bar-pneumonia" style="width: 50%;"></div>
                  </div>
                </div>

                <table class="model-meta-table">
                  <tr>
                    <td>Calibrated Confidence</td>
                    <td id="cConf">--</td>
                  </tr>
                  <tr>
                    <td>Decision Margin (\(d\))</td>
                    <td id="cMargin">--</td>
                  </tr>
                  <tr>
                    <td>Classifier Tuning</td>
                    <td>RBF (C=100.0, &gamma;=0.001)</td>
                  </tr>
                </table>
              </div>

              <!-- Quantum Arm -->
              <div class="model-box quantum">
                <div class="model-box-header">
                  <span class="model-name">Quantum Kernel SVM</span>
                  <span class="model-type-pill">Hilbert 2<sup>8</sup> Space</span>
                </div>
                <div id="quantumBadge" class="diagnosis-badge">--</div>
                
                <div class="prob-bar-container">
                  <div class="prob-labels">
                    <span style="color: var(--normal-color);">Normal: <strong id="qProbNormal">--</strong></span>
                    <span style="color: var(--pneumonia-color);">Pneumonia: <strong id="qProbPneumonia">--</strong></span>
                  </div>
                  <div class="prob-bar-bg">
                    <div id="qBarNormal" class="prob-bar-normal" style="width: 50%;"></div>
                    <div id="qBarPneumonia" class="prob-bar-pneumonia" style="width: 50%;"></div>
                  </div>
                </div>

                <table class="model-meta-table">
                  <tr>
                    <td>Calibrated Confidence</td>
                    <td id="qConf">--</td>
                  </tr>
                  <tr>
                    <td>Decision Margin (\(d\))</td>
                    <td id="qMargin">--</td>
                  </tr>
                  <tr>
                    <td>Feature Map</td>
                    <td>ZZFeatureMap (reps=2, &alpha;=0.5)</td>
                  </tr>
                </table>
              </div>

            </div>

            <!-- Boundary Uncertainty Meter -->
            <div class="uncertainty-meter">
              <div class="uncertainty-header">
                <span>Boundary Uncertainty Index</span>
                <span id="uncertaintyText" style="font-family: 'JetBrains Mono', monospace;">--</span>
              </div>
              <div class="uncertainty-bar-bg">
                <div id="uncertaintyFill" class="uncertainty-bar-fill" style="width: 10%;"></div>
              </div>
              <p style="font-size: 0.76rem; color: var(--text-dim); margin-top: 0.5rem;">
                Measures proximity to the decision manifold (\(1 - 2|P - 0.5|\)). Values above 75% indicate borderline or out-of-distribution presentations.
              </p>
            </div>

            <!-- Medical Disclaimer Card -->
            <div class="disclaimer-card" id="disclaimerBox"></div>

          </div>
        </div>

      </div>
    </div>

    <!-- TAB 2: BENCHMARK -->
    <div id="tab-benchmark" class="tab-panel">
      <div class="card">
        <div class="card-header">
          <h2 class="card-title">Rigorous Leak-Free 3-Pool Benchmark</h2>
          <p class="card-subtitle">
            5-seed independent patient-disjoint held-out evaluation on Pool C (400 patients, balanced 200/200).
          </p>
        </div>

        <pre>
┌─────────────────────────────────────────────────────────────────────────────────────────────┐
│                              STRICT 3-POOL PATIENT SPLIT PROTOCOL                            │
├───────────────────────────────┬───────────────────────────────┬─────────────────────────────┤
│     POOL A (~3,653 images)    │      POOL B (800 images)      │     POOL C (400 images)     │
│   Supervised Bottleneck Only  │ Model Tuning + SVM + Platt CV │ Strictly Held-Out Test Set  │
│  (Zero Quantum Circuits Used) │  (Zero Leakage from Pool A)   │     (Evaluated Only Once)   │
└───────────────────────────────┴───────────────────────────────┴─────────────────────────────┘
        </pre>

        <div class="table-wrapper">
          <table>
            <thead>
              <tr>
                <th>Model</th>
                <th>Feature Dimension</th>
                <th>Accuracy</th>
                <th>AUC-ROC</th>
                <th>F1-Score</th>
                <th>Brier Score</th>
                <th>ECE (Calibration)</th>
              </tr>
            </thead>
            <tbody>
              <tr>
                <td><strong>Quantum PauliFeatureMap (ZX)</strong></td>
                <td>8-D Quantum</td>
                <td><span class="metric-pill">96.95% &plusmn; 0.89%</span></td>
                <td>0.9929 &plusmn; 0.0042</td>
                <td>96.97% &plusmn; 0.87%</td>
                <td>0.0258</td>
                <td>0.0143</td>
              </tr>
              <tr>
                <td><strong>Quantum ZZFeatureMap (Deployed)</strong></td>
                <td>8-D Quantum</td>
                <td><span class="metric-pill">96.60% &plusmn; 0.84%</span></td>
                <td>0.9926 &plusmn; 0.0048</td>
                <td>96.59% &plusmn; 0.84%</td>
                <td>0.0258</td>
                <td>0.0193</td>
              </tr>
              <tr>
                <td><strong>Classical RBF SVM (Deployed)</strong></td>
                <td>8-D Classical</td>
                <td>96.70% &plusmn; 1.11%</td>
                <td>0.9924 &plusmn; 0.0049</td>
                <td>96.70% &plusmn; 1.11%</td>
                <td>0.0262</td>
                <td>0.0155</td>
              </tr>
              <tr>
                <td><strong>Classical Logistic Regression</strong></td>
                <td>8-D Classical</td>
                <td>96.75% &plusmn; 1.05%</td>
                <td>0.9930 &plusmn; 0.0043</td>
                <td>96.76% &plusmn; 1.03%</td>
                <td>0.0265</td>
                <td>0.0158</td>
              </tr>
              <tr>
                <td><strong>Raw 1,024-D TorchXRayVision (Logistic Regression)</strong></td>
                <td>1024-D Classical</td>
                <td>95.75% &plusmn; 1.05%</td>
                <td>0.9898 &plusmn; 0.0044</td>
                <td>95.74% &plusmn; 1.08%</td>
                <td>0.0348</td>
                <td>0.0182</td>
              </tr>
              <tr>
                <td><strong>Raw 1,024-D TorchXRayVision (RBF SVM)</strong></td>
                <td>1024-D Classical</td>
                <td>94.25% &plusmn; 2.58%</td>
                <td>0.9873 &plusmn; 0.0091</td>
                <td>94.30% &plusmn; 2.54%</td>
                <td>0.0428</td>
                <td>0.0207</td>
              </tr>
              <tr>
                <td><strong>Untrained Random Bottleneck Ablation</strong></td>
                <td>8-D Untrained</td>
                <td>77.30% &plusmn; 7.00%</td>
                <td>0.8454 &plusmn; 0.0796</td>
                <td>77.14% &plusmn; 6.68%</td>
                <td>0.1570</td>
                <td>0.0403</td>
              </tr>
            </tbody>
          </table>
        </div>

        <p style="font-size: 0.82rem; color: var(--text-muted); margin-top: 1rem;">
          <strong>Statistical Hypothesis Tests:</strong> Patient-level cluster bootstrap (\(N=1,000\)) for differences between Quantum ZZ and Classical RBF yielded an accuracy difference of \(-0.10\%\) [95% CI: \(-0.50\%, +0.31\%\), McNemar exact \(p = 0.815\)], demonstrating statistical parity under equal tuning conditions.
        </p>
      </div>
    </div>

    <!-- TAB 3: MODEL BEHAVIOR & OOD GUIDE -->
    <div id="tab-guidance" class="tab-panel">
      <div class="card">
        <div class="card-header">
          <h2 class="card-title">Model Agreement &amp; Out-of-Distribution Guide</h2>
          <p class="card-subtitle">How to interpret model agreement and divergence on held-out or external radiographs.</p>
        </div>

        <div style="display: flex; flex-direction: column; gap: 1.25rem;">
          <div class="agreement-card agree" style="margin: 0;">
            <svg class="agreement-icon" fill="none" viewBox="0 0 24 24" stroke="currentColor" stroke-width="2"><path stroke-linecap="round" stroke-linejoin="round" d="M9 12.75L11.25 15 15 9.75M21 12a9 9 0 11-18 0 9 9 0 0118 0z"/></svg>
            <div>
              <div class="agreement-title">Consensus State: Models Agree (\(P_{\text{quantum}} \approx P_{\text{classical}}\))</div>
              <div class="agreement-desc">
                Both the simulated Hilbert-space fidelity kernel and the Euclidean RBF kernel place the sample on the same side of the decision boundary. Calibrated probabilities assume 50% class prevalence matching the balanced Pool B training set.
              </div>
            </div>
          </div>

          <div class="agreement-card diverge" style="margin: 0;">
            <svg class="agreement-icon" fill="none" viewBox="0 0 24 24" stroke="currentColor" stroke-width="2"><path stroke-linecap="round" stroke-linejoin="round" d="M12 9v3.75m-9.303 3.376c-.866 1.5.217 3.374 1.948 3.374h14.71c1.73 0 2.813-1.874 1.948-3.374L13.949 3.378c-.866-1.5-3.032-1.5-3.898 0L2.697 16.126zM12 15.75h.007v.008H12v-.008z"/></svg>
            <div>
              <div class="agreement-title">Divergence State: Borderline Ambiguity or Domain Shift</div>
              <div class="agreement-desc">
                When one model predicts Pneumonia and the other Normal, or when confidence is near ~50% (uncertainty &gt; 70%), the sample sits near the decision boundary. Common causes include:
                <ul style="margin: 0.5rem 0 0 1.25rem; font-size: 0.82rem;">
                  <li><strong>Adult vs. Pediatric Anatomy:</strong> Adult scans from external web sources differ in lung proportions and mediastinal markings from the pediatric training cohort.</li>
                  <li><strong>Subtle Viral vs. Normal:</strong> Early interstitial markings lacking dense lobar consolidation.</li>
                  <li><strong>Windowing &amp; Text Artifacts:</strong> Burned-in annotations or inverted contrast palettes.</li>
                </ul>
                <strong>Interpretation:</strong> Divergent outputs indicate boundary ambiguity or out-of-distribution inputs under this research prototype.
              </div>
            </div>
          </div>
        </div>
      </div>
    </div>

    <!-- TAB 4: API & INTEGRATION -->
    <div id="tab-api" class="tab-panel">
      <div class="card">
        <div class="card-header">
          <h2 class="card-title">Developer API & Integration</h2>
          <p class="card-subtitle">Automate radiograph screening via standard HTTP/REST endpoints.</p>
        </div>

        <p style="font-weight: 600; color: var(--primary);">cURL Inference Request</p>
        <pre>curl -X POST -F "image=@patient_xray.jpeg" http://localhost:7860/predict</pre>

        <p style="font-weight: 600; color: var(--primary); margin-top: 1.25rem;">JSON Response Format</p>
        <pre>{
  "agreement": true,
  "classical": {
    "confidence": 0.9862,
    "decision_margin": 1.6859,
    "prediction": "PNEUMONIA",
    "probabilities": { "NORMAL": 0.0138, "PNEUMONIA": 0.9862 },
    "uncertainty": 0.0276
  },
  "quantum": {
    "confidence": 0.9934,
    "decision_margin": 1.0031,
    "method": "ZZFeatureMap (reps=2, alpha=0.5) + QSVC",
    "prediction": "PNEUMONIA",
    "probabilities": { "NORMAL": 0.0066, "PNEUMONIA": 0.9934 },
    "uncertainty": 0.0132
  },
  "processing_time_ms": 48
}</pre>
      </div>
    </div>

  </main>

  <!-- Footer -->
  <footer class="footer">
    TorchXRayVision DenseNet-121 (densenet121-res224-all) + Supervised Bottleneck + Qiskit 1.3.2 Statevector Simulation<br>
    Research prototype — not a medical device. Calibrated for 50% prevalence only; quantum model is simulated.
  </footer>

  <script>
    let activeFile = null;

    function switchTab(tabId) {
      document.querySelectorAll('.tab-btn').forEach(btn => btn.classList.remove('active'));
      document.querySelectorAll('.tab-panel').forEach(panel => panel.classList.remove('active'));
      
      const targetPanel = document.getElementById('tab-' + tabId);
      if (targetPanel) {
        targetPanel.classList.add('active');
      }
      
      const clickedBtn = Array.from(document.querySelectorAll('.tab-btn')).find(b => b.getAttribute('onclick').includes(tabId));
      if (clickedBtn) clickedBtn.classList.add('active');
    }

    function handleFileSelect(files) {
      if (!files || files.length === 0) return;
      activeFile = files[0];
      displayPreview(activeFile);
    }

    function displayPreview(file) {
      const reader = new FileReader();
      reader.onload = (e) => {
        const img = document.getElementById('previewImg');
        img.src = e.target.result;
        img.onload = () => {
          document.getElementById('previewMeta').innerText = `${file.name} • ${(file.size / 1024).toFixed(1)} KB • ${img.naturalWidth}×${img.naturalHeight}px`;
        };
        document.getElementById('previewContainer').style.display = 'block';
        document.getElementById('dropArea').style.display = 'none';
        document.getElementById('classifyBtn').disabled = false;
      };
      reader.readAsDataURL(file);
    }

    function clearSelectedImage(e) {
      if (e) e.stopPropagation();
      activeFile = null;
      document.getElementById('previewContainer').style.display = 'none';
      document.getElementById('dropArea').style.display = 'block';
      document.getElementById('classifyBtn').disabled = true;
      document.getElementById('fileInput').value = '';
    }

    async function loadSamplePreset(sampleType) {
      try {
        const resp = await fetch('/sample/' + sampleType);
        if (!resp.ok) throw new Error('Sample not found on server');
        const blob = await resp.blob();
        activeFile = new File([blob], `${sampleType}_preset.jpeg`, { type: 'image/jpeg' });
        displayPreview(activeFile);
        // Automatically run inference on preset click
        setTimeout(() => submitInference(), 150);
      } catch (err) {
        alert('Could not load sample: ' + err.message);
      }
    }

    // Drag and Drop listeners
    const dropArea = document.getElementById('dropArea');
    ['dragenter', 'dragover'].forEach(n => {
      dropArea.addEventListener(n, (e) => { e.preventDefault(); dropArea.classList.add('dragover'); }, false);
    });
    ['dragleave', 'drop'].forEach(n => {
      dropArea.addEventListener(n, (e) => { e.preventDefault(); dropArea.classList.remove('dragover'); }, false);
    });
    dropArea.addEventListener('drop', (e) => {
      const dt = e.dataTransfer;
      handleFileSelect(dt.files);
    });

    async function submitInference() {
      if (!activeFile) return;

      const btn = document.getElementById('classifyBtn');
      btn.disabled = true;
      btn.innerHTML = '<span class="spinner"></span> <span>Running Statevector Kernel...</span>';
      
      const formData = new FormData();
      formData.append('image', activeFile);

      try {
        const resp = await fetch('/predict', {
          method: 'POST',
          body: formData
        });
        const data = await resp.json();

        if (!resp.ok) {
          alert('Inference error: ' + (data.error || 'Server error'));
          return;
        }

        // Show results
        document.getElementById('emptyResults').style.display = 'none';
        document.getElementById('populatedResults').style.display = 'block';
        document.getElementById('timeBadge').innerText = `Latency: ${data.processing_time_ms} ms`;

        // Agreement Card
        const agreeBox = document.getElementById('agreementBox');
        const agreeIcon = document.getElementById('agreeIcon');
        const agreeTitle = document.getElementById('agreeTitle');
        const agreeDesc = document.getElementById('agreeDesc');

        if (data.agreement) {
          agreeBox.className = 'agreement-card agree';
          agreeIcon.innerHTML = '<path stroke-linecap="round" stroke-linejoin="round" d="M9 12.75L11.25 15 15 9.75M21 12a9 9 0 11-18 0 9 9 0 0118 0z"/>';
          agreeTitle.innerText = `Model Consensus: Both Models Predict ${data.classical.prediction}`;
          agreeDesc.innerText = `Classical RBF SVM (${(data.classical.confidence * 100).toFixed(1)}%) and Simulated Quantum ZZKernel (${(data.quantum.confidence * 100).toFixed(1)}%) agree on the predicted class.`;
        } else {
          agreeBox.className = 'agreement-card diverge';
          agreeIcon.innerHTML = '<path stroke-linecap="round" stroke-linejoin="round" d="M12 9v3.75m-9.303 3.376c-.866 1.5.217 3.374 1.948 3.374h14.71c1.73 0 2.813-1.874 1.948-3.374L13.949 3.378c-.866-1.5-3.032-1.5-3.898 0L2.697 16.126zM12 15.75h.007v.008H12v-.008z"/>';
          agreeTitle.innerText = `Prediction Divergence (${data.classical.prediction} vs. ${data.quantum.prediction})`;
          agreeDesc.innerText = `Models diverge across kernel geometries: Classical suggests ${data.classical.prediction} (${(data.classical.confidence * 100).toFixed(1)}%), while Simulated Quantum suggests ${data.quantum.prediction} (${(data.quantum.confidence * 100).toFixed(1)}%). Indicates borderline or out-of-distribution input.`;
        }

        // Classical Arm
        const cBadge = document.getElementById('classicalBadge');
        cBadge.innerText = data.classical.prediction;
        cBadge.className = 'diagnosis-badge ' + data.classical.prediction;
        const cNormPct = (data.classical.probabilities.NORMAL * 100).toFixed(1);
        const cPneumPct = (data.classical.probabilities.PNEUMONIA * 100).toFixed(1);
        document.getElementById('cProbNormal').innerText = cNormPct + '%';
        document.getElementById('cProbPneumonia').innerText = cPneumPct + '%';
        document.getElementById('cBarNormal').style.width = cNormPct + '%';
        document.getElementById('cBarPneumonia').style.width = cPneumPct + '%';
        document.getElementById('cConf').innerText = (data.classical.confidence * 100).toFixed(1) + '%';
        document.getElementById('cMargin').innerText = (data.classical.decision_margin >= 0 ? '+' : '') + data.classical.decision_margin.toFixed(4);

        // Quantum Arm
        const qBadge = document.getElementById('quantumBadge');
        qBadge.innerText = data.quantum.prediction;
        qBadge.className = 'diagnosis-badge ' + data.quantum.prediction;
        const qNormPct = (data.quantum.probabilities.NORMAL * 100).toFixed(1);
        const qPneumPct = (data.quantum.probabilities.PNEUMONIA * 100).toFixed(1);
        document.getElementById('qProbNormal').innerText = qNormPct + '%';
        document.getElementById('qProbPneumonia').innerText = qPneumPct + '%';
        document.getElementById('qBarNormal').style.width = qNormPct + '%';
        document.getElementById('qBarPneumonia').style.width = qPneumPct + '%';
        document.getElementById('qConf').innerText = (data.quantum.confidence * 100).toFixed(1) + '%';
        document.getElementById('qMargin').innerText = (data.quantum.decision_margin >= 0 ? '+' : '') + data.quantum.decision_margin.toFixed(4);

        // Boundary Uncertainty Meter
        const maxUncert = Math.max(data.classical.uncertainty || 0, data.quantum.uncertainty || 0);
        const uncertPct = (maxUncert * 100).toFixed(1);
        document.getElementById('uncertaintyFill').style.width = uncertPct + '%';
        let uncertLabel = 'Low Ambiguity (Definitive)';
        if (maxUncert > 0.70) uncertLabel = 'High Ambiguity (Borderline / OOD)';
        else if (maxUncert > 0.35) uncertLabel = 'Moderate Ambiguity';
        document.getElementById('uncertaintyText').innerText = `${uncertPct}% • ${uncertLabel}`;

        // Disclaimer
        document.getElementById('disclaimerBox').innerText =
          'Research prototype — not a medical device. Calibrated for 50% prevalence only; quantum model is simulated. ' +
          (data.disclaimer || '');

      } catch (err) {
        alert('Request failed: ' + err.message);
      } finally {
        btn.disabled = false;
        btn.innerHTML = '<span>Run Dual Inference</span> <svg width="18" height="18" fill="none" stroke="currentColor" stroke-width="2" viewBox="0 0 24 24"><path stroke-linecap="round" stroke-linejoin="round" d="M13.5 4.5L21 12m0 0l-7.5 7.5M21 12H3"/></svg>';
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
