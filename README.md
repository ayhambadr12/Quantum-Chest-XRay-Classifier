# Hybrid Quantum-Classical Chest X-Ray Pneumonia Classifier

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.12.8](https://img.shields.io/badge/Python-3.12.8-blue.svg)](https://www.python.org/downloads/release/python-3128/)
[![Qiskit 1.3.2](https://img.shields.io/badge/Qiskit-1.3.2-6929C4.svg)](https://www.ibm.com/quantum/qiskit)

A leakage-free, patient-disjoint benchmark of parameterized quantum kernel SVMs (`ZZFeatureMap`, `ZFeatureMap`, `PauliFeatureMap`) versus identically tuned classical baselines (`RBF SVM`, `Logistic Regression`) on compressed CheXNet (`DenseNet-121`) embeddings from pediatric chest radiographs.

---

## Key Findings

1. **Quantum–Classical Parity Under Fair Benchmarking:** Across 5 independent random seeds (`[42, 101, 202, 303, 404]`) on strictly held-out patient-disjoint Pool C (`400` patients/seed), `QSVM-ZZ` achieves **96.60% ± 0.84%** accuracy (**0.9926 ± 0.0048** AUC), statistically indistinguishable from 8-D `RBF SVM` (**96.70% ± 1.11%**, McNemar exact *p* = 0.815).
2. **Supervised Bottleneck Drives Performance:** Replacing the Pool A-trained neural bottleneck (`1024 → 256 → 64 → 8` in `[0, π]`) with random weights drops RBF accuracy to **77.30% ± 7.00%** (−19.4 percentage points).
3. **Few-Shot Sample Efficiency:** With as few as $N = 10$ labeled Pool B training patients, 8-D models reach **95.5%–96.4%** accuracy, whereas raw 1,024-D models drop to **72.7%–83.7%**.
4. **Noise Resilience & Calibration Recovery:** Under simulated depolarizing noise (`1%` 1-qubit / `2%` 2-qubit, `1,024` shots), off-diagonal kernel entries contract by ~75% (`slope = 0.2564`) while preserving rank order (`r = 0.9965`) and 95.0% accuracy; post-measurement Platt recalibration restores ECE from `0.2676` to `0.0291`.

---

## Architecture (3-Pool Patient-Disjoint Protocol)

```text
Chest X-Ray (224x224, [-1024, 1024])
  │
  ▼
CheXNet DenseNet-121 (TorchXRayVision) ──► 1,024-D Features
  │
  ▼
Supervised Bottleneck (Trained on Pool A ONLY: ~3,653 imgs / 1,918 patients)
  │  (1024 → 256 → 64 → 8, Sigmoid × π ∈ [0, π]^8)
  │
  ├──► Quantum Path (Pool B: 800 pts) ──► Qiskit Fidelity Kernel + SVC + Platt
  └──► Classical Path (Pool B: 800 pts) ──► RBF / LogReg + Platt
  │
  ▼
Held-Out Pool C (400 distinct patients, 200 Normal / 200 Pneumonia)
```

---

## Held-Out Pool C Benchmark (Mean ± SD, 5 Seeds)

| Model | Accuracy (%) | Sensitivity (%) | Specificity (%) | AUC-ROC | Brier | ECE (5 bins) |
|---|---|---|---|---|---|---|
| `QSVM_PauliZX` | **96.95 ± 0.89** | **97.30 ± 0.76** | 96.60 ± 1.92 | 0.9929 ± 0.0042 | **0.0258 ± 0.0062** | **0.0143 ± 0.0044** |
| `QSVM_Z` | 96.90 ± 0.91 | 97.20 ± 0.67 | 96.60 ± 1.88 | 0.9929 ± 0.0042 | 0.0258 ± 0.0062 | 0.0176 ± 0.0059 |
| `QSVM_ZZ` | 96.60 ± 0.84 | 96.40 ± 1.29 | **96.80 ± 1.35** | 0.9926 ± 0.0048 | 0.0258 ± 0.0060 | 0.0193 ± 0.0055 |
| `RBF_8D` | 96.70 ± 1.11 | 96.70 ± 1.44 | 96.70 ± 1.89 | 0.9924 ± 0.0049 | 0.0262 ± 0.0063 | 0.0155 ± 0.0061 |
| `LR_8D` | 96.75 ± 1.05 | 96.90 ± 0.65 | 96.60 ± 1.85 | **0.9930 ± 0.0043** | 0.0265 ± 0.0072 | 0.0158 ± 0.0037 |
| `LR_raw1024` | 95.75 ± 1.05 | 95.80 ± 2.64 | 95.70 ± 1.92 | 0.9898 ± 0.0044 | 0.0348 ± 0.0082 | 0.0182 ± 0.0054 |
| `RBF_raw1024` | 94.25 ± 2.58 | 95.00 ± 2.81 | 93.50 ± 3.10 | 0.9873 ± 0.0091 | 0.0428 ± 0.0179 | 0.0207 ± 0.0115 |
| `RBF_randomBN` | 77.30 ± 7.00 | 76.20 ± 5.42 | 78.40 ± 8.81 | 0.8454 ± 0.0796 | 0.1570 ± 0.0421 | 0.0403 ± 0.0218 |

---

Patient-disjoint pools per random seed (42, 101, 202, 303, 404): **Pool A** ~3,620-3,730 images / 1,918 patients (bottleneck only),
**Pool B** 800 patients (tuning, fitting, calibration), **Pool C** 400 patients (test, one image per patient, 200/200).
Patient IDs come from file names (`personXXXX`; `IM-XXXX` / `NORMAL2-IM-XXXX` prefix for normal images) [assumption: the prefix identifies one patient].

## Main result (Pool C, mean +/- SD over 5 seeds, Platt-calibrated)

| Model | Accuracy (%) | AUC | Brier | ECE |
|---|---|---|---|---|
| Quantum ZZ kernel SVM | 96.60 +/- 0.84 | 0.9926 | 0.026 | 0.019 |
| RBF SVM (8-D) | 96.70 +/- 1.11 | 0.9924 | 0.026 | 0.016 |
| Logistic regression (8-D) | 96.75 +/- 1.05 | 0.9930 | 0.027 | 0.016 |
| Logistic regression (raw 1024-D) | 95.75 +/- 1.05 | 0.9898 | 0.035 | 0.018 |

ZZ vs RBF (8-D): -0.10 accuracy points, 95% patient-level bootstrap CI [-0.50, +0.31], exact McNemar p = 0.81.
Full tables, paired tests, tuning choices, kernel diagnostics and figures: `results/final/`.

## Reproduce

Environment used for the reported results: Python 3.12.8, PyTorch 2.5.1 (CUDA 12.1), scikit-learn 1.8.0, NumPy 2.4.4,
SciPy 1.17.1, Qiskit 1.3.2, Qiskit Aer 0.17.2, TorchXRayVision 1.5.4. A GPU is recommended for feature extraction and the bottleneck.

1. `pip install -r requirements.txt`
2. Download the [Chest X-Ray Images (Pneumonia)](https://www.kaggle.com/datasets/paultimothymooney/chest-xray-pneumonia) data
   (Kermany et al., 2018) into `data/chest_xray/` (train / val / test folders are merged by the code).
3. Run `notebooks/01_CV_Pipeline.ipynb` (features and patient-ID checks), then `notebooks/02_Quantum_Pipeline.ipynb`
   (benchmark, noise sweep, permutation check, label efficiency, figures, demo-app models). Everything is resumable.
   Approximate run time: 1-2 hours on one consumer GPU.

Or from the command line (project root):

### 1. Install Dependencies
```bash
pip install -r requirements.txt
```

### 2. Dataset Setup
Download the [Kaggle Chest X-Ray Pneumonia Dataset](https://www.kaggle.com/datasets/paultimothymooney/chest-xray-pneumonia) (Kermany et al., *Cell* 2018) and extract it to `data/chest_xray/`.

### 3. Reproduce the Pipeline
```bash
# 1. Extract 1024-D CheXNet features ([-1024, 1024] scaling, patient-grouped)
python -m src.feature_extractor

# 2. Run 5-seed patient-disjoint evaluation & paired statistics
python scripts/run_final_evaluation.py

# 3. Run depolarizing noise sweep, label efficiency, and permutation null
python scripts/run_noisy_simulation.py --n-b 200 --n-c 100 --shots 1024
python scripts/run_label_efficiency.py
python scripts/perm_null.py

# 4. Generate publication figures (results/final/figures/fig1..fig7)
python scripts/generate_final_figures.py
```

### 4. Local Web UI & Inference API
```bash
python deploy/app.py
# Open http://localhost:7860
```

Or via Docker:
```bash
docker build -t qcxr-app deploy/
docker run -p 7860:7860 -e PORT=7860 qcxr-app
```

---

## Repository Structure

```text
├── src/                  # Core data loading, CheXNet extraction, bottleneck, 3-pool splits
├── scripts/              # Final benchmark, noise sweep, label efficiency, figure generation
├── notebooks/            # 01_CV_Pipeline.ipynb & 02_Quantum_Pipeline.ipynb
├── results/final/        # Final CSV/JSON tables, per-seed splits/predictions, figures (fig1–fig7)
├── deploy/               # Standalone Flask + Gunicorn app, Predictor API, Dockerfile, saved models
├── legacy/               # Superseded pre-fix code & results (do not cite)
├── LICENSE               # MIT License
└── requirements.txt      # Pinned Python 3.12.8 environment
```

---

## Citation

If you use this code or benchmark results in your research, please cite:

```bibtex
@misc{badr2026quantumcxr,
  author       = {Badr, Ayham},
  title        = {Hybrid Quantum-Classical Pneumonia Classification from Pediatric Chest Radiographs: A Patient-Disjoint Benchmark with Statevector Kernel SVMs},
  year         = {2026},
  publisher    = {GitHub},
  howpublished = {\url{https://github.com/ayhambadr12/Quantum-Chest-XRay-Classifier}}
}
```

## License

This project is licensed under the **MIT License** — see the [LICENSE](LICENSE) file for details.

> **Clinical Disclaimer:** Research prototype trained on balanced pediatric chest X-ray data from a single public dataset (50% prevalence). Not validated or approved for clinical diagnostic use.
