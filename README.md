# Quantum-kernel SVMs vs. classical models for pediatric pneumonia detection (patient-disjoint benchmark)

A leakage-free comparison of quantum-kernel SVMs (exact statevector simulation) and classical classifiers on chest X-rays,
using pre-trained DenseNet-121 features compressed by a supervised 8-D bottleneck.
**Finding:** quantum-kernel and classical models perform the same on identical features; no quantum advantage is claimed.

> **Research code, not a medical device.** Trained on one public pediatric dataset with class-balanced pools. Probabilities are
> calibrated for 50% prevalence only. The quantum models are simulated on classical hardware.

## Pipeline

```
X-ray -> grayscale 224x224, scaled to [-1024, 1024]
      -> TorchXRayVision DenseNet-121 (densenet121-res224-all) -> 1024-D features
      -> StandardScaler + supervised bottleneck (1024-256-64-8, angles in [0, pi])      [trained on Pool A only]
      -> quantum-kernel SVM (ZZ / Z / Pauli-ZX feature maps, exact statevector kernel)  } tuned on Pool B,
         or classical RBF SVM / logistic regression                                      } Platt-calibrated on Pool B
      -> evaluated once on Pool C (400 held-out patients)
```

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

```
python -m src.feature_extractor
python scripts/run_final_evaluation.py          # main benchmark (5 seeds)
python scripts/run_label_efficiency.py
python scripts/run_noisy_simulation.py --n-b 200 --n-c 100 --shots 1024            # + --noise-scale 3 / 10 --skip-shots-only
python scripts/perm_null.py --n-b 200 --n-c 100 --n-perm 1000
python scripts/generate_final_figures.py
python scripts/save_models.py                   # demo-app models (deploy/models)
```

## Repository layout

```
src/        data loading, patient-disjoint splitter, bottleneck, noise model
scripts/    final evaluation, noise, label-efficiency, permutation, figures, model export
notebooks/  01 data + features, 02 full evaluation
results/final/   result tables, per-seed predictions and patient splits, figures   (kernel cache is not tracked)
deploy/     demo app (Flask) and standalone predictor
frontend/   demo front end
legacy/     superseded code and results (pre-fix pipeline); kept only for history, do not cite
```

## Known limitations

Single public dataset (no external validation); balanced pools vs. about 73% pneumonia in the full dataset; patient IDs inferred from file names;
the five seeds resample the same images (not independent); the noise study is a single seed on 100 test patients with simple depolarizing noise;
the supervised bottleneck, not the downstream classifier, determines most of the performance.
