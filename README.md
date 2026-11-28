# CIFAKE AI-Generated Image Detection (PyTorch)

End-to-end PyTorch implementation for detecting real vs. AI-generated images on the **CIFAKE** benchmark (`100,000` train/val + `20,000` untouched test images), including a custom 3-block CNN baseline, two-phase `MobileNetV2` transfer learning, perturbation robustness stress-testing, probability calibration, and custom Grad-CAM explainability.

---

## Key Results (Untouched Test Set — 20,000 Images)

| Model | Accuracy | Precision | Recall | F1-Score | ROC-AUC | Brier Score |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Baseline 3-Block CNN** (`93,825` params) | `93.98%` | `94.83%` | `93.03%` | `93.92%` | `0.9847` | `0.0456` |
| **MobileNetV2 (Phase 1 — Frozen)** | `88.51%` | `86.98%` | `90.56%` | `88.74%` | `0.9543` | — |
| **MobileNetV2 (Phase 2 — Fine-Tuned)** | **`96.47%`** | **`95.86%`** | **`97.13%`** | **`96.49%`** | **`0.9945`** | **`0.0270`** |

### Robustness Summary (`MobileNetV2` Fine-Tuned)
- **JPEG Compression:** Resilient — `96.31%` (`Q=90`), `96.06%` (`Q=70`), `93.85%` (`Q=50`, `-2.62%` drop).
- **Gaussian Blur:** Drops to `85.24%` (`r=0.5`, AUC `0.9858`), `60.48%` (`r=1.0`), `62.48%` (`r=1.5`).
- **Downscale / Upscale:** Drops to `60.62%` (`2x`) and `62.48%` (`4x`).

---

## Repository Structure

```text
├── cifake_detection_pytorch.ipynb   # Executed Colab notebook (PyTorch + AMP + Grad-CAM)
├── build_notebook.py                # Reproducible notebook generator script
├── results/                         # Saved plots & CSV evaluation tables
│   ├── baseline_curves.png
│   ├── mobilenet_full_curves.png
│   ├── confusion_matrices.png
│   ├── roc_curves.png
│   ├── robustness_curves.png
│   ├── calibration_curve.png
│   ├── error_analysis_gradcam.png
│   ├── test_comparison.csv
│   └── robustness_table.csv
└── README.md
```

---

## Running in Google Colab

1. Open `cifake_detection_pytorch.ipynb` in [Google Colab](https://colab.research.google.com).
2. Enable GPU: **Runtime $\to$ Change runtime type $\to$ T4 GPU**.
3. Run cells top-to-bottom (`seed=42` for reproducibility). Checkpoints and plots are saved to Google Drive (`MyDrive/DL_CIFAKE_Project/`).
