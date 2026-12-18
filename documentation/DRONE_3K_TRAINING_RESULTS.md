# 3,000-Image Drone & Aerial Training Pipeline and Benchmark Results

This document records the reproducible 3,000-image training pipeline (`scripts/prepare_drone_3k.py`, `scripts/train_rf_3k.py`, `scripts/train_unet_3k.py`) built for **Urban Cadastral AI** using real public drone and urban aerial imagery mapped to `core_pipeline.classification.LAND_CLASSES`.

---

## 1. Dataset Composition (`3,000` Non-Leaking `512×512` Patches)

Source images are split **strictly at the source-image level** (70% train / 15% val / 15% test) before tiling so patches from the same flight photo never leak across splits:
- **Semantic Drone (`bulentsiyah/semantic-drone-dataset`):** 400 nadir drone images (`6000×4000`, 5–30 m altitude) → 2,600 patches (`1,820 train / 390 val / 390 test`)
- **Dubai Aerial (`humansintheloop/semantic-segmentation-of-aerial-imagery`):** 72 high-resolution urban tiles → 400 patches (`280 train / 60 val / 60 test`)
- **Total Prepared Patches:** **3,000** (`2,100 train / 450 val / 450 test`)

### Verified Class Pixel Distribution (`data/models/dataset_3k_manifest.json`)

| `LAND_CLASSES` Label | Pixel Share (%) |
| :--- | :---: |
| `building` | 8.23% |
| `road` | 34.51% |
| `wall_fence` | 3.13% |
| `open_land` | 17.55% |
| `vegetation` | 24.55% |
| `tree_canopy` | 2.77% |
| `water` | 4.19% |
| `unknown` | 5.07% |

---

## 2. Random Forest Classifier (`rf_drone3k_v1`) Results

Trained with `scripts/train_rf_3k.py` using the exact 26-D `extract_segment_features` pipeline in `core_pipeline/classification.py` across **16,123 real connected-component segments** (`11,456 train / 2,443 val / 2,224 test`):

- **Validation Accuracy / Macro F1:** `74.95%` / `0.6965`
- **Held-Out Test Accuracy / Macro F1:** **`75.09%`** / **`0.6735`**

### Per-Class Held-Out Test Report (`2,224` Segments)

| Class | Precision | Recall | F1-Score | Support |
| :--- | :---: | :---: | :---: | :---: |
| `building` | 0.683 | 0.718 | 0.700 | 174 |
| `open_land` | 0.750 | 0.815 | 0.781 | 556 |
| `road` | 0.851 | 0.825 | 0.838 | 566 |
| `tree_canopy` | 0.522 | 0.261 | 0.348 | 92 |
| `vegetation` | 0.748 | 0.813 | 0.779 | 503 |
| `wall_fence` | 0.621 | 0.560 | 0.589 | 248 |
| `water` | 0.746 | 0.624 | 0.679 | 85 |

---

## 3. Reproducing Locally or on Google Colab

Set your Kaggle API token in the environment (`KAGGLE_API_TOKEN`) or `~/.kaggle/access_token` (never commit tokens to git):

```bash
# 1. Prepare 3,000 512x512 drone/aerial patches
python scripts/prepare_drone_3k.py --raw-dir ./data/raw_datasets --out ./data/dataset_3k

# 2. Train 26-feature Random Forest (.joblib)
python scripts/train_rf_3k.py --data-dir ./data/dataset_3k --out-dir ./data/models

# 3. Optional: Train PyTorch U-Net (ResNet34, FP16)
# Requires: pip install segmentation-models-pytorch albumentations
python scripts/train_unet_3k.py --data-dir ./data/dataset_3k --out-dir ./data/models --epochs 15
```
