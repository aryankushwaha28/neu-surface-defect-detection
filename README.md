# CNC Surface Defect Detection

OpenCV + ML pipeline for detecting surface defects on manufactured parts. Two approaches: traditional feature engineering (Random Forest) and deep learning (ResNet18 CNN).

## Results Summary

| Model | Accuracy | F1 (Weighted) | Train Time |
|-------|----------|---------------|------------|
| **CNN (ResNet18)** 🏆 | **99.17%** | 99.17% | ~5 min (GPU) |
| Random Forest (baseline) | 96.11% | 96.04% | ~45 sec (CPU) |

**Key improvement:** Inclusion recall jumped from 78.3% (RF) → 95.0% (CNN). The CNN learned to distinguish Inclusion from Pitted Surface — the RF's main weakness.

## Dataset

**NEU Surface Defect Database** — 6 defect types on hot-rolled steel strips

- 1,800 grayscale images (200×200px): 1,440 train + 360 validation
- Balanced: 300 per class (240 train / 60 val)

| Class | Train | Val | Description |
|---|---|---|---|
| Crazing | 240 | 60 | Network of fine cracks |
| Inclusion | 240 | 60 | Non-metallic material embedded |
| Patches | 240 | 60 | Dark spot/irregular surface |
| Pitted Surface | 240 | 60 | Small cavities/pits |
| Rolled-in Scale | 240 | 60 | Scale pressed into surface |
| Scratches | 240 | 60 | Linear marks |

## Project Structure

```
defect-detection/
├── data/
│   ├── train/               # 1,440 images (240 × 6 classes)
│   └── validation/          # 360 images (60 × 6 classes)
├── models/
│   ├── model.pkl            # Random Forest (200 trees)
│   ├── scaler.pkl           # StandardScaler for RF
│   ├── metrics.json         # RF evaluation metrics
│   ├── cnn_model.pth        # ResNet18 CNN (~43MB)
│   └── cnn_metrics.json     # CNN evaluation metrics
├── src/
│   ├── features.py          # Feature extraction (18 features)
│   ├── train_ml.py          # Random Forest training pipeline
│   ├── detect.py            # RF inference script
│   ├── cnn_train.py         # ResNet18 CNN training pipeline
│   └── cnn_detect.py        # CNN inference script
├── requirements.txt
└── README.md
```

## Quick Start

### Install
```bash
pip install -r requirements.txt
```

### Inference — CNN (recommended, 99.17% accuracy)
```bash
python src/cnn_detect.py data/validation/crazing/crazing_241.jpg
# Output: CRAZING — 98.5% confidence
```

### Inference — Random Forest (faster, no GPU needed)
```bash
python src/detect.py data/validation/scratches/scratches_241.jpg
# Output: SCRATCHES — 99.1% confidence
```

### Retrain

**CNN:**
```bash
python src/cnn_train.py
```

**Random Forest:**
```bash
python src/train_ml.py
```

---

## CNN (ResNet18) — 99.17%

Fine-tuned ResNet18 pretrained on ImageNet. 30 epochs, Adam optimizer (lr=1e-4), ReduceLROnPlateau scheduler.

### Confusion Matrix (360 validation images)

```
                crazing  inclus  patches  pitted  rolled  scratches
  crazing            60       0        0       0       0          0
  inclusion           0      57        0       0       0          3
  patches             0       0       60       0       0          0
  pitted_surface      0       0        0      60       0          0
  rolled-in_scale     0       0        0       0      60          0
  scratches           0       0        0       0       0         60
```

### Per-Class Performance

| Class | Precision | Recall | F1 |
|---|---|---|---|
| Crazing | 1.000 | 1.000 | 1.000 |
| Inclusion | 1.000 | 0.950 | 0.974 |
| Patches | 1.000 | 1.000 | 1.000 |
| Pitted Surface | 1.000 | 1.000 | 1.000 |
| Rolled-in Scale | 1.000 | 1.000 | 1.000 |
| Scratches | 0.952 | 1.000 | 0.976 |

**Only 3 errors** across 360 validation images — all Inclusion misclassified as Scratches (similar linear texture patterns).

### CNN vs RF — Per-Class Recall

| Class | RF Recall | CNN Recall | Improvement |
|---|---|---|---|
| Crazing | 1.000 | 1.000 | — |
| **Inclusion** | **0.783** | **0.950** | **+0.167** ✨ |
| Patches | 0.983 | 1.000 | +0.017 |
| Pitted Surface | 1.000 | 1.000 | — |
| Rolled-in Scale | 1.000 | 1.000 | — |
| Scratches | 1.000 | 1.000 | — |

---

## Random Forest (Baseline) — 96.11%

200 trees, max_depth=15. 18 hand-crafted features extracted via OpenCV + scikit-image.

### Features Extracted (18)

| Group | Features |
|---|---|
| Statistical (4) | mean_intensity, std_intensity, skewness, kurtosis |
| Edge (2) | edge_density, edge_mean |
| Contour (4) | contour_count, mean/std/max contour area |
| Texture — Sobel (3) | texture_contrast, texture_roughness, gradient_entropy |
| Texture — LBP (2) | lbp_uniformity, lbp_variance |
| Histogram (3) | hist_entropy, hist_energy, hist_skew |

### Top 5 Features (by importance)

| Feature | Importance | Type |
|---|---|---|
| lbp_variance | 0.2085 | Texture (LBP) |
| std_intensity | 0.1270 | Statistical |
| texture_contrast | 0.0872 | Texture (Sobel) |
| hist_skew | 0.0861 | Histogram |
| texture_roughness | 0.0761 | Texture (Sobel) |

### RF Confusion Matrix

```
                crazing  inclus  patches  pitted  rolled  scratches
  crazing            60       0        0       0       0          0
  inclusion           0      47        0      12       0          1
  patches             1       0       59       0       0          0
  pitted_surface      0       0        0      60       0          0
  rolled-in_scale     0       0        0       0      60          0
  scratches           0       0        0       0       0         60
```

**14 errors** — 12 Inclusion → Pitted Surface (similar textures), 1 Inclusion → Scratches, 1 Patches → Crazing.

---

## Future Improvements

- [x] CNN-based approach (ResNet18) for comparison
- [x] Improve Inclusion class recall (78.3% → 95.0%)
- [ ] Data augmentation to fix remaining Inclusion→Scratches confusion
- [ ] Grad-CAM visualization for defect localization
- [ ] Deploy as FastAPI endpoint for ProtoTech integration
- [ ] Try EfficientNet / ViT for further gains
- [ ] Test on real CNC shop images (out-of-distribution)

## License

MIT
