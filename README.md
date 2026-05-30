# CNC Surface Defect Detection

OpenCV + ML pipeline for detecting surface defects on manufactured parts.

**Result: 96.11% accuracy on 6-class defect classification** ✅ (>85% target)

## Dataset

- **NEU Surface Defect Database** — 6 defect types on hot-rolled steel strips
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

## Results

| Metric | Score |
|---|---|
| **Accuracy** | **96.11%** |
| Precision (weighted) | 96.68% |
| Recall (weighted) | 96.11% |
| F1 Score (weighted) | 96.04% |

### Per-Class Performance

| Class | Precision | Recall | F1 |
|---|---|---|---|
| Crazing | 0.984 | 1.000 | 0.992 |
| Inclusion | 1.000 | 0.783 | 0.879 |
| Patches | 1.000 | 0.983 | 0.992 |
| Pitted Surface | 0.833 | 1.000 | 0.909 |
| Rolled-in Scale | 1.000 | 1.000 | 1.000 |
| Scratches | 0.984 | 1.000 | 0.992 |

**Weakness:** Inclusion → Pitted Surface confusion (12/60 misclassified). These two defects share similar visual textures.

### Confusion Matrix

```
                crazing  inclus  patches  pitted  rolled  scratches
  crazing            60       0        0       0       0          0
  inclusion           0      47        0      12       0          1
  patches             1       0       59       0       0          0
  pitted_surface      0       0        0      60       0          0
  rolled-in_scale     0       0        0       0      60          0
  scratches           0       0        0       0       0         60
```

### Top 5 Features (by importance)

| Feature | Importance | Type |
|---|---|---|
| lbp_variance | 0.2085 | Texture (LBP) |
| std_intensity | 0.1270 | Statistical |
| texture_contrast | 0.0872 | Texture (Sobel) |
| hist_skew | 0.0861 | Histogram |
| texture_roughness | 0.0761 | Texture (Sobel) |

## Project Structure

```
defect-detection/
├── data/
│   ├── train/               # 1,440 images (240 × 6 classes)
│   └── validation/          # 360 images (60 × 6 classes)
├── models/
│   ├── model.pkl            # Trained Random Forest (200 trees)
│   ├── scaler.pkl           # StandardScaler
│   └── metrics.json         # Full evaluation metrics
├── src/
│   ├── features.py          # Feature extraction (18 features)
│   ├── train_ml.py          # Training pipeline
│   ├── detect.py            # Inference script
│   └── preprocess.py        # Legacy preprocessor (12 features)
├── requirements.txt
└── README.md
```

## Features Extracted (18)

| Group | Features |
|---|---|
| Statistical (4) | mean_intensity, std_intensity, skewness, kurtosis |
| Edge (2) | edge_density, edge_mean |
| Contour (4) | contour_count, mean/std/max contour area |
| Texture — Sobel (3) | texture_contrast, texture_roughness, gradient_entropy |
| Texture — LBP (2) | lbp_uniformity, lbp_variance |
| Histogram (3) | hist_entropy, hist_energy, hist_skew |

## Usage

### Train

```bash
pip install -r requirements.txt
python src/train_ml.py
```

### Inference

```bash
python src/detect.py path/to/defect_image.jpg
```

### Quick Test

```bash
python src/detect.py data/validation/crazing/crazing_241.jpg
# Output: CRAZING — 99.08% confidence
```

## Model

- **Algorithm:** Random Forest (200 trees, max_depth=15)
- **Input:** 18 OpenCV + skimage features
- **Preprocessing:** StandardScaler (fit on train, apply to val/inference)
- **Training time:** ~45 seconds on CPU

## Future Improvements

- CNN-based approach (ResNet/EfficientNet) for comparison
- Augmentation to boost inclusion class recall
- Grad-CAM visualization for defect localization
- Deploy as FastAPI endpoint for ProtoTech integration
