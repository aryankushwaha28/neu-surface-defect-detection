# How to Run the Defect Detection Project

## Prerequisites

- Python 3.8+ installed
- Windows / macOS / Linux
- GPU optional (only needed for CNN training; inference works on CPU)

## Step 1: Navigate to the Project Folder

```bash
cd defect-detection
```

## Step 2: Install Dependencies

```bash
pip install -r requirements.txt
```

> If `pip` is not found, try `python -m pip install -r requirements.txt`

For CNN training with GPU (Windows):
```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu118
```

## Step 3: Verify Model Files

```bash
ls models/
```

You should see: `model.pkl`, `scaler.pkl`, `metrics.json` (RF) and `cnn_model.pth`, `cnn_metrics.json` (CNN)

## Step 4: Run Inference

### CNN (99.17% accuracy) — recommended

```bash
python src/cnn_detect.py data/validation/crazing/crazing_241.jpg
```

Expected output:
```
==================================================
  File:       crazing_241.jpg
  Prediction: CRAZING
  Confidence: 98.50%
==================================================

All class probabilities:
  crazing            0.9850  ########################################
  pitted_surface     0.0102  #
  inclusion          0.0038
  patches            0.0009
  scratches          0.0001
  rolled-in_scale    0.0000
```

### Random Forest (96.11% accuracy) — faster, no GPU

```bash
python src/detect.py data/validation/crazing/crazing_241.jpg
```

Expected output:
```
==================================================
  File:       crazing_241.jpg
  Prediction: CRAZING
  Confidence: 99.08%
==================================================
```

## Step 5: Test Other Defect Types

```bash
# CNN
python src/cnn_detect.py data/validation/scratches/scratches_241.jpg
python src/cnn_detect.py data/validation/patches/patches_241.jpg
python src/cnn_detect.py data/validation/inclusion/inclusion_241.jpg
python src/cnn_detect.py data/validation/pitted_surface/pitted_surface_241.jpg
python src/cnn_detect.py data/validation/rolled-in_scale/rolled-in_scale_241.jpg

# Random Forest
python src/detect.py data/validation/scratches/scratches_241.jpg
python src/detect.py data/validation/patches/patches_241.jpg
python src/detect.py data/validation/inclusion/inclusion_241.jpg
```

## Optional: Retrain Models

### CNN (ResNet18)
```bash
python src/cnn_train.py
```
Takes ~5 minutes on GPU, ~30-60 min on CPU. Saves to `models/cnn_model.pth` and `models/cnn_metrics.json`.

### Random Forest
```bash
python src/train_ml.py
```
Takes ~45 seconds on CPU. Saves to `models/model.pkl`, `models/scaler.pkl`, and `models/metrics.json`.

## Troubleshooting

| Problem | Solution |
|---------|----------|
| `ModuleNotFoundError: No module named 'torch'` | Install PyTorch: `pip install torch torchvision` |
| `ModuleNotFoundError: No module named 'cv2'` | Install OpenCV: `pip install opencv-python` |
| `ModuleNotFoundError: No module named 'skimage'` | Install scikit-image: `pip install scikit-image` |
| `python` not found | Use `python3` instead, or install Python from python.org |
| Wrong Python has packages | Check which Python: `where python` (Windows) or `which python` (macOS/Linux) |
| `UnicodeEncodeError` with bar characters | Fixed — uses `#` instead of Unicode blocks on Windows |
| CNN model not found | Download from GitHub release or retrain with `python src/cnn_train.py` |
| CUDA out of memory | Reduce batch size in `cnn_train.py` (BATCH_SIZE = 16) |
