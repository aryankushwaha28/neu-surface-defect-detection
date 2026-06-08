"""
Inference script — classify a single defect image using the trained model.

Usage:
    python detect.py path/to/image.jpg
    python detect.py path/to/image.jpg --model models/model.pkl --scaler models/scaler.pkl
"""
import argparse
import pickle
from pathlib import Path
import numpy as np
import cv2
import sys
sys.path.insert(0, str(Path(__file__).parent))
from features import FeatureExtractor


CLASSES = ['crazing', 'inclusion', 'patches', 'pitted_surface', 'rolled-in_scale', 'scratches']


def load_model(model_path: Path, scaler_path: Path):
    """Load trained model and scaler from disk."""
    with open(model_path, "rb") as f:
        model = pickle.load(f)
    with open(scaler_path, "rb") as f:
        scaler = pickle.load(f)
    return model, scaler


def predict(image_path: Path, model, scaler, extractor: FeatureExtractor) -> dict:
    """
    Predict defect class for a single image.

    Returns dict with: class, confidence, all probabilities, features
    """
    img = cv2.imread(str(image_path), cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise FileNotFoundError(f"Cannot load image: {image_path}")

    # Extract features
    feats = extractor.extract(img)
    X = np.array([feats[name] for name in extractor.FEATURE_NAMES]).reshape(1, -1)
    X_scaled = scaler.transform(X)

    # Predict
    probs = model.predict_proba(X_scaled)[0]
    pred_idx = int(np.argmax(probs))
    confidence = float(probs[pred_idx])

    return {
        "file": str(image_path),
        "prediction": CLASSES[pred_idx],
        "confidence": round(confidence, 4),
        "probabilities": {CLASSES[i]: round(float(p), 4) for i, p in enumerate(probs)},
        "features": dict(list(feats.items())[:5])  # top 5 features for brevity
    }


def main():
    parser = argparse.ArgumentParser(description="Classify a surface defect image")
    parser.add_argument("image", type=Path, help="Path to defect image")
    parser.add_argument("--model", type=Path, default=Path(__file__).parent.parent / "models" / "model.pkl",
                        help="Path to trained model pickle")
    parser.add_argument("--scaler", type=Path, default=Path(__file__).parent.parent / "models" / "scaler.pkl",
                        help="Path to fitted scaler pickle")
    args = parser.parse_args()

    model, scaler = load_model(args.model, args.scaler)
    extractor = FeatureExtractor()

    result = predict(args.image, model, scaler, extractor)

    print(f"\n{'='*50}")
    print(f"  File:       {Path(result['file']).name}")
    print(f"  Prediction: {result['prediction'].upper()}")
    print(f"  Confidence: {result['confidence']:.2%}")
    print(f"{'='*50}")
    print("\nAll class probabilities:")
    for cls, prob in sorted(result['probabilities'].items(), key=lambda x: -x[1]):
        bar = "#" * int(prob * 40)
        print(f"  {cls:<18s} {prob:.4f}  {bar}")


if __name__ == "__main__":
    main()
