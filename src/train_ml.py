"""
Train a Random Forest classifier on NEU surface defect dataset.

Pipeline:
  1. Load images from data/train/
  2. Extract 18 features per image
  3. Train Random Forest with feature scaling
  4. Evaluate on data/validation/
  5. Save model, scaler, and metrics
"""
import json
import pickle
from pathlib import Path
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, classification_report
)
import sys
sys.path.insert(0, str(Path(__file__).parent))
from features import FeatureExtractor


# ── Config ──
DATA_DIR = Path(__file__).parent.parent / "data"
MODEL_DIR = Path(__file__).parent.parent / "models"
MODEL_DIR.mkdir(exist_ok=True)

CLASSES = ['crazing', 'inclusion', 'patches', 'pitted_surface', 'rolled-in_scale', 'scratches']


def load_dataset(split: str):
    """Load all image paths and labels from data/{split}/{class}/"""
    paths, labels = [], []
    for label_idx, cls in enumerate(CLASSES):
        cls_dir = DATA_DIR / split / cls
        for f in sorted(cls_dir.glob("*")):
            if f.suffix.lower() in ('.jpg', '.png', '.bmp'):
                paths.append(f)
                labels.append(label_idx)
    return paths, np.array(labels)


def main():
    print("=" * 60)
    print("NEU Surface Defect Classifier — Training")
    print("=" * 60)

    # ── Load data ──
    print("\n[1/5] Loading images...")
    train_paths, y_train = load_dataset("train")
    val_paths, y_val = load_dataset("validation")
    print(f"  Train:      {len(train_paths)} images ({len(CLASSES)} classes)")
    for cls in CLASSES:
        count = sum(1 for p in train_paths if cls in str(p))
        print(f"    {cls}: {count}")
    print(f"  Validation: {len(val_paths)} images")

    # ── Extract features ──
    print("\n[2/5] Extracting features...")
    extractor = FeatureExtractor()
    X_train = extractor.extract_batch(train_paths)
    X_val = extractor.extract_batch(val_paths)
    print(f"  Features per image: {X_train.shape[1]}")
    print(f"  Feature names: {', '.join(extractor.FEATURE_NAMES[:6])}...")

    # ── Scale features ──
    print("\n[3/5] Scaling features...")
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_val_scaled = scaler.transform(X_val)

    # ── Train ──
    print("\n[4/5] Training Random Forest...")
    model = RandomForestClassifier(
        n_estimators=200,
        max_depth=15,
        min_samples_split=5,
        min_samples_leaf=2,
        random_state=42,
        n_jobs=-1,
    )
    model.fit(X_train_scaled, y_train)
    print(f"  Trees: {model.n_estimators}")
    print(f"  Max depth: {model.max_depth}")

    # ── Evaluate ──
    print("\n[5/5] Evaluating...")
    y_pred = model.predict(X_val_scaled)

    acc = accuracy_score(y_val, y_pred)
    prec = precision_score(y_val, y_pred, average='weighted')
    rec = recall_score(y_val, y_pred, average='weighted')
    f1 = f1_score(y_val, y_pred, average='weighted')

    print(f"\n{'─' * 40}")
    print(f"  Accuracy:        {acc:.2%}")
    print(f"  Precision (wtd): {prec:.2%}")
    print(f"  Recall (wtd):    {rec:.2%}")
    print(f"  F1 Score (wtd):  {f1:.2%}")
    print(f"{'─' * 40}")

    print(f"\nClassification Report:")
    print(classification_report(y_val, y_pred, target_names=CLASSES, digits=3))

    # Confusion matrix
    cm = confusion_matrix(y_val, y_pred)
    print("Confusion Matrix (rows=true, cols=predicted):")
    header = "         " + " ".join(f"{c[:6]:>7}" for c in CLASSES)
    print(header)
    for i, cls in enumerate(CLASSES):
        row = " ".join(f"{cm[i,j]:>7}" for j in range(len(CLASSES)))
        print(f"  {cls:<7} {row}")

    # Feature importance
    print("\nTop 10 Features:")
    importances = model.feature_importances_
    ranked = sorted(zip(extractor.FEATURE_NAMES, importances), key=lambda x: -x[1])
    for name, imp in ranked[:10]:
        bar = "█" * int(imp * 50)
        print(f"  {name:<22s} {imp:.4f}  {bar}")

    # ── Save artifacts ──
    print(f"\nSaving to {MODEL_DIR}/")
    with open(MODEL_DIR / "model.pkl", "wb") as f:
        pickle.dump(model, f)
    with open(MODEL_DIR / "scaler.pkl", "wb") as f:
        pickle.dump(scaler, f)

    metrics = {
        "accuracy": round(acc, 4),
        "precision_weighted": round(prec, 4),
        "recall_weighted": round(rec, 4),
        "f1_weighted": round(f1, 4),
        "n_train": len(train_paths),
        "n_val": len(val_paths),
        "n_features": X_train.shape[1],
        "feature_names": extractor.FEATURE_NAMES,
        "classes": CLASSES,
        "confusion_matrix": cm.tolist(),
        "feature_importance": {name: float(imp) for name, imp in ranked},
    }
    with open(MODEL_DIR / "metrics.json", "w") as f:
        json.dump(metrics, f, indent=2)

    # ── Check target ──
    print(f"\n{'✅ PASS' if acc >= 0.85 else '⚠️ BELOW TARGET'}")
    print(f"   Target: >85%  |  Actual: {acc:.2%}")
    if acc >= 0.85:
        print("   Meeting the >85% accuracy requirement!")
    else:
        print("   Close — try tuning n_estimators, max_depth, or adding features.")

    return model, scaler, metrics


if __name__ == "__main__":
    main()
