"""
CNN inference — classify a single defect image using the trained ResNet18 model.

Usage:
    python cnn_detect.py path/to/image.jpg
    python cnn_detect.py path/to/image.jpg --model models/cnn_model.pth
"""
import argparse
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
from torchvision import transforms, models
from PIL import Image


CLASSES = ['crazing', 'inclusion', 'patches', 'pitted_surface', 'rolled-in_scale', 'scratches']
NUM_CLASSES = len(CLASSES)
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')


def load_model(model_path: Path):
    model = models.resnet18(weights=None)
    model.fc = nn.Linear(model.fc.in_features, NUM_CLASSES)
    model.load_state_dict(torch.load(model_path, map_location=DEVICE))
    model.to(DEVICE)
    model.eval()
    return model


def get_transform():
    return transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                             std=[0.229, 0.224, 0.225]),
    ])


def predict(image_path: Path, model) -> dict:
    img = Image.open(image_path).convert('RGB')
    transform = get_transform()
    tensor = transform(img).unsqueeze(0).to(DEVICE)

    with torch.no_grad():
        outputs = model(tensor)
        probs = torch.softmax(outputs, dim=1).cpu().numpy()[0]

    pred_idx = int(np.argmax(probs))
    confidence = float(probs[pred_idx])

    return {
        "file": str(image_path),
        "prediction": CLASSES[pred_idx],
        "confidence": round(confidence, 4),
        "probabilities": {CLASSES[i]: round(float(p), 4) for i, p in enumerate(probs)},
    }


def main():
    parser = argparse.ArgumentParser(description="Classify a surface defect image (CNN)")
    parser.add_argument("image", type=Path, help="Path to defect image")
    parser.add_argument("--model", type=Path,
                        default=Path(__file__).parent.parent / "models" / "cnn_model.pth",
                        help="Path to trained CNN model")
    args = parser.parse_args()

    if not args.model.exists():
        print(f"Error: Model not found at {args.model}")
        print("Run src/cnn_train.py first to train the model.")
        return

    model = load_model(args.model)
    result = predict(args.image, model)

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
