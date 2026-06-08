"""
Train a PyTorch ResNet18 classifier on NEU surface defect dataset.

Compares directly with the existing Random Forest baseline (96.11% accuracy).
Target: improve Inclusion recall (currently 78.3%, confused with Pitted Surface).
"""
import json
import sys
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms, models
from sklearn.metrics import (
    accuracy_score, precision_recall_fscore_support,
    confusion_matrix, classification_report
)

DATA_DIR = Path(__file__).parent.parent / "data"
MODEL_DIR = Path(__file__).parent.parent / "models"
MODEL_DIR.mkdir(exist_ok=True)

CLASSES = ['crazing', 'inclusion', 'patches', 'pitted_surface', 'rolled-in_scale', 'scratches']
NUM_CLASSES = len(CLASSES)
BATCH_SIZE = 32
EPOCHS = 30
LR = 1e-4
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# RF baseline per-class recall for comparison
RF_RECALL = {
    'crazing': 1.000, 'inclusion': 0.783, 'patches': 0.983,
    'pitted_surface': 1.000, 'rolled-in_scale': 1.000, 'scratches': 1.000,
}
RF_ACCURACY = 0.9611
RF_F1 = {
    'crazing': 1.000, 'inclusion': 0.855, 'patches': 0.983,
    'pitted_surface': 0.976, 'rolled-in_scale': 1.000, 'scratches': 0.992,
}


class DefectDataset(Dataset):
    """Load grayscale defect images, convert to 3-channel RGB for pretrained model."""

    def __init__(self, split: str, transform=None):
        self.paths = []
        self.labels = []
        for label_idx, cls in enumerate(CLASSES):
            cls_dir = DATA_DIR / split / cls
            for f in sorted(cls_dir.glob("*")):
                if f.suffix.lower() in ('.jpg', '.png', '.bmp'):
                    self.paths.append(f)
                    self.labels.append(label_idx)
        self.transform = transform

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, idx):
        from PIL import Image
        img = Image.open(self.paths[idx]).convert('RGB')
        if self.transform:
            img = self.transform(img)
        return img, self.labels[idx]


def get_transforms(train: bool = True):
    if train:
        return transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.RandomHorizontalFlip(),
            transforms.RandomRotation(15),
            transforms.ColorJitter(brightness=0.2, contrast=0.2),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406],
                                 std=[0.229, 0.224, 0.225]),
        ])
    else:
        return transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406],
                                 std=[0.229, 0.224, 0.225]),
        ])


def build_model():
    model = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1)
    model.fc = nn.Linear(model.fc.in_features, NUM_CLASSES)
    return model.to(DEVICE)


def train_epoch(model, loader, criterion, optimizer, device):
    model.train()
    running_loss, correct, total = 0.0, 0, 0
    for inputs, targets in loader:
        inputs, targets = inputs.to(device), targets.to(device)
        optimizer.zero_grad()
        outputs = model(inputs)
        loss = criterion(outputs, targets)
        loss.backward()
        optimizer.step()
        running_loss += loss.item() * inputs.size(0)
        _, predicted = outputs.max(1)
        total += targets.size(0)
        correct += predicted.eq(targets).sum().item()
    return running_loss / total, correct / total


@torch.no_grad()
def validate(model, loader, criterion, device):
    model.eval()
    running_loss = 0.0
    all_preds, all_targets = [], []
    for inputs, targets in loader:
        inputs, targets = inputs.to(device), targets.to(device)
        outputs = model(inputs)
        loss = criterion(outputs, targets)
        running_loss += loss.item() * inputs.size(0)
        _, predicted = outputs.max(1)
        all_preds.extend(predicted.cpu().numpy())
        all_targets.extend(targets.cpu().numpy())
    return running_loss / len(all_targets), all_preds, all_targets


def rjust_cell(s, w=8):
    return str(s).rjust(w)


def main():
    import sys
    sys.stdout.reconfigure(line_buffering=True) if hasattr(sys.stdout, "reconfigure") else None
    print("=" * 60)
    print("NEU Defect Classifier — ResNet18 CNN Training")
    print(f"Device: {DEVICE}")
    print("=" * 60)

    # ── Data ──
    print("\n[1/4] Loading data...")
    train_dataset = DefectDataset("train", transform=get_transforms(train=True))
    val_dataset = DefectDataset("validation", transform=get_transforms(train=False))
    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=0)
    print(f"  Train: {len(train_dataset)} images ({NUM_CLASSES} classes)")
    print(f"  Val:   {len(val_dataset)} images")

    # ── Model ──
    print("\n[2/4] Building ResNet18 (pretrained on ImageNet)...")
    model = build_model()
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=LR)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='min', factor=0.5, patience=4 
    )
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"  Trainable parameters: {n_params:,}")

    # ── Train ──
    print(f"\n[3/4] Training {EPOCHS} epochs (lr={LR}, batch={BATCH_SIZE})...")
    best_val_acc = 0.0
    best_epoch = 0
    for epoch in range(1, EPOCHS + 1):
        train_loss, train_acc = train_epoch(model, train_loader, criterion, optimizer, DEVICE)
        val_loss, val_preds, val_targets = validate(model, val_loader, criterion, DEVICE)
        val_acc = accuracy_score(val_targets, val_preds)
        scheduler.step(val_loss)
        marker = " *" if val_acc > best_val_acc else ""
        print(f"  Epoch {epoch:2d} | train loss {train_loss:.4f} acc {train_acc:.4f} | "
              f"val loss {val_loss:.4f} acc {val_acc:.4f}{marker}")
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_epoch = epoch
            torch.save(model.state_dict(), MODEL_DIR / "cnn_model.pth")

    print(f"\n  Best epoch: {best_epoch} (val acc {best_val_acc:.4f})")

    # ── Evaluate with best model ──
    print(f"\n[4/4] Final evaluation (best model from epoch {best_epoch})...")
    model.load_state_dict(torch.load(MODEL_DIR / "cnn_model.pth"))
    _, y_pred, y_true = validate(model, val_loader, criterion, DEVICE)

    acc = accuracy_score(y_true, y_pred)
    prec, rec, f1, _ = precision_recall_fscore_support(y_true, y_pred, average='weighted', zero_division=0)
    p_per, r_per, f_per, _ = precision_recall_fscore_support(y_true, y_pred, average=None, zero_division=0)

    print(f"\n{'─' * 40}")
    print(f"  Accuracy:         {acc:.4f}")
    print(f"  Precision (wtd):  {prec:.4f}")
    print(f"  Recall (wtd):     {rec:.4f}")
    print(f"  F1 Score (wtd):   {f1:.4f}")
    print(f"{'─' * 40}")

    print("\nClassification Report:")
    print(classification_report(y_true, y_pred, target_names=CLASSES, digits=4))

    cm = confusion_matrix(y_true, y_pred)
    print("Confusion Matrix (rows=true, cols=predicted):")
    header = "         " + " ".join(rjust_cell(c[:8], 8) for c in CLASSES)
    print(header)
    for i, cls in enumerate(CLASSES):
        row = " ".join(rjust_cell(cm[i, j], 8) for j in range(NUM_CLASSES))
        print(f"  {cls:<7} {row}")

    # ── Comparison vs RF baseline ──
    print(f"\n{'=' * 60}")
    print("COMPARISON vs RANDOM FOREST BASELINE")
    print(f"{'=' * 60}")
    print(f"\n  {'Metric':<22} {'RF Baseline':>12} {'CNN':>12} {'Delta':>12}")
    print(f"  {'─' * 56}")
    print(f"  {'Accuracy':<22} {RF_ACCURACY:>12.4f} {acc:>12.4f} {acc - RF_ACCURACY:>+12.4f}")
    print(f"  {'Weighted F1':<22} {'':>12} {f1:>12.4f}")
    print()

    print(f"  {'Class':<22} {'RF Recall':>12} {'CNN Recall':>12} {'Improvement':>12}")
    print(f"  {'─' * 56}")
    cnn_wins = 0
    for i, cls in enumerate(CLASSES):
        rf_r = RF_RECALL[cls]
        cnn_r = r_per[i]
        delta = cnn_r - rf_r
        flag = " <<" if delta > 0.01 else ""
        if delta > 0:
            cnn_wins += 1
        print(f"  {cls:<22} {rf_r:>12.4f} {cnn_r:>12.4f} {delta:>+12.4f}{flag}")

    print()
    if acc > RF_ACCURACY:
        print(f"  *** CNN BEATS RF baseline ({acc:.4f} > {RF_ACCURACY:.4f}) ***")
    else:
        print(f"  CNN did not beat RF baseline ({acc:.4f} <= {RF_ACCURACY:.4f})")

    # ── Save metrics ──
    metrics = {
        'accuracy': round(float(acc), 4),
        'precision_weighted': round(float(prec), 4),
        'recall_weighted': round(float(rec), 4),
        'f1_weighted': round(float(f1), 4),
        'per_class': {
            CLASSES[i]: {
                'precision': round(float(p_per[i]), 4),
                'recall': round(float(r_per[i]), 4),
                'f1': round(float(f_per[i]), 4),
            } for i in range(NUM_CLASSES)
        },
        'confusion_matrix': cm.tolist(),
        'rf_baseline_accuracy': RF_ACCURACY,
        'beats_baseline': bool(acc > RF_ACCURACY),
        'n_train': len(train_dataset),
        'n_val': len(val_dataset),
        'model': 'resnet18',
        'pretrained': 'imagenet1k_v1',
        'epochs': EPOCHS,
        'best_epoch': best_epoch,
    }
    with open(MODEL_DIR / "cnn_metrics.json", "w") as f:
        json.dump(metrics, f, indent=2)

    print(f"\nModel saved to models/cnn_model.pth")
    print(f"Metrics saved to models/cnn_metrics.json")


if __name__ == "__main__":
    main()
