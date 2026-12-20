"""
Fine-tune MobileNetV2 on the maize leaf images.

--mode full   fine-tune on the whole training split. This is the "standard CNN"
              baseline (end-to-end softmax classifier) for Objective 4.
--mode partA  fine-tune on part A (70%) of the training split only. This model
              is the backbone for the feature-selection study; part B (30%)
              stays unseen by the backbone (see ft_common.py).

Training uses data augmentation (rotation, flips, random resized crop, colour
jitter). The validation split picks the best epoch (macro-F1). The test split is
only touched with --eval-test; do that once, for the final model.

Examples:
    python src/finetune_cnn.py --mode partA
    python src/finetune_cnn.py --mode full --eval-test

Outputs: models/mobilenetv2_<mode>.pt, *_history.csv, *_summary.json
"""

import argparse
import copy
import csv
import json
import random
import time

import numpy as np
import torch
from PIL import Image
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, recall_score
from torch import nn
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
from torchvision.models import MobileNet_V2_Weights, mobilenet_v2

from ft_common import (CLASS_NAMES, CLASS_TO_IDX, PROJECT_ROOT, load_manifest,
                       train_rows_with_part)

MODEL_DIR = PROJECT_ROOT / "models"


# --------------------------------------------------
# Data and model
# --------------------------------------------------

class ImageDataset(Dataset):
    def __init__(self, dataframe, transform):
        self.df = dataframe.reset_index(drop=True)
        self.transform = transform

    def __len__(self):
        return len(self.df)

    def __getitem__(self, index):
        row = self.df.iloc[index]
        with Image.open(PROJECT_ROOT / row["image_path"]) as image:
            image = self.transform(image.convert("RGB"))
        return image, CLASS_TO_IDX[row["class_name"]]


def train_transform():
    return transforms.Compose([
        transforms.Resize(256),
        transforms.RandomResizedCrop(224, scale=(0.7, 1.0)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomVerticalFlip(),
        transforms.RandomRotation(20),
        transforms.ColorJitter(brightness=0.2, contrast=0.2),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                             std=[0.229, 0.224, 0.225]),
    ])


def eval_transform():
    # Same preprocessing as feature_extraction.py
    return MobileNet_V2_Weights.DEFAULT.transforms()


def build_model(pretrained=True):
    weights = MobileNet_V2_Weights.DEFAULT if pretrained else None
    model = mobilenet_v2(weights=weights)
    model.classifier[1] = nn.Linear(model.last_channel, len(CLASS_NAMES))
    return model


def get_device():
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


# --------------------------------------------------
# Training / evaluation
# --------------------------------------------------

def train_one_epoch(model, loader, device, optimizer, criterion):
    model.train()
    total_loss, correct, n = 0.0, 0, 0
    for images, labels in loader:
        images, labels = images.to(device), labels.to(device)
        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()

        total_loss += loss.item() * len(labels)
        correct += (outputs.argmax(1) == labels).sum().item()
        n += len(labels)
    return total_loss / n, correct / n


@torch.no_grad()
def predict(model, loader, device):
    model.eval()
    preds, labels_all = [], []
    for images, labels in loader:
        outputs = model(images.to(device))
        preds.append(outputs.argmax(1).cpu().numpy())
        labels_all.append(labels.numpy())
    return np.concatenate(labels_all), np.concatenate(preds)


def metrics(y_true, y_pred):
    recalls = recall_score(y_true, y_pred, average=None, labels=list(range(len(CLASS_NAMES))))
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro")),
        "per_class_recall": {n: float(r) for n, r in zip(CLASS_NAMES, recalls)},
    }


@torch.no_grad()
def time_single_image_cpu(model, repeats=50):
    """Median forward time for one 224x224 image on the CPU (ms)."""
    model = copy.deepcopy(model).cpu().eval()
    x = torch.randn(1, 3, 224, 224)
    for _ in range(10):
        model(x)
    times = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        model(x)
        times.append(time.perf_counter() - t0)
    return float(np.median(times) * 1000)


# --------------------------------------------------
# Main
# --------------------------------------------------

def parse_args():
    p = argparse.ArgumentParser(description="Fine-tune MobileNetV2")
    p.add_argument("--mode", choices=["full", "partA"], required=True)
    p.add_argument("--epochs", type=int, default=8)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--weight-decay", type=float, default=1e-4)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--num-workers", type=int, default=0)
    p.add_argument("--eval-test", action="store_true",
                   help="evaluate the best model on the TEST split (do this once)")
    return p.parse_args()


def main():
    args = parse_args()
    set_seed(args.seed)
    device = get_device()

    manifest = load_manifest()
    train_df = train_rows_with_part(manifest)
    if args.mode == "partA":
        train_df = train_df[train_df["part"] == "A"]
    val_df = manifest[manifest["split"] == "val"]
    test_df = manifest[manifest["split"] == "test"]

    print(f"Mode: {args.mode} | device: {device}")
    print(f"Train {len(train_df)} | Val {len(val_df)} | Test {len(test_df)} (test untouched)")

    train_loader = DataLoader(ImageDataset(train_df, train_transform()),
                              batch_size=args.batch_size, shuffle=True,
                              num_workers=args.num_workers)
    val_loader = DataLoader(ImageDataset(val_df, eval_transform()),
                            batch_size=args.batch_size, shuffle=False,
                            num_workers=args.num_workers)

    model = build_model(pretrained=True).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr,
                                  weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)

    MODEL_DIR.mkdir(exist_ok=True)
    stem = f"mobilenetv2_{args.mode}"
    best = {"macro_f1": -1.0, "epoch": 0, "state": None, "val": None}
    history = []
    start = time.time()

    for epoch in range(1, args.epochs + 1):
        t0 = time.time()
        train_loss, train_acc = train_one_epoch(model, train_loader, device,
                                                optimizer, criterion)
        scheduler.step()
        y_val, p_val = predict(model, val_loader, device)
        val = metrics(y_val, p_val)

        history.append({"epoch": epoch, "train_loss": round(train_loss, 4),
                        "train_acc": round(train_acc, 4),
                        "val_acc": round(val["accuracy"], 4),
                        "val_macro_f1": round(val["macro_f1"], 4),
                        "sec": round(time.time() - t0, 1)})
        print(f"Epoch {epoch:>2}/{args.epochs} | loss {train_loss:.4f} | "
              f"train acc {train_acc:.4f} | val acc {val['accuracy']:.4f} | "
              f"val macro-F1 {val['macro_f1']:.4f} | {time.time() - t0:.0f}s")

        if val["macro_f1"] > best["macro_f1"]:
            best = {"macro_f1": val["macro_f1"], "epoch": epoch, "val": val,
                    "state": {k: v.detach().cpu().clone()
                              for k, v in model.state_dict().items()}}

    torch.save(best["state"], MODEL_DIR / f"{stem}.pt")
    with open(MODEL_DIR / f"{stem}_history.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(history[0].keys()))
        writer.writeheader()
        writer.writerows(history)

    summary = {
        "config": vars(args),
        "train_images": len(train_df),
        "best_epoch": best["epoch"],
        "validation": best["val"],
        "train_minutes": round((time.time() - start) / 60, 1),
    }
    print(f"\nBest epoch {best['epoch']}: val acc {best['val']['accuracy']:.4f}, "
          f"macro-F1 {best['val']['macro_f1']:.4f}")

    if args.eval_test:
        model.load_state_dict(best["state"])
        test_loader = DataLoader(ImageDataset(test_df, eval_transform()),
                                 batch_size=args.batch_size, shuffle=False,
                                 num_workers=args.num_workers)
        y_test, p_test = predict(model, test_loader, device)
        summary["test"] = metrics(y_test, p_test)
        summary["test"]["confusion_matrix"] = confusion_matrix(
            y_test, p_test, labels=list(range(len(CLASS_NAMES)))).tolist()
        summary["cpu_forward_ms_per_image"] = time_single_image_cpu(model)
        print(f"TEST: acc {summary['test']['accuracy']:.4f}, "
              f"macro-F1 {summary['test']['macro_f1']:.4f}, "
              f"CPU forward {summary['cpu_forward_ms_per_image']:.1f} ms/image")

    with open(MODEL_DIR / f"{stem}_summary.json", "w") as f:
        json.dump(summary, f, indent=2)
    print("Saved to:", MODEL_DIR)


if __name__ == "__main__":
    main()
