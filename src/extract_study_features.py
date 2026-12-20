"""
Build the two feature sets used by the selection study. In both, the training
set is part B (30% of the original training split, never seen by the
fine-tuned backbone); validation and test are the original splits.

    data/processed_fz/features/   frozen ImageNet MobileNetV2 features
                                  (re-uses data/processed/features, part B only)
    data/processed_ft/features/   features from the backbone fine-tuned on
                                  part A (models/mobilenetv2_partA.pt)

Run once after `python src/finetune_cnn.py --mode partA`:
    python src/extract_study_features.py
"""

import argparse
import json

import numpy as np
import torch
from torch.utils.data import DataLoader

from finetune_cnn import (MODEL_DIR, ImageDataset, build_model, eval_transform,
                          get_device)
from ft_common import (CLASS_NAMES, CLASS_TO_IDX, PROJECT_ROOT, load_manifest,
                       train_rows_with_part)

PROCESSED = PROJECT_ROOT / "data" / "processed"


def labels_of(df):
    return df["class_name"].map(CLASS_TO_IDX).to_numpy(dtype=np.int64)


def save_set(out_dir, arrays):
    out_dir.mkdir(parents=True, exist_ok=True)
    for split, (X, y) in arrays.items():
        np.save(out_dir / f"{split}_features.npy", X)
        np.save(out_dir / f"{split}_labels.npy", y)
        print(f"  {split}: {X.shape}")
    with open(out_dir / "classes.json", "w") as f:
        json.dump(CLASS_TO_IDX, f, indent=4)
    print("  saved to", out_dir)


@torch.no_grad()
def extract(model, df, device, batch_size=32):
    loader = DataLoader(ImageDataset(df, eval_transform()),
                        batch_size=batch_size, shuffle=False, num_workers=0)
    model.eval()
    feats = []
    for images, _ in loader:
        f = model.features(images.to(device))
        f = torch.nn.functional.adaptive_avg_pool2d(f, (1, 1))
        feats.append(torch.flatten(f, 1).cpu().numpy())
    return np.concatenate(feats)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--which", choices=["frozen", "finetuned", "both"], default="both")
    args = p.parse_args()

    manifest = load_manifest()
    train_all = train_rows_with_part(manifest)        # manifest order
    train_b = train_all[train_all["part"] == "B"]
    val_df = manifest[manifest["split"] == "val"].reset_index(drop=True)
    test_df = manifest[manifest["split"] == "test"].reset_index(drop=True)
    print(f"Part B (selection/SVM training set): {len(train_b)} images")
    print(train_b["class_name"].value_counts().to_string())

    if args.which in ("frozen", "both"):
        print("\nFrozen ImageNet features (part B only):")
        feat_dir = PROCESSED / "features"
        X_tr = np.load(feat_dir / "train_features.npy")
        y_tr = np.load(feat_dir / "train_labels.npy")
        assert len(X_tr) == len(train_all)
        assert np.array_equal(y_tr, labels_of(train_all)), "label order mismatch"
        mask = (train_all["part"] == "B").to_numpy()
        save_set(PROJECT_ROOT / "data" / "processed_fz" / "features", {
            "train": (X_tr[mask], y_tr[mask]),
            "val": (np.load(feat_dir / "val_features.npy"),
                    np.load(feat_dir / "val_labels.npy")),
            "test": (np.load(feat_dir / "test_features.npy"),
                     np.load(feat_dir / "test_labels.npy")),
        })

    if args.which in ("finetuned", "both"):
        print("\nFine-tuned features (backbone trained on part A only):")
        ckpt = MODEL_DIR / "mobilenetv2_partA.pt"
        if not ckpt.exists():
            raise SystemExit(f"{ckpt} not found. Run: "
                             "python src/finetune_cnn.py --mode partA")
        device = get_device()
        model = build_model(pretrained=False)
        model.load_state_dict(torch.load(ckpt, map_location="cpu"))
        model = model.to(device)

        save_set(PROJECT_ROOT / "data" / "processed_ft" / "features", {
            "train": (extract(model, train_b, device), labels_of(train_b)),
            "val": (extract(model, val_df, device), labels_of(val_df)),
            "test": (extract(model, test_df, device), labels_of(test_df)),
        })

    print("\nDone.")


if __name__ == "__main__":
    main()
