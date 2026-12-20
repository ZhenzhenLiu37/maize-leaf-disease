"""
Shared helpers for the fine-tuning extension (no torch import here).

The training split of split_manifest.csv is divided once into
    part A (70%): used to fine-tune the CNN backbone
    part B (30%): never seen by the backbone; used for feature selection and
                  for training the final SVM
The partition is stored in data/processed/ft_partition.csv so that every
script uses exactly the same images.
"""

from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

PROJECT_ROOT = Path(__file__).resolve().parent.parent
MANIFEST_PATH = PROJECT_ROOT / "data" / "processed" / "split_manifest.csv"
PARTITION_PATH = PROJECT_ROOT / "data" / "processed" / "ft_partition.csv"

# Same order as classes.json / feature_extraction.py
CLASS_NAMES = ["Gray Leaf Spot", "Common Rust", "Northern Leaf Blight", "Healthy"]
CLASS_TO_IDX = {name: i for i, name in enumerate(CLASS_NAMES)}

SEED = 42
PART_B_FRACTION = 0.30


def load_manifest():
    df = pd.read_csv(MANIFEST_PATH)
    if not set(df["class_name"]).issubset(CLASS_TO_IDX):
        raise ValueError("Unexpected class name in manifest.")
    return df


def get_partition(manifest=None):
    """Return a DataFrame (image_path, part) with part in {'A', 'B'} for the
    training rows. Created on first use, then reused."""
    manifest = load_manifest() if manifest is None else manifest
    train = manifest[manifest["split"] == "train"]

    if PARTITION_PATH.exists():
        part = pd.read_csv(PARTITION_PATH)
        if set(part["image_path"]) != set(train["image_path"]):
            raise ValueError(
                f"{PARTITION_PATH} does not match the training split. "
                "Delete it only if you are sure the manifest changed."
            )
        return part

    part_a, part_b = train_test_split(
        train, test_size=PART_B_FRACTION,
        random_state=SEED, stratify=train["class_name"],
    )
    part = pd.concat([
        part_a.assign(part="A"), part_b.assign(part="B"),
    ])[["image_path", "class_name", "part"]]
    part.to_csv(PARTITION_PATH, index=False)
    print(f"Created {PARTITION_PATH}: A={len(part_a)}, B={len(part_b)}")
    return part


def train_rows_with_part(manifest=None):
    """Training rows in manifest order, with a 'part' column."""
    manifest = load_manifest() if manifest is None else manifest
    train = manifest[manifest["split"] == "train"].reset_index(drop=True)
    part = get_partition(manifest).set_index("image_path")["part"]
    train["part"] = train["image_path"].map(part)
    assert train["part"].notna().all()
    return train
