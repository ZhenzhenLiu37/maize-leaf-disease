
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split


# Project root: the parent directory of src/
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data" / "raw"
OUTPUT_DIR = PROJECT_ROOT / "data" / "processed"

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

# Keep a fixed class order throughout the project.
CLASS_MAPPING = {
    "Corn_(maize)___Cercospora_leaf_spot Gray_leaf_spot":
        "Gray Leaf Spot",
    "Corn_(maize)___Common_rust_":
        "Common Rust",
    "Corn_(maize)___Northern_Leaf_Blight":
        "Northern Leaf Blight",
    "Corn_(maize)___healthy":
        "Healthy",
}

RANDOM_SEED = 42


def collect_images():
    """Collect image paths and their corresponding class labels."""
    records = []

    for folder_name, class_name in CLASS_MAPPING.items():
        class_dir = DATA_DIR / folder_name

        if not class_dir.is_dir():
            raise FileNotFoundError(
                f"Class directory not found: {class_dir}"
            )

        image_paths = sorted(
            path
            for path in class_dir.rglob("*")
            if path.is_file()
            and path.suffix.lower() in IMAGE_EXTENSIONS
        )

        for image_path in image_paths:
            records.append({
                "image_path": image_path.relative_to(
                    PROJECT_ROOT
                ).as_posix(),
                "class_name": class_name,
            })

    if not records:
        raise ValueError("No images found in the dataset.")

    return pd.DataFrame(records)


def create_splits(df):
    """Create stratified 70% / 15% / 15% splits."""

    # First, reserve 15% for the final test set.
    train_val, test = train_test_split(
        df,
        test_size=0.15,
        random_state=RANDOM_SEED,
        stratify=df["class_name"],
    )

    # Split the remaining 85% so validation is 15% of all data.
    train, val = train_test_split(
        train_val,
        test_size=0.15 / 0.85,
        random_state=RANDOM_SEED,
        stratify=train_val["class_name"],
    )

    train = train.copy()
    val = val.copy()
    test = test.copy()

    train["split"] = "train"
    val["split"] = "val"
    test["split"] = "test"

    return pd.concat(
        [train, val, test],
        ignore_index=True,
    )


def main():
    if not DATA_DIR.is_dir():
        raise FileNotFoundError(
            f"Dataset directory not found: {DATA_DIR}"
        )

    df = collect_images()
    split_df = create_splits(df)

    # Check that every image path appears only once.
    assert split_df["image_path"].is_unique

    # Check that all four classes appear in each split.
    expected_classes = set(CLASS_MAPPING.values())

    for split_name in ["train", "val", "test"]:
        actual_classes = set(
            split_df.loc[
                split_df["split"] == split_name,
                "class_name",
            ]
        )
        assert actual_classes == expected_classes

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    output_path = OUTPUT_DIR / "split_manifest.csv"
    split_df.to_csv(output_path, index=False)

    print(f"Total images: {len(split_df)}")
    print(f"Saved split manifest to: {output_path}")
    print("\nSplit sizes:")
    print(split_df["split"].value_counts().to_string())

    print("\nClass distribution:")
    print(
        pd.crosstab(
            split_df["class_name"],
            split_df["split"],
            margins=True,
        ).to_string()
    )


if __name__ == "__main__":
    main()
