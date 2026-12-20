
from pathlib import Path
import json

import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch.utils.data import Dataset, DataLoader
from torchvision.models import mobilenet_v2, MobileNet_V2_Weights


# --------------------------------------------------
# 1. Paths and settings
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parent.parent

MANIFEST_PATH = (
    PROJECT_ROOT / "data" / "processed" / "split_manifest.csv"
)

FEATURE_DIR = PROJECT_ROOT / "data" / "processed" / "features"

BATCH_SIZE = 16

SPLITS = ["train", "val", "test"]

CLASS_NAMES = [
    "Gray Leaf Spot",
    "Common Rust",
    "Northern Leaf Blight",
    "Healthy",
]

CLASS_TO_IDX = {
    name: index for index, name in enumerate(CLASS_NAMES)
}


# --------------------------------------------------
# 2. Dataset
# --------------------------------------------------

class MaizeFeatureDataset(Dataset):
    def __init__(self, dataframe, transform):
        self.dataframe = dataframe.reset_index(drop=True)
        self.transform = transform

    def __len__(self):
        return len(self.dataframe)

    def __getitem__(self, index):
        row = self.dataframe.iloc[index]

        image_path = PROJECT_ROOT / row["image_path"]
        class_name = row["class_name"]

        with Image.open(image_path) as image:
            image = image.convert("RGB")
            image = self.transform(image)

        label = CLASS_TO_IDX[class_name]

        return image, label


# --------------------------------------------------
# 3. Device selection
# --------------------------------------------------

def get_device():
    if torch.backends.mps.is_available():
        return torch.device("mps")

    if torch.cuda.is_available():
        return torch.device("cuda")

    return torch.device("cpu")


# --------------------------------------------------
# 4. Extract features
# --------------------------------------------------

def extract_features(model, loader, device):
    all_features = []
    all_labels = []

    model.eval()

    with torch.no_grad():
        for images, labels in loader:
            # Move images to the selected device (MPS or CPU)
            images = images.to(device)

            # Extract convolutional features using MobileNetV2
            features = model.features(images)

            # Apply adaptive average pooling
            features = torch.nn.functional.adaptive_avg_pool2d(
                features, (1, 1)
            )

            # Flatten features into 1D vectors
            features = torch.flatten(features, 1)

            # Move features to CPU and convert to NumPy
            all_features.append(features.cpu().numpy())
            all_labels.append(labels.numpy())

    # Combine all batches into NumPy arrays
    X = np.concatenate(all_features, axis=0)
    y = np.concatenate(all_labels, axis=0)

    print(f"Extracted features shape: {X.shape}")
    print(f"Labels shape: {y.shape}")

    return X, y

# --------------------------------------------------
# 5. Main pipeline
# --------------------------------------------------

def main():
    if not MANIFEST_PATH.exists():
        raise FileNotFoundError(
            f"Manifest not found: {MANIFEST_PATH}. "
            "Run src/dataset.py first."
        )

    FEATURE_DIR.mkdir(parents=True, exist_ok=True)

    dataframe = pd.read_csv(MANIFEST_PATH)

    if not set(dataframe["class_name"]).issubset(CLASS_TO_IDX):
        raise ValueError("Unexpected class name in manifest.")

    # Load pretrained MobileNetV2.
    weights = MobileNet_V2_Weights.DEFAULT
    model = mobilenet_v2(weights=weights)

    # Use pretrained ImageNet preprocessing.
    transform = weights.transforms()

    device = get_device()
    model = model.to(device)
    model.eval()

    print(f"Device: {device}")
    print("Model: MobileNetV2")
    print("Feature dimension: 1280")
    print(f"Images in manifest: {len(dataframe)}")
    print(f"Feature output: {FEATURE_DIR}\n")

    # Save class mapping for later prediction.
    with open(FEATURE_DIR / "classes.json", "w") as file:
        json.dump(CLASS_TO_IDX, file, indent=4)

    for split_name in SPLITS:
        split_df = dataframe[
            dataframe["split"] == split_name
        ].reset_index(drop=True)

        if split_df.empty:
            raise ValueError(f"No images found for {split_name}.")

        feature_path = (
            FEATURE_DIR / f"{split_name}_features.npy"
        )
        label_path = (
            FEATURE_DIR / f"{split_name}_labels.npy"
        )

        # Reuse existing cache if both files are available.
        if feature_path.exists() and label_path.exists():
            cached_X = np.load(feature_path, mmap_mode="r")

            if cached_X.shape != (len(split_df), 1280):
                print(f"Cache mismatch for {split_name}; rebuilding.")
            else:
                cached_y = np.load(label_path)

                if (
                    cached_y.shape == (len(split_df),)
                    and np.array_equal(
                        cached_y,
                        split_df["class_name"]
                        .map(CLASS_TO_IDX)
                        .to_numpy(dtype=np.int64),
                    )
                ):
                    print(
                        f"{split_name}: using cached features "
                        f"{cached_X.shape}"
                    )
                    continue

                print(f"Label mismatch for {split_name}; rebuilding.")

        dataset = MaizeFeatureDataset(
            split_df,
            transform=transform,
        )

        loader = DataLoader(
            dataset,
            batch_size=BATCH_SIZE,
            shuffle=False,
            num_workers=0,
        )

        print(
            f"Extracting {split_name} features "
            f"({len(dataset)} images)..."
        )

        X, y = extract_features(model, loader, device)

        np.save(feature_path, X)
        np.save(label_path, y)

        print(f"  Features: {X.shape}")
        print(f"  Labels:   {y.shape}")
        print(f"  Saved:    {feature_path}\n")

    print("Feature extraction completed successfully.")


if __name__ == "__main__":
    main()
