
from pathlib import Path
from PIL import Image

# Dataset directory
DATA_DIR = Path("data/raw")

# Supported image formats
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

def check_dataset():
    if not DATA_DIR.exists():
        print(f"Error: Dataset directory not found: {DATA_DIR}")
        return

    total_images = 0
    total_invalid = 0

    print("Checking PlantVillage maize dataset...\n")

    # Each immediate subdirectory is treated as a class
    class_dirs = sorted(
        path for path in DATA_DIR.iterdir() if path.is_dir()
    )

    if not class_dirs:
        print("No class folders found. Please check data/raw.")
        return

    for class_dir in class_dirs:
        image_paths = [
            path
            for path in class_dir.rglob("*")
            if path.is_file()
            and path.suffix.lower() in IMAGE_EXTENSIONS
        ]

        valid_count = 0
        invalid_count = 0

        for image_path in image_paths:
            try:
                with Image.open(image_path) as img:
                    img.verify()
                valid_count += 1
            except Exception:
                invalid_count += 1
                print(f"Invalid image: {image_path}")

        total_images += valid_count
        total_invalid += invalid_count

        print(
            f"{class_dir.name}: "
            f"{valid_count} valid images, "
            f"{invalid_count} invalid images"
        )

    print("\n--- Summary ---")
    print(f"Valid images: {total_images}")
    print(f"Invalid images: {total_invalid}")
    print(f"Total checked: {total_images + total_invalid}")


if __name__ == "__main__":
    check_dataset()
