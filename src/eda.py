
from pathlib import Path
from collections import Counter

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from PIL import Image, UnidentifiedImageError

from src.config import RAW_DATA_DIR, OUTPUT_DIR


# Original dataset directories
DATASET_DIR = RAW_DATA_DIR / "casting_data" / "casting_data"

CLASS_MAPPING = {
    "def_front": "defective",
    "ok_front": "non_defective"
}

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp"}


def get_images(folder):
    """Return all image paths inside a folder."""
    return sorted(
        path for path in folder.rglob("*")
        if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
    )


def inspect_dataset():
    records = []
    image_sizes = Counter()
    image_modes = Counter()
    sample_images = {"defective": [], "non_defective": []}

    print("\n========== DATASET EDA ==========\n")

    for split in ["train", "test"]:
        print(f"\n--- {split.upper()} DATA ---")

        for original_class, label in CLASS_MAPPING.items():

            folder = DATASET_DIR / split / original_class

            if not folder.exists():
                raise FileNotFoundError(
                    f"Missing dataset folder: {folder}"
                )

            image_paths = get_images(folder)
            valid_count = 0

            for image_path in image_paths:
                try:
                    with Image.open(image_path) as img:
                        img.load()

                        image_sizes[img.size] += 1
                        image_modes[img.mode] += 1

                        records.append({
                            "filename": image_path.name,
                            "split": split,
                            "label": label,
                            "width": img.width,
                            "height": img.height,
                            "mode": img.mode
                        })

                        if len(sample_images[label]) < 8:
                            sample_images[label].append(image_path)

                        valid_count += 1

                except (OSError, UnidentifiedImageError):
                    print(f"Corrupted image: {image_path}")

            print(f"{label}: {valid_count} valid images")

    df = pd.DataFrame(records)

    if df.empty:
        raise ValueError("No valid images were found.")

    # Save image metadata
    report_dir = OUTPUT_DIR / "reports"
    plot_dir = OUTPUT_DIR / "plots"

    report_dir.mkdir(parents=True, exist_ok=True)
    plot_dir.mkdir(parents=True, exist_ok=True)

    df.to_csv(report_dir / "dataset_metadata.csv", index=False)

    print("\n========== IMAGE INFORMATION ==========")

    print("\nImage dimensions:")
    print(image_sizes)

    print("\nImage modes:")
    print(image_modes)

    print("\nClass distribution:")
    print(
        df.groupby(["split", "label"])
        .size()
        .unstack(fill_value=0)
    )

    # Class distribution chart
    class_counts = df.groupby("label").size()

    plt.figure(figsize=(7, 5))
    class_counts.plot(kind="bar")

    plt.title("Casting Dataset Class Distribution")
    plt.xlabel("Class")
    plt.ylabel("Number of Images")
    plt.xticks(rotation=0)
    plt.tight_layout()

    plt.savefig(plot_dir / "class_distribution.png")
    plt.close()

    # Display sample images
    fig, axes = plt.subplots(2, 8, figsize=(16, 5))

    for row, label in enumerate(["defective", "non_defective"]):
        for col, image_path in enumerate(sample_images[label]):

            with Image.open(image_path) as img:
                axes[row, col].imshow(img.convert("L"), cmap="gray")

            axes[row, col].set_title(label, fontsize=8)
            axes[row, col].axis("off")

        # Hide unused columns
        for col in range(len(sample_images[label]), 8):
            axes[row, col].axis("off")

    plt.suptitle("Sample Casting Product Images")
    plt.tight_layout()

    plt.savefig(plot_dir / "sample_images.png")
    plt.close()

    print("\nEDA completed successfully!")
    print(f"Metadata: {report_dir / 'dataset_metadata.csv'}")
    print(f"Plots: {plot_dir}")


if __name__ == "__main__":
    inspect_dataset()
