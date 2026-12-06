
import shutil
import pandas as pd

from sklearn.model_selection import train_test_split

from src.config import (
    RAW_DATA_DIR,
    PROCESSED_DATA_DIR,
    RANDOM_SEED
)

# Actual dataset location
SOURCE_DIR = RAW_DATA_DIR / "casting_data" / "casting_data"

# Original folder names and our class names
CLASS_MAPPING = {
    "def_front": "defective",
    "ok_front": "non_defective"
}

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp"}

VALIDATION_SIZE = 0.15


def collect_images(split_name):
    """Collect image paths and their corresponding labels."""

    image_paths = []
    labels = []

    for original_class, label in CLASS_MAPPING.items():

        class_dir = SOURCE_DIR / split_name / original_class

        if not class_dir.exists():
            raise FileNotFoundError(
                f"Folder not found: {class_dir}"
            )

        files = sorted(
            path for path in class_dir.rglob("*")
            if path.is_file()
            and path.suffix.lower() in IMAGE_EXTENSIONS
        )

        image_paths.extend(files)
        labels.extend([label] * len(files))

    return image_paths, labels


def create_output_folders():
    """Create clean train, validation and test folders."""

    if PROCESSED_DATA_DIR.exists():
        shutil.rmtree(PROCESSED_DATA_DIR)

    for split in ["train", "val", "test"]:
        for label in CLASS_MAPPING.values():

            folder = PROCESSED_DATA_DIR / split / label
            folder.mkdir(parents=True, exist_ok=True)


def copy_images(paths, labels, split_name):
    """Copy images into their respective folders."""

    records = []

    for index, (source_path, label) in enumerate(
        zip(paths, labels)
    ):

        destination_dir = (
            PROCESSED_DATA_DIR / split_name / label
        )

        destination_name = (
            f"{index:06d}_{source_path.name}"
        )

        destination_path = destination_dir / destination_name

        shutil.copy2(source_path, destination_path)

        records.append({
            "filename": destination_name,
            "original_path": str(source_path),
            "split": split_name,
            "label": label
        })

    return records


def prepare_dataset():

    # Collect original training and official test images
    train_paths, train_labels = collect_images("train")
    test_paths, test_labels = collect_images("test")

    if not train_paths or not test_paths:
        raise ValueError("No images found. Check dataset folders.")

    print("Original dataset counts:")
    print(f"Training images: {len(train_paths)}")
    print(f"Official test images: {len(test_paths)}")

    # Divide original training data into train and validation
    (
        new_train_paths,
        val_paths,
        new_train_labels,
        val_labels
    ) = train_test_split(
        train_paths,
        train_labels,
        test_size=VALIDATION_SIZE,
        random_state=RANDOM_SEED,
        stratify=train_labels
    )

    # Create output directory structure
    create_output_folders()

    # Copy each split
    records = []

    records.extend(
        copy_images(new_train_paths, new_train_labels, "train")
    )

    records.extend(
        copy_images(val_paths, val_labels, "val")
    )

    records.extend(
        copy_images(test_paths, test_labels, "test")
    )

    # Save dataset manifest
    manifest = pd.DataFrame(records)

    report_dir = PROCESSED_DATA_DIR.parent.parent / "outputs" / "reports"
    report_dir.mkdir(parents=True, exist_ok=True)

    manifest.to_csv(
        report_dir / "dataset_split_manifest.csv",
        index=False
    )

    # Display final distribution
    print("\nFinal dataset distribution:")

    print(
        pd.crosstab(
            manifest["split"],
            manifest["label"],
            margins=True
        )
    )

    print("\nDataset preparation completed successfully!")


if __name__ == "__main__":
    prepare_dataset()
