
from pathlib import Path
import hashlib

import cv2
import numpy as np
import pandas as pd

from src.config import PROCESSED_DATA_DIR, REPORT_DIR


# --------------------------------------------------
# 1. CONFIGURATION
# --------------------------------------------------

SPLITS = ["train", "val", "test"]

# pHash Hamming distance:
# Lower distance means images are more similar.
# <= 6 is a conservative initial threshold.
PHASH_DISTANCE_THRESHOLD = 6

IMAGE_EXTENSIONS = {
    ".jpg", ".jpeg", ".png", ".bmp", ".webp"
}

REPORT_DIR.mkdir(parents=True, exist_ok=True)

# Lookup table for fast Hamming-distance calculation.
HAMMING_LOOKUP = np.array(
    [bin(i).count("1") for i in range(256)],
    dtype=np.uint8
)


# --------------------------------------------------
# 2. FIND DATASET IMAGES
# --------------------------------------------------

def get_images(split_name):

    split_path = PROCESSED_DATA_DIR / split_name

    if not split_path.exists():
        raise FileNotFoundError(
            f"Dataset split not found: {split_path}"
        )

    image_paths = [
        path
        for path in split_path.rglob("*")
        if path.is_file()
        and path.suffix.lower() in IMAGE_EXTENSIONS
    ]

    return sorted(image_paths)


# --------------------------------------------------
# 3. EXACT DUPLICATE HASH
# --------------------------------------------------

def calculate_sha256(image_path):

    sha256 = hashlib.sha256()

    with open(image_path, "rb") as file:

        for chunk in iter(
            lambda: file.read(4096),
            b""
        ):
            sha256.update(chunk)

    return sha256.hexdigest()


# --------------------------------------------------
# 4. PERCEPTUAL HASH
# --------------------------------------------------

def calculate_phash(image_path):

    image = cv2.imread(str(image_path))

    if image is None:
        raise ValueError(
            f"Could not read image: {image_path}"
        )

    # Convert the image to grayscale.
    gray = cv2.cvtColor(
        image,
        cv2.COLOR_BGR2GRAY
    )

    # Resize to 32 x 32 for DCT processing.
    resized = cv2.resize(
        gray,
        (32, 32),
        interpolation=cv2.INTER_AREA
    )

    # Convert to float32 and apply Discrete Cosine Transform.
    dct = cv2.dct(
        np.float32(resized)
    )

    # Keep the top-left 8 x 8 low-frequency region.
    low_frequency = dct[:8, :8]

    # Exclude the first value (DC component) when
    # calculating the median threshold.
    median_value = np.median(
        low_frequency.flatten()[1:]
    )

    # Convert frequency values into binary values.
    bits = low_frequency > median_value

    # Convert 64 binary values into one integer.
    hash_value = 0

    for bit in bits.flatten():

        hash_value = (
            (hash_value << 1) | int(bit)
        )

    return hash_value


# --------------------------------------------------
# 5. COLLECT IMAGE INFORMATION
# --------------------------------------------------

def collect_image_information():

    records = []

    for split_name in SPLITS:

        image_paths = get_images(split_name)

        print(
            f"{split_name}: {len(image_paths)} images"
        )

        for index, image_path in enumerate(image_paths):

            try:

                sha256 = calculate_sha256(image_path)

                phash = calculate_phash(image_path)

                records.append({
                    "split": split_name,
                    "class_name": image_path.parent.name,
                    "image_path": str(image_path),
                    "sha256": sha256,
                    "phash": phash
                })

            except Exception as error:

                print(
                    f"Skipping {image_path}: {error}"
                )

        print(
            f"Completed hashing: {split_name}"
        )

    return pd.DataFrame(records)


# --------------------------------------------------
# 6. FIND EXACT DUPLICATES ACROSS SPLITS
# --------------------------------------------------


def find_exact_duplicates(image_df):

    duplicate_pairs = []

    # Group images that have identical file hashes.
    for _, group in image_df.groupby("sha256"):

        if len(group) < 2:
            continue

        # Compare only images from different splits.
        records = group.to_dict("records")

        for i in range(len(records)):

            for j in range(i + 1, len(records)):

                first = records[i]
                second = records[j]

                if first["split"] == second["split"]:
                    continue

                duplicate_pairs.append({
                    "split_1": first["split"],
                    "class_1": first["class_name"],
                    "image_1": first["image_path"],
                    "split_2": second["split"],
                    "class_2": second["class_name"],
                    "image_2": second["image_path"]
                })

    columns = [
        "split_1", "class_1", "image_1",
        "split_2", "class_2", "image_2"
    ]

    return pd.DataFrame(
        duplicate_pairs,
        columns=columns
    )



# --------------------------------------------------
# 7. FIND NEAR DUPLICATES USING pHash
# --------------------------------------------------

def find_near_duplicates(
    image_df,
    max_distance=PHASH_DISTANCE_THRESHOLD
):

    duplicate_pairs = []

    split_pairs = [
        ("train", "val"),
        ("train", "test"),
        ("val", "test")
    ]

    for split_a, split_b in split_pairs:

        print(
            f"\nComparing {split_a} vs {split_b}..."
        )

        data_a = image_df[
            image_df["split"] == split_a
        ].reset_index(drop=True)

        data_b = image_df[
            image_df["split"] == split_b
        ].reset_index(drop=True)

        hashes_a = np.array(
            data_a["phash"].tolist(),
            dtype=np.uint64
        )

        hashes_b = np.array(
            data_b["phash"].tolist(),
            dtype=np.uint64
        )

        # Process a small group at a time to avoid
        # allocating a very large distance matrix.
        chunk_size = 128

        for start in range(
            0,
            len(hashes_a),
            chunk_size
        ):

            end = min(
                start + chunk_size,
                len(hashes_a)
            )

            chunk = hashes_a[start:end]

            # XOR identifies differing hash bits.
            xor_values = np.bitwise_xor(
                chunk[:, None],
                hashes_b[None, :]
            )

            # Convert each 64-bit XOR value into 8 bytes.
            xor_bytes = xor_values.view(
                np.uint8
            ).reshape(
                len(chunk),
                len(hashes_b),
                8
            )

            # Count the differing bits.
            distances = HAMMING_LOOKUP[
                xor_bytes
            ].sum(axis=2)

            # Find pairs within the chosen distance.
            row_indices, col_indices = np.where(
                distances <= max_distance
            )

            for row_index, col_index in zip(
                row_indices,
                col_indices
            ):

                first = data_a.iloc[
                    start + row_index
                ]

                second = data_b.iloc[
                    col_index
                ]

                distance = int(
                    distances[row_index, col_index]
                )

                duplicate_pairs.append({
                    "split_1": split_a,
                    "class_1": first["class_name"],
                    "image_1": first["image_path"],
                    "split_2": split_b,
                    "class_2": second["class_name"],
                    "image_2": second["image_path"],
                    "phash_distance": distance
                })

        print(
            f"Finished comparison: {split_a} vs {split_b}"
        )

    columns = [
        "split_1", "class_1", "image_1",
        "split_2", "class_2", "image_2",
        "phash_distance"
    ]

    return pd.DataFrame(
        duplicate_pairs,
        columns=columns
    )


# --------------------------------------------------
# 8. RUN THE AUDIT
# --------------------------------------------------

def main():

    print("\n========== DATA LEAKAGE AUDIT ==========\n")

    image_df = collect_image_information()

    print("\nTotal successfully processed images:")
    print(len(image_df))

    if image_df.empty:
        raise RuntimeError(
            "No images were successfully processed."
        )

    # Exact duplicate audit.
    print("\nChecking exact duplicates...")

    exact_duplicates = find_exact_duplicates(
        image_df
    )

    exact_path = (
        REPORT_DIR / "exact_duplicate_pairs.csv"
    )

    exact_duplicates.to_csv(
        exact_path,
        index=False
    )

    # Near duplicate audit.
    print("\nChecking perceptual near duplicates...")

    near_duplicates = find_near_duplicates(
        image_df
    )

    near_path = (
        REPORT_DIR / "near_duplicate_pairs.csv"
    )

    near_duplicates.to_csv(
        near_path,
        index=False
    )

    # --------------------------------------------------
    # 9. SUMMARY
    # --------------------------------------------------

    exact_count = len(exact_duplicates)
    near_count = len(near_duplicates)

    summary = f"""
MX01 - INDUSTRIAL VISUAL INSPECTION
DATA LEAKAGE AUDIT
========================================

Total images processed: {len(image_df)}

Images by split:
Train: {len(image_df[image_df['split'] == 'train'])}
Validation: {len(image_df[image_df['split'] == 'val'])}
Test: {len(image_df[image_df['split'] == 'test'])}

EXACT DUPLICATE CHECK
----------------------------------------
Exact duplicate pairs across splits: {exact_count}

NEAR DUPLICATE CHECK
----------------------------------------
Perceptual hash distance threshold: {PHASH_DISTANCE_THRESHOLD}
Near duplicate pairs across splits: {near_count}

INTERPRETATION
----------------------------------------
Exact duplicate pairs indicate identical file
contents occurring in different dataset splits.

Near duplicate pairs indicate visually similar
images based on perceptual hash distance.

Near duplicate matches are candidates for manual
inspection. They do not automatically prove
data leakage because different casting products
may have similar visual appearances.

A clean result from this audit also does not
guarantee that no data leakage exists.

========================================
End of audit
"""

    summary_path = (
        REPORT_DIR / "data_leakage_audit.txt"
    )

    with open(
        summary_path,
        "w",
        encoding="utf-8"
    ) as file:

        file.write(summary)

    print("\n========== AUDIT SUMMARY ==========")

    print("Exact duplicate pairs:", exact_count)
    print("Near duplicate pairs:", near_count)

    print("\nGenerated files:")
    print(exact_path)
    print(near_path)
    print(summary_path)

    print("\nData leakage audit completed!")


if __name__ == "__main__":
    main()
