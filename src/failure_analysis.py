
# ============================================================
# MX01 - FALSE NEGATIVE VISUALIZATION
# ============================================================

from pathlib import Path

import torch
import torch.nn.functional as F
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import cv2

from PIL import Image
from torchvision import datasets, transforms
from torch.utils.data import DataLoader

from src.config import (
    TEST_DIR,
    BEST_MODEL_PATH,
    IMAGE_SIZE,
    BATCH_SIZE,
    DEVICE
)

from src.model import build_model


# ============================================================
# 1. OUTPUT DIRECTORIES
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent

OUTPUT_DIR = PROJECT_ROOT / "outputs"

FAILURE_DIR = OUTPUT_DIR / "failure_cases"

FAILURE_DIR.mkdir(parents=True, exist_ok=True)

print("Execution device:", DEVICE)


# ============================================================
# 2. IMAGE TRANSFORMATION
# ============================================================

transform = transforms.Compose([
    transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])


# ============================================================
# 3. LOAD TEST DATASET
# ============================================================

test_dataset = datasets.ImageFolder(
    TEST_DIR,
    transform=transform
)

test_loader = DataLoader(
    test_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=0
)

print("\nClass mapping:")
print(test_dataset.class_to_idx)

assert test_dataset.class_to_idx == {
    "defective": 0,
    "non_defective": 1
}

print("\nTotal test images:", len(test_dataset))


# ============================================================
# 4. LOAD TRAINED MODEL
# ============================================================

device = torch.device(DEVICE)

model = build_model()

checkpoint = torch.load(
    BEST_MODEL_PATH,
    map_location=device,
    weights_only=False
)

model.load_state_dict(
    checkpoint["model_state_dict"]
)

model = model.to(device)

model.eval()

print("\nTrained model loaded successfully!")


# ============================================================
# 5. PREDICT TEST DATASET
# ============================================================

all_predictions = []

all_probabilities = []

all_actual_labels = []

all_image_paths = []

with torch.no_grad():

    for images, labels in test_loader:

        images = images.to(device)

        outputs = model(images)

        probabilities = torch.softmax(
            outputs,
            dim=1
        )

        predictions = torch.argmax(
            probabilities,
            dim=1
        )

        all_predictions.extend(
            predictions.cpu().numpy()
        )

        all_probabilities.extend(
            probabilities.cpu().numpy()
        )

        all_actual_labels.extend(
            labels.numpy()
        )


# Retrieve paths in the same order as ImageFolder
all_image_paths = [
    path for path, label in test_dataset.samples
]


# ============================================================
# 6. CREATE PREDICTION DATAFRAME
# ============================================================

results = pd.DataFrame({

    "image_path": all_image_paths,

    "actual_label": [
        test_dataset.classes[label]
        for label in all_actual_labels
    ],

    "predicted_label": [
        test_dataset.classes[prediction]
        for prediction in all_predictions
    ],

    "defective_probability": [
        probability[0]
        for probability in all_probabilities
    ],

    "non_defective_probability": [
        probability[1]
        for probability in all_probabilities
    ]

})


# ============================================================
# 7. IDENTIFY FALSE NEGATIVES
# ============================================================

false_negatives = results[
    (results["actual_label"] == "defective") &
    (results["predicted_label"] == "non_defective")
].copy()

print("\n========== FALSE NEGATIVE ANALYSIS ==========")

print(
    "Total false negatives:",
    len(false_negatives)
)

print("\nFalse Negative Image Paths:")

if len(false_negatives) > 0:

    print(
        false_negatives["image_path"].to_string(
            index=False
        )
    )

else:

    print("No false negatives found.")


# Save false negative report

csv_path = FAILURE_DIR / "false_negative_report.csv"

false_negatives.to_csv(
    csv_path,
    index=False
)

print("\nCSV report saved:", csv_path)


# ============================================================
# 8. GRAD-CAM IMPLEMENTATION
# ============================================================

class GradCAM:

    def __init__(self, model, target_layer):

        self.model = model

        self.activations = None

        self.gradients = None

        self.forward_handle = target_layer.register_forward_hook(
            self.save_activations
        )

        self.backward_handle = target_layer.register_full_backward_hook(
            self.save_gradients
        )

    def save_activations(self, module, inputs, output):

        self.activations = output.detach()

    def save_gradients(self, module, grad_input, grad_output):

        self.gradients = grad_output[0].detach()

    def generate(self, input_tensor, target_class):

        self.model.zero_grad(set_to_none=True)

        output = self.model(input_tensor)

        score = output[0, target_class]

        score.backward()

        weights = torch.mean(
            self.gradients,
            dim=(2, 3),
            keepdim=True
        )

        cam = torch.sum(
            weights * self.activations,
            dim=1
        )

        cam = F.relu(cam)

        cam = F.interpolate(
            cam.unsqueeze(1),
            size=(IMAGE_SIZE, IMAGE_SIZE),
            mode="bilinear",
            align_corners=False
        )

        cam = cam.squeeze()

        cam = cam - cam.min()

        cam = cam / (cam.max() + 1e-8)

        return cam.detach().cpu().numpy()

    def remove_hooks(self):

        self.forward_handle.remove()

        self.backward_handle.remove()


# ============================================================
# 9. VISUALIZE FALSE NEGATIVES
# ============================================================

if len(false_negatives) > 0:

    print("\nGenerating false negative visualizations...")

    for index, (_, row) in enumerate(
        false_negatives.iterrows(),
        start=1
    ):

        image_path = Path(row["image_path"])

        # Load original image
        original_image = Image.open(
            image_path
        ).convert("RGB")

        original_array = np.array(
            original_image
        )

        # Preprocess image
        input_tensor = transform(
            original_image
        ).unsqueeze(0).to(device)

        # Get probabilities
        with torch.no_grad():

            output = model(input_tensor)

            probabilities = torch.softmax(
                output,
                dim=1
            )[0]

        # Generate Grad-CAM for the defective class,
        # because the actual class is defective.
        target_class = 0

        gradcam = GradCAM(
            model,
            model.layer4[-1]
        )

        try:

            with torch.enable_grad():

                heatmap = gradcam.generate(
                    input_tensor,
                    target_class
                )

        finally:

            gradcam.remove_hooks()

        # Resize heatmap
        heatmap_resized = cv2.resize(
            heatmap,
            (
                original_array.shape[1],
                original_array.shape[0]
            )
        )

        # Convert heatmap to color
        heatmap_uint8 = np.uint8(
            heatmap_resized * 255
        )

        colored_heatmap = cv2.applyColorMap(
            heatmap_uint8,
            cv2.COLORMAP_JET
        )

        colored_heatmap = cv2.cvtColor(
            colored_heatmap,
            cv2.COLOR_BGR2RGB
        )

        # Create overlay
        overlay = cv2.addWeighted(
            original_array,
            0.55,
            colored_heatmap,
            0.45,
            0
        )

        # Plot original and Grad-CAM
        fig, axes = plt.subplots(
            1,
            3,
            figsize=(15, 5)
        )

        axes[0].imshow(original_array)

        axes[0].set_title(
            "Original Image\nActual: Defective"
        )

        axes[1].imshow(colored_heatmap)

        axes[1].set_title(
            "Grad-CAM Heatmap"
        )

        axes[2].imshow(overlay)

        axes[2].set_title(
            "Grad-CAM Overlay"
        )

        for ax in axes:

            ax.axis("off")

        defective_probability = probabilities[0].item()

        non_defective_probability = probabilities[1].item()

        fig.suptitle(
            f"False Negative {index} | "
            f"Defective Probability: {defective_probability:.4f} | "
            f"Non-Defective Probability: {non_defective_probability:.4f}"
        )

        plt.tight_layout()

        # Save visualization
        output_path = FAILURE_DIR / (
            f"false_negative_{index}.png"
        )

        plt.savefig(
            output_path,
            dpi=200,
            bbox_inches="tight"
        )

        plt.close()

        print(
            f"Saved visualization: {output_path}"
        )


# ============================================================
# 10. FINAL SUMMARY
# ============================================================

print("\n========== FAILURE ANALYSIS SUMMARY ==========")

print("Test images:", len(results))

print("False negatives:", len(false_negatives))

print(
    "False negative rate:",
    round(
        len(false_negatives) /
        max(
            (results["actual_label"] == "defective").sum(),
            1
        ),
        4
    )
)

print("\nOutput directory:", FAILURE_DIR)

print("\nFailure analysis completed successfully!")
