
from pathlib import Path

import cv2
import numpy as np
import torch
import matplotlib.pyplot as plt

from PIL import Image
from torchvision import transforms

from src.config import (
    TEST_DIR,
    BEST_MODEL_PATH,
    HEATMAP_DIR,
    IMAGE_SIZE,
    CLASS_NAMES,
    DEVICE
)

from src.model import build_model


# ------------------------------------------------
# 1. Select an image
# ------------------------------------------------

# Start with one false-negative image from Phase 3.
IMAGE_PATH = (
    TEST_DIR
    / "defective"
    / "000001_cast_def_0_1063.jpeg"
)


# ------------------------------------------------
# 2. Grad-CAM class
# ------------------------------------------------

class GradCAM:

    def __init__(self, model, target_layer):

        self.model = model
        self.target_layer = target_layer

        self.activations = None
        self.gradients = None

        # Capture feature maps during forward pass.
        self.forward_handle = (
            self.target_layer.register_forward_hook(
                self.save_activations
            )
        )

    def save_activations(self, module, inputs, output):

        self.activations = output

        # Capture gradients during backward pass.
        output.register_hook(self.save_gradients)

    def save_gradients(self, gradients):

        self.gradients = gradients

    def generate(self, input_tensor, target_class):

        self.model.zero_grad()

        # Forward pass.
        outputs = self.model(input_tensor)

        # Select score for the target class.
        score = outputs[0, target_class]

        # Backward pass.
        score.backward()

        # Average gradients across spatial dimensions.
        weights = torch.mean(
            self.gradients,
            dim=(2, 3),
            keepdim=True
        )

        # Weight feature maps using gradients.
        cam = torch.sum(
            weights * self.activations,
            dim=1
        )

        # Remove negative contributions.
        cam = torch.relu(cam)

        # Convert to NumPy.
        cam = cam[0].detach().cpu().numpy()

        # Normalize heatmap between 0 and 1.
        cam = cam - cam.min()

        if cam.max() > 0:
            cam = cam / cam.max()

        return cam

    def close(self):

        self.forward_handle.remove()


# ------------------------------------------------
# 3. Load trained model
# ------------------------------------------------

def load_trained_model():

    device = torch.device(DEVICE)

    if not BEST_MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Checkpoint not found: {BEST_MODEL_PATH}"
        )

    model = build_model()

    checkpoint = torch.load(
        BEST_MODEL_PATH,
        map_location=device,
        weights_only=False
    )

    model.load_state_dict(
        checkpoint["model_state_dict"]
    )

    model.to(device)
    model.eval()

    print("Model loaded successfully.")
    print("Checkpoint epoch:", checkpoint["epoch"])

    return model, device


# ------------------------------------------------
# 4. Image preprocessing
# ------------------------------------------------

def preprocess_image(image_path, device):

    image = Image.open(image_path).convert("RGB")

    transform = transforms.Compose([
        transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225]
        )
    ])

    input_tensor = transform(image).unsqueeze(0)

    input_tensor = input_tensor.to(device)

    original_image = np.array(image)

    return input_tensor, original_image


# ------------------------------------------------
# 5. Convert heatmap into approximate boxes
# ------------------------------------------------

def draw_suspicious_regions(
    original_image,
    heatmap,
    threshold=0.60
):

    height, width = original_image.shape[:2]

    # Resize heatmap to original image dimensions.
    resized_heatmap = cv2.resize(
        heatmap,
        (width, height)
    )

    heatmap_uint8 = np.uint8(
        resized_heatmap * 255
    )

    # Apply threshold to identify stronger regions.
    _, binary_map = cv2.threshold(
        heatmap_uint8,
        int(threshold * 255),
        255,
        cv2.THRESH_BINARY
    )

    # Find connected regions.
    contours, _ = cv2.findContours(
        binary_map,
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE
    )

    result = original_image.copy()

    box_count = 0

    for contour in contours:

        x, y, w, h = cv2.boundingRect(contour)

        # Ignore extremely small regions.
        if w * h < 50:
            continue

        cv2.rectangle(
            result,
            (x, y),
            (x + w, y + h),
            (255, 0, 0),
            2
        )

        box_count += 1

    return result, resized_heatmap, box_count


# ------------------------------------------------
# 6. Main Grad-CAM pipeline
# ------------------------------------------------

def main():

    HEATMAP_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    if not IMAGE_PATH.exists():
        raise FileNotFoundError(
            f"Image not found: {IMAGE_PATH}"
        )

    model, device = load_trained_model()

    input_tensor, original_image = preprocess_image(
        IMAGE_PATH,
        device
    )

    # First get the model prediction.
    with torch.no_grad():

        outputs = model(input_tensor)

        probabilities = torch.softmax(
            outputs,
            dim=1
        )

        predicted_class = torch.argmax(
            probabilities,
            dim=1
        ).item()

        confidence = probabilities[
            0, predicted_class
        ].item()

    print("\n========== PREDICTION ==========")

    print(
        "Predicted class:",
        CLASS_NAMES[predicted_class]
    )

    print(
        f"Confidence: {confidence:.4f}"
    )

    # Grad-CAM uses the last convolutional block.
    target_layer = model.layer4[-1]

    gradcam = GradCAM(
        model,
        target_layer
    )

    try:

        # Generate heatmap for predicted class.
        heatmap = gradcam.generate(
            input_tensor,
            predicted_class
        )

    finally:

        gradcam.close()

    # Resize heatmap and generate approximate boxes.
    boxed_image, resized_heatmap, box_count = (
        draw_suspicious_regions(
            original_image,
            heatmap
        )
    )

    # Create colored heatmap.
    heatmap_uint8 = np.uint8(
        resized_heatmap * 255
    )

    colored_heatmap = cv2.applyColorMap(
        heatmap_uint8,
        cv2.COLORMAP_JET
    )

    colored_heatmap = cv2.cvtColor(
        colored_heatmap,
        cv2.COLOR_BGR2RGB
    )

    # Blend heatmap with original image.
    overlay = cv2.addWeighted(
        original_image,
        0.55,
        colored_heatmap,
        0.45,
        0
    )

    # Save generated outputs.
    plt.imsave(
        HEATMAP_DIR / "original.png",
        original_image
    )

    plt.imsave(
        HEATMAP_DIR / "heatmap.png",
        colored_heatmap
    )

    plt.imsave(
        HEATMAP_DIR / "overlay.png",
        overlay
    )

    plt.imsave(
        HEATMAP_DIR / "suspicious_regions.png",
        boxed_image
    )

    # Display all four results.
    fig, axes = plt.subplots(
        1, 4,
        figsize=(18, 5)
    )

    axes[0].imshow(original_image)
    axes[0].set_title("Original Image")

    axes[1].imshow(colored_heatmap)
    axes[1].set_title("Grad-CAM Heatmap")

    axes[2].imshow(overlay)
    axes[2].set_title("Heatmap Overlay")

    axes[3].imshow(boxed_image)
    axes[3].set_title("Approximate Regions")

    for axis in axes:
        axis.axis("off")

    plt.tight_layout()

    plt.savefig(
        HEATMAP_DIR / "gradcam_result.png",
        dpi=200
    )

    plt.show()

    print("\n========== GRAD-CAM RESULTS ==========")
    print("Predicted class:", CLASS_NAMES[predicted_class])
    print(f"Confidence: {confidence:.4f}")
    print("Approximate regions:", box_count)

    print("\nGenerated files:")

    print("Original:", HEATMAP_DIR / "original.png")
    print("Heatmap:", HEATMAP_DIR / "heatmap.png")
    print("Overlay:", HEATMAP_DIR / "overlay.png")
    print(
        "Suspicious regions:",
        HEATMAP_DIR / "suspicious_regions.png"
    )
    print(
        "Combined result:",
        HEATMAP_DIR / "gradcam_result.png"
    )

    print("\nGrad-CAM completed successfully!")


if __name__ == "__main__":
    main()
