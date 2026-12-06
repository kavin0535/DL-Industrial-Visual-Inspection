from pathlib import Path
import json
import sys

import torch
from PIL import Image
from torchvision import datasets, transforms

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in __import__('sys').path:
    __import__('sys').path.insert(0, str(PROJECT_ROOT))

from src.config import TEST_DIR, BEST_MODEL_PATH, DEVICE, IMAGE_SIZE, CLASS_NAMES, CONFIDENCE_THRESHOLD
from src.model import build_model


def main():
    model = build_model()
    checkpoint = torch.load(BEST_MODEL_PATH, map_location=DEVICE, weights_only=False)
    model.load_state_dict(checkpoint['model_state_dict'])
    model = model.to(DEVICE)
    model.eval()

    transform = transforms.Compose([
        transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])

    test_dataset = datasets.ImageFolder(root=str(TEST_DIR), transform=None)
    if test_dataset.class_to_idx != {'defective': 0, 'non_defective': 1}:
        raise ValueError('Unexpected class mapping')

    samples = []
    seen = set()
    for image_path, expected_index in test_dataset.samples:
        if expected_index not in seen:
            samples.append((image_path, expected_index))
            seen.add(expected_index)
        if len(seen) == 2:
            break

    while len(samples) < 5:
        for image_path, expected_index in test_dataset.samples:
            if len(samples) >= 5:
                break
            samples.append((image_path, expected_index))

    results = []
    with torch.no_grad():
        for image_path, expected_index in samples:
            image = Image.open(image_path).convert('RGB')
            input_tensor = transform(image).unsqueeze(0).to(DEVICE)
            probabilities = torch.softmax(model(input_tensor), dim=1)[0]
            predicted_index = int(torch.argmax(probabilities).item())
            confidence = float(probabilities[predicted_index].item())
            predicted_class = CLASS_NAMES[predicted_index]
            status = 'REVIEW' if confidence < CONFIDENCE_THRESHOLD else ('FAIL' if predicted_class == 'defective' else 'PASS')
            results.append({
                'image': str(Path(image_path).relative_to(PROJECT_ROOT)),
                'expected_class': CLASS_NAMES[expected_index],
                'class': predicted_class,
                'confidence': confidence,
                'defective_probability': float(probabilities[0].item()),
                'non_defective_probability': float(probabilities[1].item()),
                'probabilities': [float(probabilities[0].item()), float(probabilities[1].item())],
                'status': status,
            })

    variant = sys.argv[1].strip().lower() if len(sys.argv) > 1 else 'before'
    if variant not in {'before', 'after'}:
        raise ValueError("Variant must be 'before' or 'after'")
    output_path = PROJECT_ROOT / 'outputs' / f'regression_{variant}.json'
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(results, indent=2), encoding='utf-8')
    print(json.dumps(results, indent=2))


if __name__ == '__main__':
    main()
