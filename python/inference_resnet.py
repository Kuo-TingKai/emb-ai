"""
1. Deep Learning Image Recognition - Application Development
Standard preprocessing (must match C++ embedded side) and ResNet inference.
"""
import torch
import torchvision.transforms as T
from PIL import Image
import sys
import os

# Add project root for imports
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# ImageNet standard normalization (must be identical on embedded C++ side)
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


def get_preprocess():
    """Define standard preprocessing pipeline (embedded side must implement same logic)."""
    return T.Compose([
        T.Resize(256),
        T.CenterCrop(224),
        T.ToTensor(),
        T.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ])


def run_inference(image_path: str, model_name: str = "resnet18"):
    """
    Load model, preprocess image, run inference.
    Returns raw logits and optional top-5 class indices.
    """
    preprocess = get_preprocess()
    model = torch.hub.load("pytorch/vision:v0.10.0", model_name, pretrained=True)
    model.eval()

    img = Image.open(image_path).convert("RGB")
    input_tensor = preprocess(img).unsqueeze(0)  # add batch dim

    with torch.no_grad():
        output = model(input_tensor)

    probs = torch.softmax(output[0], dim=0)
    top5 = torch.topk(probs, 5)
    return output, top5.indices.tolist(), top5.values.tolist()


def main():
    if len(sys.argv) < 2:
        print("Usage: python inference_resnet.py <image_path> [model_name]")
        print("Example: python inference_resnet.py dog.jpg resnet18")
        sys.exit(1)
    image_path = sys.argv[1]
    model_name = sys.argv[2] if len(sys.argv) > 2 else "resnet18"
    if not os.path.isfile(image_path):
        print(f"Error: file not found: {image_path}")
        sys.exit(1)

    _, top5_indices, top5_probs = run_inference(image_path, model_name)
    print("Top-5 predictions (class index, probability):")
    for i, (idx, prob) in enumerate(zip(top5_indices, top5_probs)):
        print(f"  {i+1}. class {idx}: {prob:.4f}")


if __name__ == "__main__":
    main()
