"""Run inference on a single chilli leaf image."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List

import torch
from PIL import Image
from torch import nn
from torchvision.models import EfficientNet_B0_Weights, efficientnet_b0


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_IMAGE = PROJECT_ROOT / "testing" / "test1.png"
DEFAULT_CHECKPOINT = PROJECT_ROOT / "output" / "best_model.pth"
DEFAULT_LABEL_MAPPING = PROJECT_ROOT / "output" / "label_mapping.json"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Predict chilli disease class from one image."
    )
    parser.add_argument(
        "image",
        type=Path,
        nargs="?",
        default=DEFAULT_IMAGE,
        help="Path to the image to predict. Default: testing/test1.png",
    )
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=DEFAULT_CHECKPOINT,
        help="Path to trained .pth checkpoint.",
    )
    parser.add_argument(
        "--label-mapping",
        type=Path,
        default=DEFAULT_LABEL_MAPPING,
        help="Path to label_mapping.json. Used if checkpoint has no class mapping.",
    )
    parser.add_argument("--top-k", type=int, default=3)
    parser.add_argument(
        "--device",
        type=str,
        default=None,
        help="Use 'cuda', 'cpu', or leave empty for automatic selection.",
    )
    parser.add_argument(
        "--json-output",
        type=Path,
        default=None,
        help="Optional path to save prediction result as JSON.",
    )
    return parser.parse_args()


def resolve_device(device_name: str | None) -> torch.device:
    if device_name is None:
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")

    if device_name == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested, but it is not available.")

    return torch.device(device_name)


def load_checkpoint(path: Path, device: torch.device) -> Dict[str, Any]:
    if not path.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {path}")

    return torch.load(path, map_location=device)


def resolve_project_path(path: Path) -> Path:
    if path.is_absolute() or path.exists():
        return path

    project_path = PROJECT_ROOT / path
    if project_path.exists():
        return project_path

    return path


def load_class_to_idx(
    checkpoint: Dict[str, Any],
    label_mapping_path: Path,
) -> Dict[str, int]:
    if "class_to_idx" in checkpoint:
        return {label: int(index) for label, index in checkpoint["class_to_idx"].items()}

    if not label_mapping_path.is_file():
        raise FileNotFoundError(
            "Class mapping was not found in checkpoint and label mapping file "
            f"does not exist: {label_mapping_path}"
        )

    with label_mapping_path.open("r", encoding="utf-8") as file:
        payload = json.load(file)

    return {label: int(index) for label, index in payload["class_to_idx"].items()}


def build_model(num_classes: int) -> nn.Module:
    model = efficientnet_b0(weights=None)
    in_features = model.classifier[1].in_features
    model.classifier[1] = nn.Linear(in_features, num_classes)
    return model


def load_model(
    checkpoint_path: Path,
    label_mapping_path: Path,
    device: torch.device,
) -> tuple[nn.Module, List[str]]:
    checkpoint = load_checkpoint(checkpoint_path, device)
    class_to_idx = load_class_to_idx(checkpoint, label_mapping_path)
    idx_to_class = [
        label for label, _ in sorted(class_to_idx.items(), key=lambda item: item[1])
    ]

    model = build_model(num_classes=len(idx_to_class))
    state_dict = checkpoint.get("model_state_dict", checkpoint)
    model.load_state_dict(state_dict)
    model.to(device)
    model.eval()

    return model, idx_to_class


def preprocess_image(image_path: Path) -> torch.Tensor:
    image_path = resolve_project_path(image_path)
    if not image_path.is_file():
        raise FileNotFoundError(f"Image not found: {image_path}")

    weights = EfficientNet_B0_Weights.IMAGENET1K_V1
    transform = weights.transforms()

    image = Image.open(image_path).convert("RGB")
    return transform(image).unsqueeze(0)


def predict(
    model: nn.Module,
    image_tensor: torch.Tensor,
    idx_to_class: List[str],
    device: torch.device,
    top_k: int,
) -> Dict[str, Any]:
    image_tensor = image_tensor.to(device)

    with torch.no_grad():
        logits = model(image_tensor)
        probabilities = torch.softmax(logits, dim=1).squeeze(0)

    top_k = min(top_k, len(idx_to_class))
    top_probabilities, top_indices = torch.topk(probabilities, k=top_k)

    predictions = []
    for probability, index in zip(top_probabilities.cpu(), top_indices.cpu()):
        class_index = int(index.item())
        predictions.append(
            {
                "class_index": class_index,
                "class_name": idx_to_class[class_index],
                "probability": float(probability.item()),
            }
        )

    return {
        "predicted_class_index": predictions[0]["class_index"],
        "predicted_class_name": predictions[0]["class_name"],
        "predicted_probability": predictions[0]["probability"],
        "top_k": predictions,
    }


def save_prediction(result: Dict[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as file:
        json.dump(result, file, indent=2)


def main() -> None:
    args = parse_args()
    device = resolve_device(args.device)
    image_path = resolve_project_path(args.image)

    model, idx_to_class = load_model(
        checkpoint_path=args.checkpoint,
        label_mapping_path=args.label_mapping,
        device=device,
    )
    image_tensor = preprocess_image(image_path)
    result = predict(
        model=model,
        image_tensor=image_tensor,
        idx_to_class=idx_to_class,
        device=device,
        top_k=args.top_k,
    )

    print(f"Device: {device}")
    print(f"Image: {image_path}")
    print(
        "Prediction: "
        f"{result['predicted_class_name']} "
        f"(class {result['predicted_class_index']}, "
        f"probability {result['predicted_probability']:.4f})"
    )
    print("Top predictions:")
    for prediction in result["top_k"]:
        print(
            f"- class {prediction['class_index']}: "
            f"{prediction['class_name']} "
            f"({prediction['probability']:.4f})"
        )

    if args.json_output is not None:
        save_prediction(result, args.json_output)
        print(f"Saved JSON result to: {args.json_output}")


if __name__ == "__main__":
    main()
