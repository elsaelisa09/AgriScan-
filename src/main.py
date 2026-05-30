"""Main configuration and entry point for EfficientNet-B0 fine-tuning."""

from __future__ import annotations

import argparse
from pathlib import Path

import torch
from torch import nn

from data_loader import create_data_loaders, save_data_distribution, save_label_mapping
from evaluation import (
    evaluate_model,
    save_classification_report_csv,
    save_confusion_matrix_plot,
    save_json,
    save_predictions_csv,
)
from models import build_efficientnet_b0, count_parameters
from train import TrainingConfig, run_training, set_seed


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train EfficientNet-B0 on the chilli disease dataset."
    )
    parser.add_argument("--data-dir", type=Path, default=PROJECT_ROOT / "dataset")
    parser.add_argument("--output-dir", type=Path, default=PROJECT_ROOT / "output")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--epochs", type=int, default=24)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--early-stopping", type=int, default=3)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--device",
        type=str,
        default=None,
        help="Use 'cuda', 'cpu', or leave empty for automatic selection.",
    )
    return parser.parse_args()


def resolve_device(device_name: str | None) -> torch.device:
    if device_name is None:
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")

    if device_name == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested, but it is not available.")

    return torch.device(device_name)


def main() -> None:
    args = parse_args()
    set_seed(args.seed)

    device = resolve_device(args.device)
    output_dir = args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)

    loaders = create_data_loaders(
        data_dir=args.data_dir,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        pin_memory=device.type == "cuda",
    )
    save_label_mapping(loaders.class_to_idx, output_dir / "label_mapping.json")
    save_data_distribution(loaders.data_distribution, output_dir)

    model = build_efficientnet_b0(num_classes=len(loaders.class_names))
    model = model.to(device)

    parameter_info = count_parameters(model)
    print(f"Device: {device}")
    print(f"Classes: {len(loaders.class_names)}")
    print(
        "Parameters: "
        f"{parameter_info['trainable']:,} trainable / "
        f"{parameter_info['total']:,} total"
    )

    training_config = TrainingConfig(
        epochs=args.epochs,
        lr=args.lr,
        weight_decay=args.weight_decay,
        early_stopping_patience=args.early_stopping,
    )

    training_result = run_training(
        model=model,
        train_loader=loaders.train,
        valid_loader=loaders.valid,
        class_names=loaders.class_names,
        class_to_idx=loaders.class_to_idx,
        config=training_config,
        output_dir=output_dir,
        device=device,
    )

    checkpoint = torch.load(training_result["checkpoint_path"], map_location=device)
    model.load_state_dict(checkpoint["model_state_dict"])

    criterion = nn.CrossEntropyLoss()
    test_result = evaluate_model(
        model=model,
        dataloader=loaders.test,
        criterion=criterion,
        device=device,
        num_classes=len(loaders.class_names),
        class_names=loaders.class_names,
        progress_label="Test",
    )

    save_json(
        {key: value for key, value in test_result.items() if key not in {"y_true", "y_pred"}},
        output_dir / "test_metrics.json",
    )
    save_classification_report_csv(
        test_result["per_class"], output_dir / "classification_report.csv"
    )
    save_predictions_csv(
        y_true=test_result["y_true"],
        y_pred=test_result["y_pred"],
        class_names=loaders.class_names,
        path=output_dir / "test_predictions.csv",
    )
    save_confusion_matrix_plot(
        test_result["confusion_matrix"],
        loaders.class_names,
        output_dir / "confusion_matrix.png",
    )
    save_confusion_matrix_plot(
        test_result["confusion_matrix"],
        loaders.class_names,
        output_dir / "confusion_matrix_normalized.png",
        normalize=True,
    )

    print("Training complete.")
    print(f"Best validation F1: {training_result['best_f1']:.4f}")
    print(f"Test accuracy: {test_result['accuracy']:.4f}")
    print(f"Test macro F1: {test_result['macro_f1']:.4f}")
    print(f"Outputs saved to: {output_dir}")


if __name__ == "__main__":
    main()
