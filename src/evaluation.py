"""Evaluation metrics and plotting utilities."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any, Dict, List

import matplotlib.pyplot as plt
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader
from tqdm import tqdm


def _json_default(value: Any) -> Any:
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, (np.integer, np.floating)):
        return value.item()
    if isinstance(value, Path):
        return str(value)
    return value


def save_json(payload: Any, path: Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as file:
        json.dump(payload, file, indent=2, default=_json_default)


def collect_predictions(
    model: nn.Module,
    dataloader: DataLoader,
    criterion: nn.Module | None,
    device: torch.device,
    progress_label: str = "Evaluating",
) -> Dict[str, Any]:
    model.eval()

    all_true = []
    all_pred = []
    total_loss = 0.0
    total = 0
    correct = 0

    with torch.no_grad():
        progress_bar = tqdm(
            dataloader,
            desc=progress_label,
            dynamic_ncols=True,
            leave=False,
        )

        for images, labels in progress_bar:
            images = images.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)

            outputs = model(images)
            predictions = outputs.argmax(dim=1)

            if criterion is not None:
                loss = criterion(outputs, labels)
                total_loss += loss.item() * labels.size(0)

            all_true.extend(labels.cpu().numpy().tolist())
            all_pred.extend(predictions.cpu().numpy().tolist())
            correct += (predictions == labels).sum().item()
            total += labels.size(0)

            postfix = {"acc": f"{correct / max(total, 1):.4f}"}
            if criterion is not None:
                postfix["loss"] = f"{total_loss / max(total, 1):.4f}"
            progress_bar.set_postfix(**postfix)

    average_loss = total_loss / max(total, 1) if criterion is not None else None

    return {
        "y_true": all_true,
        "y_pred": all_pred,
        "loss": average_loss,
    }


def compute_confusion_matrix(
    y_true: List[int],
    y_pred: List[int],
    num_classes: int,
) -> np.ndarray:
    matrix = np.zeros((num_classes, num_classes), dtype=np.int64)

    for true_label, predicted_label in zip(y_true, y_pred):
        matrix[int(true_label), int(predicted_label)] += 1

    return matrix


def compute_classification_metrics(
    confusion_matrix: np.ndarray,
    class_names: List[str],
) -> Dict[str, Any]:
    matrix = confusion_matrix.astype(np.float64)
    true_positive = np.diag(matrix)
    support = matrix.sum(axis=1)
    predicted = matrix.sum(axis=0)

    precision = np.divide(
        true_positive,
        predicted,
        out=np.zeros_like(true_positive),
        where=predicted != 0,
    )
    recall = np.divide(
        true_positive,
        support,
        out=np.zeros_like(true_positive),
        where=support != 0,
    )
    f1 = np.divide(
        2 * precision * recall,
        precision + recall,
        out=np.zeros_like(true_positive),
        where=(precision + recall) != 0,
    )

    total = matrix.sum()
    accuracy = true_positive.sum() / total if total else 0.0
    weighted_precision = (precision * support).sum() / total if total else 0.0
    weighted_recall = (recall * support).sum() / total if total else 0.0
    weighted_f1 = (f1 * support).sum() / total if total else 0.0

    per_class = []
    for index, class_name in enumerate(class_names):
        per_class.append(
            {
                "class_name": class_name,
                "precision": float(precision[index]),
                "recall": float(recall[index]),
                "f1": float(f1[index]),
                "support": int(support[index]),
            }
        )

    return {
        "accuracy": float(accuracy),
        "macro_precision": float(precision.mean()),
        "macro_recall": float(recall.mean()),
        "macro_f1": float(f1.mean()),
        "weighted_precision": float(weighted_precision),
        "weighted_recall": float(weighted_recall),
        "weighted_f1": float(weighted_f1),
        "per_class": per_class,
    }


def evaluate_model(
    model: nn.Module,
    dataloader: DataLoader,
    criterion: nn.Module | None,
    device: torch.device,
    num_classes: int,
    class_names: List[str],
    progress_label: str = "Evaluating",
) -> Dict[str, Any]:
    predictions = collect_predictions(
        model=model,
        dataloader=dataloader,
        criterion=criterion,
        device=device,
        progress_label=progress_label,
    )
    matrix = compute_confusion_matrix(
        predictions["y_true"], predictions["y_pred"], num_classes
    )
    metrics = compute_classification_metrics(matrix, class_names)

    return {
        "loss": predictions["loss"],
        "confusion_matrix": matrix.tolist(),
        "y_true": predictions["y_true"],
        "y_pred": predictions["y_pred"],
        **metrics,
    }


def save_classification_report_csv(per_class: List[Dict[str, Any]], path: Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    fieldnames = ["class_name", "precision", "recall", "f1", "support"]
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(per_class)


def save_predictions_csv(
    y_true: List[int],
    y_pred: List[int],
    class_names: List[str],
    path: Path,
) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(
            file,
            fieldnames=[
                "true_index",
                "true_label",
                "pred_index",
                "pred_label",
                "is_correct",
            ],
        )
        writer.writeheader()
        for true_index, pred_index in zip(y_true, y_pred):
            writer.writerow(
                {
                    "true_index": true_index,
                    "true_label": class_names[true_index],
                    "pred_index": pred_index,
                    "pred_label": class_names[pred_index],
                    "is_correct": true_index == pred_index,
                }
            )


def save_training_history_csv(history: List[Dict[str, Any]], path: Path) -> None:
    if not history:
        return

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(history[0].keys()))
        writer.writeheader()
        writer.writerows(history)


def save_confusion_matrix_plot(
    confusion_matrix: List[List[int]] | np.ndarray,
    class_names: List[str],
    path: Path,
    normalize: bool = False,
) -> None:
    matrix = np.asarray(confusion_matrix, dtype=np.float64)

    if normalize:
        row_sums = matrix.sum(axis=1, keepdims=True)
        matrix = np.divide(
            matrix,
            row_sums,
            out=np.zeros_like(matrix),
            where=row_sums != 0,
        )

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    figure_size = max(8, len(class_names) * 0.9)
    fig, ax = plt.subplots(figsize=(figure_size, figure_size))
    image = ax.imshow(matrix, interpolation="nearest", cmap="Blues")
    fig.colorbar(image, ax=ax)

    ax.set_title("Confusion Matrix")
    ax.set_xlabel("Predicted Label")
    ax.set_ylabel("True Label")
    ax.set_xticks(np.arange(len(class_names)))
    ax.set_yticks(np.arange(len(class_names)))
    ax.set_xticklabels(class_names, rotation=45, ha="right")
    ax.set_yticklabels(class_names)

    threshold = matrix.max() / 2 if matrix.size and matrix.max() else 0
    value_format = ".2f" if normalize else ".0f"
    for row in range(matrix.shape[0]):
        for col in range(matrix.shape[1]):
            ax.text(
                col,
                row,
                format(matrix[row, col], value_format),
                ha="center",
                va="center",
                color="white" if matrix[row, col] > threshold else "black",
            )

    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def save_training_curves(history: List[Dict[str, Any]], output_dir: Path) -> None:
    if not history:
        return

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    epochs = [row["epoch"] for row in history]

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(epochs, [row["train_loss"] for row in history], label="Train Loss")
    ax.plot(epochs, [row["valid_loss"] for row in history], label="Valid Loss")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Loss")
    ax.set_title("Training and Validation Loss")
    ax.legend()
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(output_dir / "loss_curve.png", dpi=200)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(epochs, [row["train_accuracy"] for row in history], label="Train Accuracy")
    ax.plot(epochs, [row["valid_accuracy"] for row in history], label="Valid Accuracy")
    ax.plot(epochs, [row["valid_macro_f1"] for row in history], label="Valid Macro F1")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Score")
    ax.set_ylim(0, 1)
    ax.set_title("Accuracy and F1 Score")
    ax.legend()
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(output_dir / "metrics_curve.png", dpi=200)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(epochs, [row["lr"] for row in history], label="Learning Rate")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("LR")
    ax.set_title("Learning Rate Schedule")
    ax.legend()
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(output_dir / "learning_rate_curve.png", dpi=200)
    plt.close(fig)
