"""Training utilities for EfficientNet-B0 fine-tuning."""

from __future__ import annotations

import random
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, List

import numpy as np
import torch
from torch import nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import ReduceLROnPlateau
from torch.utils.data import DataLoader
from tqdm import tqdm

from evaluation import (
    evaluate_model,
    save_json,
    save_training_curves,
    save_training_history_csv,
)


@dataclass
class TrainingConfig:
    epochs: int = 24
    lr: float = 1e-4
    weight_decay: float = 1e-4
    early_stopping_patience: int = 3
    scheduler_factor: float = 0.5
    scheduler_patience: int = 2
    min_delta: float = 1e-6
    checkpoint_name: str = "best_model.pth"


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def train_one_epoch(
    model: nn.Module,
    dataloader: DataLoader,
    criterion: nn.Module,
    optimizer: AdamW,
    device: torch.device,
    epoch: int,
    total_epochs: int,
) -> Dict[str, float]:
    model.train()

    running_loss = 0.0
    correct = 0
    total = 0

    progress_bar = tqdm(
        dataloader,
        desc=f"Train {epoch}/{total_epochs}",
        dynamic_ncols=True,
        leave=False,
    )

    for images, labels in progress_bar:
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)
        outputs = model(images)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()

        batch_size = labels.size(0)
        running_loss += loss.item() * batch_size
        predictions = outputs.argmax(dim=1)
        correct += (predictions == labels).sum().item()
        total += batch_size
        progress_bar.set_postfix(
            loss=f"{running_loss / max(total, 1):.4f}",
            acc=f"{correct / max(total, 1):.4f}",
        )

    return {
        "loss": running_loss / max(total, 1),
        "accuracy": correct / max(total, 1),
    }


def save_checkpoint(
    path: Path,
    model: nn.Module,
    optimizer: AdamW,
    scheduler: ReduceLROnPlateau,
    epoch: int,
    config: TrainingConfig,
    class_to_idx: Dict[str, int],
    valid_metrics: Dict[str, float],
) -> None:
    checkpoint = {
        "epoch": epoch,
        "model_name": "efficientnet_b0_imagenet1k_frozen_backbone",
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "scheduler_state_dict": scheduler.state_dict(),
        "config": asdict(config),
        "class_to_idx": class_to_idx,
        "valid_metrics": valid_metrics,
    }
    torch.save(checkpoint, path)


def run_training(
    model: nn.Module,
    train_loader: DataLoader,
    valid_loader: DataLoader,
    class_names: List[str],
    class_to_idx: Dict[str, int],
    config: TrainingConfig,
    output_dir: Path,
    device: torch.device,
) -> Dict[str, object]:
    output_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_path = output_dir / config.checkpoint_name

    criterion = nn.CrossEntropyLoss()
    trainable_parameters = [
        parameter for parameter in model.parameters() if parameter.requires_grad
    ]
    if not trainable_parameters:
        raise RuntimeError("No trainable parameters found. Check the classifier head.")

    optimizer = AdamW(
        trainable_parameters,
        lr=config.lr,
        weight_decay=config.weight_decay,
    )
    scheduler = ReduceLROnPlateau(
        optimizer,
        mode="max",
        factor=config.scheduler_factor,
        patience=config.scheduler_patience,
    )

    history = []
    best_f1 = -1.0
    epochs_without_improvement = 0

    for epoch in range(1, config.epochs + 1):
        train_metrics = train_one_epoch(
            model=model,
            dataloader=train_loader,
            criterion=criterion,
            optimizer=optimizer,
            device=device,
            epoch=epoch,
            total_epochs=config.epochs,
        )
        valid_metrics = evaluate_model(
            model=model,
            dataloader=valid_loader,
            criterion=criterion,
            device=device,
            num_classes=len(class_names),
            class_names=class_names,
            progress_label=f"Valid {epoch}/{config.epochs}",
        )

        current_f1 = float(valid_metrics["macro_f1"])
        scheduler.step(current_f1)
        current_lr = optimizer.param_groups[0]["lr"]

        epoch_record = {
            "epoch": epoch,
            "train_loss": train_metrics["loss"],
            "train_accuracy": train_metrics["accuracy"],
            "valid_loss": valid_metrics["loss"],
            "valid_accuracy": valid_metrics["accuracy"],
            "valid_macro_precision": valid_metrics["macro_precision"],
            "valid_macro_recall": valid_metrics["macro_recall"],
            "valid_macro_f1": valid_metrics["macro_f1"],
            "lr": current_lr,
        }
        history.append(epoch_record)

        print(
            f"Epoch {epoch:02d}/{config.epochs} | "
            f"train_loss={train_metrics['loss']:.4f} | "
            f"valid_loss={valid_metrics['loss']:.4f} | "
            f"valid_acc={valid_metrics['accuracy']:.4f} | "
            f"valid_f1={current_f1:.4f} | "
            f"lr={current_lr:.2e}"
        )

        if current_f1 > best_f1 + config.min_delta:
            best_f1 = current_f1
            epochs_without_improvement = 0
            save_checkpoint(
                path=checkpoint_path,
                model=model,
                optimizer=optimizer,
                scheduler=scheduler,
                epoch=epoch,
                config=config,
                class_to_idx=class_to_idx,
                valid_metrics={
                    key: value
                    for key, value in valid_metrics.items()
                    if key not in {"y_true", "y_pred"}
                },
            )
        else:
            epochs_without_improvement += 1

        if epochs_without_improvement >= config.early_stopping_patience:
            print(
                "Early stopping triggered after "
                f"{epochs_without_improvement} epochs without F1 improvement."
            )
            break

    save_json(history, output_dir / "training_history.json")
    save_training_history_csv(history, output_dir / "training_history.csv")
    save_training_curves(history, output_dir)

    return {
        "checkpoint_path": checkpoint_path,
        "history": history,
        "best_f1": best_f1,
    }
