"""Data loading utilities for ImageFolder datasets."""

from __future__ import annotations

import json
import csv
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple

import torch
from torch.utils.data import DataLoader
from torchvision.datasets import ImageFolder
from torchvision.models import EfficientNet_B0_Weights


@dataclass
class DataLoaders:
    train: DataLoader
    valid: DataLoader
    test: DataLoader
    class_names: list[str]
    class_to_idx: Dict[str, int]
    data_distribution: Dict[str, Dict[str, object]]


def build_transforms():
    """Return deterministic ImageNet preprocessing for EfficientNet-B0."""
    weights = EfficientNet_B0_Weights.IMAGENET1K_V1
    return weights.transforms()


def create_datasets(data_dir: Path) -> Tuple[ImageFolder, ImageFolder, ImageFolder]:
    data_dir = Path(data_dir)
    split_paths = {
        "train": data_dir / "train",
        "valid": data_dir / "valid",
        "test": data_dir / "test",
    }

    missing = [str(path) for path in split_paths.values() if not path.is_dir()]
    if missing:
        raise FileNotFoundError(f"Missing dataset split directories: {missing}")

    transform = build_transforms()
    train_dataset = ImageFolder(split_paths["train"], transform=transform)
    valid_dataset = ImageFolder(split_paths["valid"], transform=transform)
    test_dataset = ImageFolder(split_paths["test"], transform=transform)

    for split_name, dataset in {
        "valid": valid_dataset,
        "test": test_dataset,
    }.items():
        if dataset.class_to_idx != train_dataset.class_to_idx:
            raise ValueError(
                f"Class mapping in {split_name} does not match train split. "
                "Make sure train, valid, and test have the same label folders."
            )

    return train_dataset, valid_dataset, test_dataset


def create_data_loaders(
    data_dir: Path,
    batch_size: int = 32,
    num_workers: int = 0,
    pin_memory: bool | None = None,
) -> DataLoaders:
    train_dataset, valid_dataset, test_dataset = create_datasets(data_dir)

    if pin_memory is None:
        pin_memory = torch.cuda.is_available()

    loader_kwargs = {
        "batch_size": batch_size,
        "num_workers": num_workers,
        "pin_memory": pin_memory,
    }
    if num_workers > 0:
        loader_kwargs["persistent_workers"] = True

    train_loader = DataLoader(train_dataset, shuffle=True, **loader_kwargs)
    valid_loader = DataLoader(valid_dataset, shuffle=False, **loader_kwargs)
    test_loader = DataLoader(test_dataset, shuffle=False, **loader_kwargs)
    data_distribution = calculate_data_distribution(
        {
            "train": train_dataset,
            "valid": valid_dataset,
            "test": test_dataset,
        },
        train_dataset.classes,
    )

    return DataLoaders(
        train=train_loader,
        valid=valid_loader,
        test=test_loader,
        class_names=train_dataset.classes,
        class_to_idx=train_dataset.class_to_idx,
        data_distribution=data_distribution,
    )


def calculate_data_distribution(
    datasets: Dict[str, ImageFolder],
    class_names: List[str],
) -> Dict[str, Dict[str, object]]:
    distribution = {}

    for split_name, dataset in datasets.items():
        counts = {class_name: 0 for class_name in class_names}

        for target in dataset.targets:
            counts[class_names[target]] += 1

        total = sum(counts.values())
        per_class = []
        for class_name in class_names:
            count = counts[class_name]
            percentage = (count / total * 100) if total else 0.0
            per_class.append(
                {
                    "class_name": class_name,
                    "count": count,
                    "percentage": percentage,
                }
            )

        distribution[split_name] = {
            "total": total,
            "per_class": per_class,
        }

    return distribution


def save_label_mapping(class_to_idx: Dict[str, int], path: Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    idx_to_class = {str(index): label for label, index in class_to_idx.items()}
    payload = {
        "class_to_idx": class_to_idx,
        "idx_to_class": idx_to_class,
    }

    with path.open("w", encoding="utf-8") as file:
        json.dump(payload, file, indent=2)


def save_data_distribution(
    distribution: Dict[str, Dict[str, object]],
    output_dir: Path,
) -> None:
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    json_path = output_dir / "data_distribution.json"
    with json_path.open("w", encoding="utf-8") as file:
        json.dump(distribution, file, indent=2)

    csv_path = output_dir / "data_distribution.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(
            file,
            fieldnames=["split", "class_name", "count", "percentage", "split_total"],
        )
        writer.writeheader()

        for split_name, split_distribution in distribution.items():
            total = int(split_distribution["total"])
            for class_distribution in split_distribution["per_class"]:
                writer.writerow(
                    {
                        "split": split_name,
                        "class_name": class_distribution["class_name"],
                        "count": class_distribution["count"],
                        "percentage": round(class_distribution["percentage"], 4),
                        "split_total": total,
                    }
                )
