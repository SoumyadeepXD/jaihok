from __future__ import annotations

from pathlib import Path
from typing import Iterable

import torch
from torch import nn
from torchvision.models import ResNet18_Weights, resnet18


def create_model(num_classes: int) -> nn.Module:
    """Create a transfer-learning baseline for emotion classification."""
    model = resnet18(weights=ResNet18_Weights.DEFAULT)
    in_features = model.fc.in_features
    model.fc = nn.Linear(in_features, num_classes)
    return model


def save_checkpoint(
    checkpoint_path: Path,
    model: nn.Module,
    class_names: Iterable[str],
    image_size: int,
) -> None:
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "class_names": list(class_names),
            "image_size": image_size,
        },
        checkpoint_path,
    )


def load_model(checkpoint_path: str | Path, device: torch.device) -> tuple[nn.Module, list[str], int]:
    checkpoint = torch.load(checkpoint_path, map_location=device)
    class_names = checkpoint["class_names"]
    image_size = checkpoint.get("image_size", 224)

    model = create_model(num_classes=len(class_names))
    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(device)
    model.eval()
    return model, class_names, image_size
