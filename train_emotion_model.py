from __future__ import annotations

import argparse
import copy
import random
from pathlib import Path

import torch
from torch import nn
from torch.utils.data import DataLoader, random_split
from torchvision import datasets, transforms

from emotion_model import create_model, save_checkpoint


IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train an emotion classifier on face images.")
    parser.add_argument("--data-dir", type=Path, required=True, help="Dataset root directory.")
    parser.add_argument("--output-dir", type=Path, default=Path("checkpoints"), help="Where to save the model.")
    parser.add_argument("--epochs", type=int, default=10, help="Number of training epochs.")
    parser.add_argument("--batch-size", type=int, default=32, help="Mini-batch size.")
    parser.add_argument("--image-size", type=int, default=96, help="Square image size for training.")
    parser.add_argument("--learning-rate", type=float, default=1e-3, help="Optimizer learning rate.")
    parser.add_argument("--val-split", type=float, default=0.2, help="Validation split if no val folder exists.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed.")
    parser.add_argument("--num-workers", type=int, default=0, help="DataLoader worker count.")
    parser.add_argument("--log-interval", type=int, default=50, help="How often to print batch progress.")
    return parser.parse_args()


def set_seed(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def count_images(path: Path) -> int:
    return sum(1 for file_path in path.rglob("*") if file_path.suffix.lower() in IMAGE_EXTENSIONS)


def looks_like_imagefolder(path: Path) -> bool:
    class_dirs = [entry for entry in path.iterdir() if entry.is_dir()]
    if not class_dirs:
        return False
    return any(count_images(class_dir) > 0 for class_dir in class_dirs)


def build_datasets(data_dir: Path, image_size: int, val_split: float, seed: int):
    train_transform = transforms.Compose(
        [
            transforms.Resize((image_size, image_size)),
            transforms.RandomHorizontalFlip(),
            transforms.RandomRotation(10),
            transforms.ColorJitter(brightness=0.2, contrast=0.2),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ]
    )
    eval_transform = transforms.Compose(
        [
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ]
    )

    train_dir = data_dir / "train"
    val_dir_candidates = [data_dir / "val", data_dir / "valid", data_dir / "validation"]
    val_dir = next((path for path in val_dir_candidates if path.exists()), None)

    if (
        train_dir.exists()
        and val_dir is not None
        and looks_like_imagefolder(train_dir)
        and looks_like_imagefolder(val_dir)
    ):
        train_dataset = datasets.ImageFolder(train_dir, transform=train_transform)
        val_dataset = datasets.ImageFolder(val_dir, transform=eval_transform)
        if train_dataset.classes != val_dataset.classes:
            raise ValueError("Train and validation folders must contain the same class names.")
        return train_dataset, val_dataset, train_dataset.classes

    dataset_root = train_dir if train_dir.exists() and looks_like_imagefolder(train_dir) else data_dir
    full_dataset = datasets.ImageFolder(dataset_root, transform=train_transform)
    class_names = full_dataset.classes

    val_size = max(1, int(len(full_dataset) * val_split))
    train_size = len(full_dataset) - val_size
    if train_size <= 0:
        raise ValueError("Dataset is too small. Add more images or lower --val-split.")

    generator = torch.Generator().manual_seed(seed)
    train_subset, val_subset = random_split(full_dataset, [train_size, val_size], generator=generator)

    # Validation should not use augmentation.
    full_dataset_for_eval = datasets.ImageFolder(dataset_root, transform=eval_transform)
    val_subset.dataset = full_dataset_for_eval
    return train_subset, val_subset, class_names


def run_epoch(model, dataloader, criterion, optimizer, device, log_interval):
    model.train()
    running_loss = 0.0
    running_correct = 0
    total = 0

    for batch_index, (images, labels) in enumerate(dataloader, start=1):
        images = images.to(device)
        labels = labels.to(device)

        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()

        running_loss += loss.item() * images.size(0)
        predictions = outputs.argmax(dim=1)
        running_correct += (predictions == labels).sum().item()
        total += labels.size(0)

        if batch_index % log_interval == 0 or batch_index == len(dataloader):
            avg_loss = running_loss / total
            avg_accuracy = running_correct / total
            print(
                f"  batch {batch_index}/{len(dataloader)} | "
                f"loss={avg_loss:.4f} acc={avg_accuracy:.4f}",
                flush=True,
            )

    return running_loss / total, running_correct / total


@torch.no_grad()
def evaluate(model, dataloader, criterion, device):
    model.eval()
    running_loss = 0.0
    running_correct = 0
    total = 0

    for images, labels in dataloader:
        images = images.to(device)
        labels = labels.to(device)

        outputs = model(images)
        loss = criterion(outputs, labels)

        running_loss += loss.item() * images.size(0)
        predictions = outputs.argmax(dim=1)
        running_correct += (predictions == labels).sum().item()
        total += labels.size(0)

    return running_loss / total, running_correct / total


def main() -> None:
    args = parse_args()
    set_seed(args.seed)

    if not args.data_dir.exists():
        raise FileNotFoundError(f"Dataset directory does not exist: {args.data_dir}")

    train_dataset, val_dataset, class_names = build_datasets(
        data_dir=args.data_dir,
        image_size=args.image_size,
        val_split=args.val_split,
        seed=args.seed,
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = create_model(num_classes=len(class_names)).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=args.learning_rate)

    best_val_accuracy = 0.0
    best_state = copy.deepcopy(model.state_dict())

    print(f"Device: {device}")
    print(f"Classes: {class_names}")
    print(f"Training samples: {len(train_dataset)}")
    print(f"Validation samples: {len(val_dataset)}")

    for epoch in range(1, args.epochs + 1):
        print(f"Starting epoch {epoch}/{args.epochs}", flush=True)
        train_loss, train_accuracy = run_epoch(
            model,
            train_loader,
            criterion,
            optimizer,
            device,
            args.log_interval,
        )
        val_loss, val_accuracy = evaluate(model, val_loader, criterion, device)

        if val_accuracy > best_val_accuracy:
            best_val_accuracy = val_accuracy
            best_state = copy.deepcopy(model.state_dict())

        print(
            f"Epoch {epoch}/{args.epochs} | "
            f"train_loss={train_loss:.4f} train_acc={train_accuracy:.4f} | "
            f"val_loss={val_loss:.4f} val_acc={val_accuracy:.4f}"
        )

    model.load_state_dict(best_state)
    checkpoint_path = args.output_dir / "best_emotion_model.pt"
    save_checkpoint(
        checkpoint_path=checkpoint_path,
        model=model,
        class_names=class_names,
        image_size=args.image_size,
    )
    print(f"Saved best model to {checkpoint_path}")


if __name__ == "__main__":
    main()
