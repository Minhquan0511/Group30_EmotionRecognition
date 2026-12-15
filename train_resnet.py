"""Huấn luyện ResNet18 bằng transfer learning trên toàn bộ FER-2013."""

from __future__ import annotations

import argparse
import copy
import csv
import json
import random
import time
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
)
from torch import nn
from torch.utils.data import DataLoader, Dataset

from resnet_model import (
    CLASS_NAMES,
    IMAGENET_MEAN,
    IMAGENET_STD,
    apply_clahe,
    build_resnet18,
    image_to_tensor,
)


class FerResNetDataset(Dataset):
    def __init__(self, images: np.ndarray, labels: np.ndarray, image_size: int, augment: bool) -> None:
        self.images = images
        self.labels = labels
        self.image_size = image_size
        self.augment = augment

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        image = self.images[index].copy()
        if self.augment:
            if random.random() < 0.5:
                image = cv2.flip(image, 1)
            angle = random.uniform(-12.0, 12.0)
            scale = random.uniform(0.90, 1.10)
            shift_x = random.uniform(-4.0, 4.0)
            shift_y = random.uniform(-4.0, 4.0)
            matrix = cv2.getRotationMatrix2D((23.5, 23.5), angle, scale)
            matrix[0, 2] += shift_x
            matrix[1, 2] += shift_y
            image = cv2.warpAffine(
                image, matrix, (48, 48), flags=cv2.INTER_LINEAR,
                borderMode=cv2.BORDER_REFLECT_101,
            )
            contrast = random.uniform(0.85, 1.15)
            brightness = random.uniform(-10.0, 10.0)
            image = np.clip(image.astype(np.float32) * contrast + brightness, 0, 255)
        return image_to_tensor(image, self.image_size), torch.tensor(int(self.labels[index]))


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def choose_device(requested: str) -> torch.device:
    if requested != "auto":
        if requested == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA không khả dụng")
        if requested == "mps" and not torch.backends.mps.is_available():
            raise RuntimeError("MPS không khả dụng")
        return torch.device(requested)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def class_weights(labels: np.ndarray) -> torch.Tensor:
    counts = np.bincount(labels, minlength=len(CLASS_NAMES)).astype(np.float32)
    return torch.tensor(len(labels) / (len(CLASS_NAMES) * np.maximum(counts, 1.0)))


def set_trainable(model: nn.Module, stage: str) -> None:
    for parameter in model.parameters():
        parameter.requires_grad = stage == "fine_tune"
    if stage == "head":
        for parameter in model.fc.parameters():
            parameter.requires_grad = True


@torch.no_grad()
def evaluate(model: nn.Module, loader: DataLoader, device: torch.device, criterion: nn.Module):
    model.eval()
    losses, targets, predictions = [], [], []
    for images, labels in loader:
        images, labels = images.to(device), labels.to(device)
        logits = model(images)
        losses.append(float(criterion(logits, labels).item()))
        targets.extend(labels.cpu().tolist())
        predictions.extend(logits.argmax(dim=1).cpu().tolist())
    targets_array = np.asarray(targets)
    predictions_array = np.asarray(predictions)
    return (
        float(np.mean(losses)),
        float(accuracy_score(targets_array, predictions_array)),
        float(f1_score(targets_array, predictions_array, average="macro", zero_division=0)),
        targets_array,
        predictions_array,
    )


def save_outputs(history, targets, predictions, output_dir: Path) -> None:
    with (output_dir / "history.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=history[0].keys())
        writer.writeheader()
        writer.writerows(history)
    epochs = [row["epoch"] for row in history]
    figure, axes = plt.subplots(1, 2, figsize=(9, 3.5))
    axes[0].plot(epochs, [row["train_loss"] for row in history], label="Train")
    axes[0].plot(epochs, [row["val_loss"] for row in history], label="Validation")
    axes[0].set_title("Loss")
    axes[0].legend()
    axes[1].plot(epochs, [row["val_accuracy"] for row in history], label="Accuracy")
    axes[1].plot(epochs, [row["val_macro_f1"] for row in history], label="Macro-F1")
    axes[1].set_title("Validation metrics")
    axes[1].legend()
    figure.tight_layout()
    figure.savefig(output_dir / "resnet18_history.png", dpi=160)
    plt.close(figure)

    matrix = confusion_matrix(targets, predictions, labels=range(len(CLASS_NAMES)))
    figure, axis = plt.subplots(figsize=(6.2, 5.2))
    image = axis.imshow(matrix, cmap="Blues")
    figure.colorbar(image, ax=axis, fraction=0.046, pad=0.04)
    axis.set_xticks(range(len(CLASS_NAMES)), CLASS_NAMES, rotation=35, ha="right")
    axis.set_yticks(range(len(CLASS_NAMES)), CLASS_NAMES)
    axis.set_xlabel("Predicted")
    axis.set_ylabel("True")
    for row in range(len(CLASS_NAMES)):
        for column in range(len(CLASS_NAMES)):
            axis.text(column, row, matrix[row, column], ha="center", va="center", fontsize=8)
    figure.tight_layout()
    figure.savefig(output_dir / "resnet18_confusion_matrix.png", dpi=160)
    plt.close(figure)

    precision, recall, f1, support = precision_recall_fscore_support(
        targets,
        predictions,
        labels=range(len(CLASS_NAMES)),
        zero_division=0,
    )
    metrics = {
        "classes": {
            name: {
                "precision": round(float(precision[index]), 6),
                "recall": round(float(recall[index]), 6),
                "f1": round(float(f1[index]), 6),
                "support": int(support[index]),
            }
            for index, name in enumerate(CLASS_NAMES)
        },
        "confusion_matrix": matrix.tolist(),
    }
    (output_dir / "resnet18_test_metrics.json").write_text(
        json.dumps(metrics, indent=2), encoding="utf-8"
    )


def main() -> None:
    project_dir = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description="Huấn luyện ResNet18 trên FER-2013")
    parser.add_argument("--data", type=Path, default=project_dir / "data/fer2013_full.npz")
    parser.add_argument("--output-dir", type=Path, default=project_dir / "results/resnet18")
    parser.add_argument("--image-size", type=int, default=112)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--head-epochs", type=int, default=3)
    parser.add_argument("--fine-tune-epochs", type=int, default=8)
    parser.add_argument("--head-learning-rate", type=float, default=1e-3)
    parser.add_argument("--fine-tune-learning-rate", type=float, default=1e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--patience", type=int, default=4)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", choices=["auto", "cpu", "cuda", "mps"], default="auto")
    parser.add_argument("--pretrained", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--clahe", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--clahe-clip-limit", type=float, default=2.0)
    parser.add_argument("--augment", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument(
        "--class-weight",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Bật/tắt trọng số lớp trong CrossEntropyLoss",
    )
    args = parser.parse_args()

    if args.image_size < 64 or args.head_epochs < 0 or args.fine_tune_epochs < 1:
        raise ValueError("Cấu hình kích thước ảnh hoặc số epoch không hợp lệ")
    set_seed(args.seed)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    data = np.load(args.data)
    required = {f"{kind}_{split}" for kind in ("x", "y") for split in ("train", "val", "test")}
    missing = required - set(data.files)
    if missing:
        raise ValueError(f"Tệp dữ liệu thiếu: {sorted(missing)}")
    images = {split: data[f"x_{split}"] for split in ("train", "val", "test")}
    labels = {split: data[f"y_{split}"] for split in ("train", "val", "test")}
    if args.clahe:
        print("Đang áp dụng CLAHE cho train/validation/test...")
        images = {
            split: np.stack([apply_clahe(image, args.clahe_clip_limit) for image in split_images])
            for split, split_images in images.items()
        }
    datasets = {
        split: FerResNetDataset(images[split], labels[split], args.image_size, split == "train" and args.augment)
        for split in ("train", "val", "test")
    }
    loaders = {
        split: DataLoader(dataset, batch_size=args.batch_size, shuffle=split == "train",
                          num_workers=args.num_workers, pin_memory=torch.cuda.is_available())
        for split, dataset in datasets.items()
    }
    device = choose_device(args.device)
    print(f"Thiết bị: {device}")
    print(f"Kích thước tập: { {split: len(dataset) for split, dataset in datasets.items()} }")
    model = build_resnet18(pretrained=args.pretrained).to(device)
    loss_weights = class_weights(labels["train"]).to(device) if args.class_weight else None
    criterion = nn.CrossEntropyLoss(weight=loss_weights)
    preprocessing = {
        "image_size": args.image_size, "clahe": args.clahe,
        "clahe_clip_limit": args.clahe_clip_limit, "normalization": "imagenet",
        "mean": list(IMAGENET_MEAN), "std": list(IMAGENET_STD),
    }
    config = vars(args).copy()
    config.update({"data": str(args.data), "output_dir": str(args.output_dir),
                   "resolved_device": str(device), "preprocessing": preprocessing,
                   "split_sizes": {split: len(dataset) for split, dataset in datasets.items()}})
    (args.output_dir / "run_config.json").write_text(
        json.dumps(config, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    stages = []
    if args.head_epochs:
        stages.append(("head", args.head_epochs, args.head_learning_rate))
    stages.append(("fine_tune", args.fine_tune_epochs, args.fine_tune_learning_rate))
    best_state = copy.deepcopy(model.state_dict())
    best_val_f1, best_epoch, stale_epochs, global_epoch = -1.0, 0, 0, 0
    history = []
    start_time = time.perf_counter()
    for stage, stage_epochs, learning_rate in stages:
        set_trainable(model, stage)
        optimizer = torch.optim.AdamW(
            (p for p in model.parameters() if p.requires_grad),
            lr=learning_rate, weight_decay=args.weight_decay,
        )
        print(f"\nGiai đoạn {stage}: {stage_epochs} epoch, learning rate={learning_rate:g}")
        for _ in range(stage_epochs):
            global_epoch += 1
            model.train()
            train_losses = []
            for batch_images, batch_labels in loaders["train"]:
                batch_images, batch_labels = batch_images.to(device), batch_labels.to(device)
                optimizer.zero_grad()
                loss = criterion(model(batch_images), batch_labels)
                loss.backward()
                optimizer.step()
                train_losses.append(float(loss.item()))
            val_loss, val_accuracy, val_f1, _, _ = evaluate(model, loaders["val"], device, criterion)
            train_loss = float(np.mean(train_losses))
            history.append({"epoch": global_epoch, "stage": stage,
                            "train_loss": round(train_loss, 6), "val_loss": round(val_loss, 6),
                            "val_accuracy": round(val_accuracy, 6), "val_macro_f1": round(val_f1, 6)})
            print(f"Epoch {global_epoch:02d}: train_loss={train_loss:.4f}, "
                  f"val_acc={val_accuracy:.4f}, val_macro_f1={val_f1:.4f}")
            if val_f1 > best_val_f1:
                best_val_f1, best_epoch, stale_epochs = val_f1, global_epoch, 0
                best_state = copy.deepcopy(model.state_dict())
                torch.save({"model_state": best_state, "model_name": "resnet18",
                            "class_names": CLASS_NAMES, "preprocessing": preprocessing,
                            "best_epoch": best_epoch, "best_val_macro_f1": best_val_f1},
                           args.output_dir / "resnet18_best.pt")
            else:
                stale_epochs += 1
            if stage == "fine_tune" and stale_epochs >= args.patience:
                print(f"Dừng sớm sau {args.patience} epoch không cải thiện.")
                break
        if stage == "fine_tune" and stale_epochs >= args.patience:
            break

    elapsed = time.perf_counter() - start_time
    model.load_state_dict(best_state)
    test_loss, test_accuracy, test_f1, targets, predictions = evaluate(model, loaders["test"], device, criterion)
    save_outputs(history, targets, predictions, args.output_dir)
    summary = {"model": "resnet18", "parameters": sum(p.numel() for p in model.parameters()),
               "best_epoch": best_epoch, "best_val_macro_f1": round(best_val_f1, 6),
               "test_loss": round(test_loss, 6), "test_accuracy": round(test_accuracy, 6),
               "test_macro_f1": round(test_f1, 6), "training_seconds": round(elapsed, 2)}
    (args.output_dir / "summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print("\nKết quả cuối:\n" + json.dumps(summary, indent=2, ensure_ascii=False))
    print(f"Checkpoint: {args.output_dir / 'resnet18_best.pt'}")


if __name__ == "__main__":
    main()
