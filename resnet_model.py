"""Mô hình ResNet18 và tiền xử lý dùng chung cho huấn luyện và demo."""

from __future__ import annotations

import cv2
import numpy as np
import torch
from torch import nn
from torchvision.models import ResNet18_Weights, resnet18


CLASS_NAMES = ["Angry", "Disgust", "Fear", "Happy", "Sad", "Surprise", "Neutral"]
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def build_resnet18(pretrained: bool = False) -> nn.Module:
    """Tạo ResNet18 với đầu ra gồm 7 lớp cảm xúc."""
    weights = ResNet18_Weights.DEFAULT if pretrained else None
    model = resnet18(weights=weights)
    model.fc = nn.Linear(model.fc.in_features, len(CLASS_NAMES))
    return model


def apply_clahe(image_gray: np.ndarray, clip_limit: float = 2.0) -> np.ndarray:
    """Tăng tương phản cục bộ cho một ảnh xám."""
    clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=(8, 8))
    return clahe.apply(image_gray)


def image_to_tensor(
    image_gray: np.ndarray,
    image_size: int,
    mean: tuple[float, float, float] = IMAGENET_MEAN,
    std: tuple[float, float, float] = IMAGENET_STD,
) -> torch.Tensor:
    """Đổi ảnh xám thành tensor ba kênh đã chuẩn hóa cho ResNet18."""
    resized = cv2.resize(image_gray, (image_size, image_size), interpolation=cv2.INTER_AREA)
    image = resized.astype(np.float32) / 255.0
    image = np.repeat(image[None, :, :], 3, axis=0)
    tensor = torch.from_numpy(image)
    mean_tensor = torch.tensor(mean, dtype=torch.float32).view(3, 1, 1)
    std_tensor = torch.tensor(std, dtype=torch.float32).view(3, 1, 1)
    return (tensor - mean_tensor) / std_tensor


def preprocess_face(face_gray: np.ndarray, preprocessing: dict[str, object]) -> torch.Tensor:
    """Áp dụng đúng tiền xử lý đã lưu trong checkpoint."""
    if face_gray.size == 0:
        raise ValueError("Vùng khuôn mặt rỗng")
    # Dữ liệu huấn luyện gốc có kích thước 48 x 48. Thu nhỏ trước CLAHE để
    # webcam dùng đúng thứ tự tiền xử lý như khi huấn luyện.
    processed = cv2.resize(face_gray, (48, 48), interpolation=cv2.INTER_AREA)
    if bool(preprocessing.get("clahe", True)):
        processed = apply_clahe(processed, float(preprocessing.get("clahe_clip_limit", 2.0)))
    image_size = int(preprocessing.get("image_size", 112))
    mean = tuple(float(value) for value in preprocessing.get("mean", IMAGENET_MEAN))
    std = tuple(float(value) for value in preprocessing.get("std", IMAGENET_STD))
    if len(mean) != 3 or len(std) != 3 or min(std) <= 0:
        raise ValueError("Cấu hình chuẩn hóa trong checkpoint không hợp lệ")
    return image_to_tensor(processed, image_size, mean, std)
