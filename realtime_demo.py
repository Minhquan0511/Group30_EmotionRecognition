"""Demo nhận diện cảm xúc thời gian thực bằng ResNet18."""

from __future__ import annotations

import argparse
import platform
import time
from collections import deque
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
import torch

from resnet_model import CLASS_NAMES, build_resnet18, preprocess_face


WINDOW_NAME = "Group 30 - ResNet18 emotion recognition"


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


def load_model(checkpoint_path: Path, device: torch.device):
    if not checkpoint_path.exists():
        raise FileNotFoundError(
            f"Không tìm thấy checkpoint: {checkpoint_path}\n"
            "Hãy chạy python train_resnet.py trước."
        )
    saved = torch.load(checkpoint_path, map_location=device, weights_only=True)
    if not isinstance(saved, dict) or "model_state" not in saved:
        raise ValueError("Checkpoint không đúng định dạng của train_resnet.py")
    if saved.get("model_name") != "resnet18":
        raise ValueError(f"Demo yêu cầu ResNet18, checkpoint là {saved.get('model_name')!r}")
    model = build_resnet18(pretrained=False).to(device)
    model.load_state_dict(saved["model_state"])
    model.eval()
    return model, dict(saved.get("preprocessing", {}))


def load_face_detector() -> cv2.CascadeClassifier:
    cascade_path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
    detector = cv2.CascadeClassifier(cascade_path)
    if detector.empty():
        raise RuntimeError("Không tải được Haar Cascade phát hiện khuôn mặt")
    return detector


def open_camera(index: int, width: int, height: int) -> cv2.VideoCapture:
    if platform.system() == "Darwin":
        camera = cv2.VideoCapture(index, cv2.CAP_AVFOUNDATION)
        if not camera.isOpened():
            camera.release()
            camera = cv2.VideoCapture(index)
    else:
        camera = cv2.VideoCapture(index)
    if not camera.isOpened():
        raise RuntimeError(
            f"Không mở được camera {index}. Hãy kiểm tra quyền Camera của Terminal/Python."
        )
    camera.set(cv2.CAP_PROP_FRAME_WIDTH, width)
    camera.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
    return camera


def expand_box(box, frame_shape: tuple[int, ...], margin: float):
    x, y, width, height = (int(value) for value in box)
    extra_x, extra_y = int(width * margin), int(height * margin)
    return (
        max(0, x - extra_x), max(0, y - extra_y),
        min(frame_shape[1], x + width + extra_x),
        min(frame_shape[0], y + height + extra_y),
    )


@torch.no_grad()
def predict(model, face_gray, preprocessing, device: torch.device) -> np.ndarray:
    tensor = preprocess_face(face_gray, preprocessing).unsqueeze(0).to(device)
    return torch.softmax(model(tensor), dim=1)[0].cpu().numpy()


def run_check(model, preprocessing, device: torch.device) -> None:
    probabilities = predict(model, np.full((96, 96), 127, dtype=np.uint8), preprocessing, device)
    if probabilities.shape != (len(CLASS_NAMES),) or not np.isclose(probabilities.sum(), 1.0):
        raise RuntimeError("Kết quả kiểm tra mô hình không hợp lệ")
    print("Kiểm tra checkpoint thành công.")
    print(f"Thiết bị: {device}")
    print(f"Tiền xử lý: {preprocessing}")


def main() -> None:
    project_dir = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description="Demo webcam nhận diện cảm xúc bằng ResNet18")
    parser.add_argument("--checkpoint", type=Path,
                        default=project_dir / "results/multiseed_final/resnet18_unweighted/seed_123/resnet18_best.pt")
    parser.add_argument("--camera", type=int, default=0)
    parser.add_argument("--width", type=int, default=1280)
    parser.add_argument("--height", type=int, default=720)
    parser.add_argument("--smooth-frames", type=int, default=7)
    parser.add_argument("--min-confidence", type=float, default=0.40)
    parser.add_argument("--min-face-size", type=int, default=80)
    parser.add_argument("--face-margin", type=float, default=0.10)
    parser.add_argument("--mirror", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--device", choices=["auto", "cpu", "cuda", "mps"], default="auto")
    parser.add_argument("--check-only", action="store_true")
    parser.add_argument("--snapshot-dir", type=Path, default=project_dir / "snapshots")
    args = parser.parse_args()

    if args.smooth_frames < 1 or not 0 <= args.min_confidence <= 1:
        raise ValueError("Cấu hình làm mượt hoặc độ tin cậy không hợp lệ")
    if args.min_face_size < 32 or args.face_margin < 0:
        raise ValueError("Cấu hình phát hiện khuôn mặt không hợp lệ")

    device = choose_device(args.device)
    model, preprocessing = load_model(args.checkpoint, device)
    detector = load_face_detector()
    if args.check_only:
        run_check(model, preprocessing, device)
        return

    camera = open_camera(args.camera, args.width, args.height)
    probability_history = deque(maxlen=args.smooth_frames)
    previous_face = None
    previous_time = time.perf_counter()
    smoothed_fps = 0.0
    print(f"Đang chạy trên {device}. Nhấn Q để thoát, S để lưu ảnh.")
    try:
        cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_NORMAL)
        while True:
            ok, frame = camera.read()
            if not ok:
                raise RuntimeError("Không đọc được khung hình từ camera")
            if args.mirror:
                frame = cv2.flip(frame, 1)
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            faces = detector.detectMultiScale(
                cv2.equalizeHist(gray), scaleFactor=1.1, minNeighbors=5,
                minSize=(args.min_face_size, args.min_face_size),
            )
            if len(faces) > 0:
                face_box = tuple(int(v) for v in max(faces, key=lambda box: box[2] * box[3]))
                if previous_face is not None:
                    old_center = np.array([previous_face[0] + previous_face[2] / 2,
                                           previous_face[1] + previous_face[3] / 2])
                    new_center = np.array([face_box[0] + face_box[2] / 2,
                                           face_box[1] + face_box[3] / 2])
                    if np.linalg.norm(new_center - old_center) > max(face_box[2], face_box[3]):
                        probability_history.clear()
                previous_face = face_box
                x1, y1, x2, y2 = expand_box(face_box, frame.shape, args.face_margin)
                probability_history.append(predict(model, gray[y1:y2, x1:x2], preprocessing, device))
                averaged = np.mean(probability_history, axis=0)
                label_index = int(np.argmax(averaged))
                confidence = float(averaged[label_index])
                confident = confidence >= args.min_confidence
                label = CLASS_NAMES[label_index] if confident else "Uncertain"
                color = (31, 170, 120) if confident else (0, 165, 255)
                x, y, width, height = face_box
                cv2.rectangle(frame, (x, y), (x + width, y + height), color, 2)
                cv2.putText(frame, f"{label}: {confidence * 100:.1f}%",
                            (x, max(28, y - 10)), cv2.FONT_HERSHEY_SIMPLEX,
                            0.75, color, 2, cv2.LINE_AA)
            else:
                probability_history.clear()
                previous_face = None
                cv2.putText(frame, "No face detected", (20, 70),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.75, (0, 165, 255), 2, cv2.LINE_AA)

            now = time.perf_counter()
            instant_fps = 1.0 / max(now - previous_time, 1e-6)
            previous_time = now
            smoothed_fps = instant_fps if smoothed_fps == 0 else 0.9 * smoothed_fps + 0.1 * instant_fps
            cv2.putText(frame, f"ResNet18 | FPS: {smoothed_fps:.1f} | Q: quit | S: snapshot",
                        (16, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.65,
                        (255, 255, 255), 2, cv2.LINE_AA)
            cv2.imshow(WINDOW_NAME, frame)
            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), ord("Q")):
                break
            if key in (ord("s"), ord("S")):
                args.snapshot_dir.mkdir(parents=True, exist_ok=True)
                snapshot = args.snapshot_dir / f"emotion_{datetime.now():%Y%m%d_%H%M%S}.jpg"
                cv2.imwrite(str(snapshot), frame)
                print(f"Đã lưu: {snapshot}")
    finally:
        camera.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
