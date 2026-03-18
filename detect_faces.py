from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import torch
from PIL import Image
from torchvision import transforms

from emotion_model import load_model


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Detect faces and predict emotions.")
    parser.add_argument("--checkpoint", type=Path, required=True, help="Path to the trained checkpoint.")
    parser.add_argument("--image", type=Path, help="Path to an input image.")
    parser.add_argument("--output", type=Path, default=Path("outputs/prediction.jpg"), help="Annotated output path.")
    parser.add_argument("--camera-index", type=int, default=0, help="Webcam index to use when --image is omitted.")
    parser.add_argument("--min-face-size", type=int, default=40, help="Minimum face size in pixels.")
    return parser.parse_args()


def make_transform(image_size: int):
    return transforms.Compose(
        [
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ]
    )


def predict_face(face_bgr, model, transform, class_names, device):
    face_rgb = cv2.cvtColor(face_bgr, cv2.COLOR_BGR2RGB)
    tensor = transform(Image.fromarray(face_rgb)).unsqueeze(0).to(device)

    with torch.no_grad():
        logits = model(tensor)
        probabilities = torch.softmax(logits, dim=1)[0]
        class_index = int(probabilities.argmax().item())
        confidence = float(probabilities[class_index].item())

    return class_names[class_index], confidence


def annotate_frame(frame, model, transform, class_names, detector, device, min_face_size):
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces = detector.detectMultiScale(
        gray,
        scaleFactor=1.1,
        minNeighbors=5,
        minSize=(min_face_size, min_face_size),
    )

    for x, y, w, h in faces:
        face = frame[y : y + h, x : x + w]
        if face.size == 0:
            continue

        label, confidence = predict_face(face, model, transform, class_names, device)
        cv2.rectangle(frame, (x, y), (x + w, y + h), (40, 180, 99), 2)
        text = f"{label} ({confidence:.2f})"
        cv2.putText(
            frame,
            text,
            (x, max(20, y - 10)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (40, 180, 99),
            2,
            cv2.LINE_AA,
        )

    return frame, len(faces)


def run_on_image(args, model, transform, class_names, detector, device):
    frame = cv2.imread(str(args.image))
    if frame is None:
        raise FileNotFoundError(f"Could not read image: {args.image}")

    annotated, face_count = annotate_frame(
        frame=frame,
        model=model,
        transform=transform,
        class_names=class_names,
        detector=detector,
        device=device,
        min_face_size=args.min_face_size,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(args.output), annotated)
    print(f"Detected {face_count} face(s). Saved output to {args.output}")


def run_on_webcam(args, model, transform, class_names, detector, device):
    capture = cv2.VideoCapture(args.camera_index)
    if not capture.isOpened():
        raise RuntimeError(f"Could not open camera index {args.camera_index}")

    print("Press q to quit.")
    while True:
        ok, frame = capture.read()
        if not ok:
            break

        annotated, _ = annotate_frame(
            frame=frame,
            model=model,
            transform=transform,
            class_names=class_names,
            detector=detector,
            device=device,
            min_face_size=args.min_face_size,
        )
        cv2.imshow("Face Emotion Detection", annotated)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    capture.release()
    cv2.destroyAllWindows()


def main() -> None:
    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, class_names, image_size = load_model(args.checkpoint, device)
    transform = make_transform(image_size)
    detector = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")

    if detector.empty():
        raise RuntimeError("OpenCV Haar cascade could not be loaded.")

    if args.image:
        run_on_image(args, model, transform, class_names, detector, device)
    else:
        run_on_webcam(args, model, transform, class_names, detector, device)


if __name__ == "__main__":
    main()
