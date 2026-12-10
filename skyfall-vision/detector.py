"""Run one trained Skyfall detector on a perspective image."""

import json
from pathlib import Path

from dataset import IMAGE_EXTENSIONS


def _check_classes(model):
    if model.names != {0: "rocket"}:
        raise ValueError("expected a checkpoint trained for the single class 'rocket'")


def load_detector(checkpoint):
    """Load a trained detector once for inference on multiple images."""
    from ultralytics import YOLO

    model = YOLO(str(checkpoint), task="detect")
    _check_classes(model)
    return model


def predict_image(model, image, *, imgsz=640, device="cpu", conf=0.25, output=None):
    """Return pixel XYXY detections for a local image path or a BGR NumPy image.

    If output is set, also write annotated.png and detections.json there.
    """
    if isinstance(image, (str, Path)):
        path = Path(image).resolve()
        if not path.is_file() or path.suffix.lower() not in IMAGE_EXTENSIONS:
            raise ValueError(f"expected a supported local image file: {path}")
        if output is not None and path == (Path(output) / "annotated.png").resolve():
            raise ValueError("annotated.png would overwrite the input image")
        image = str(path)
    if not 0 <= conf <= 1:
        raise ValueError("confidence threshold must be between 0 and 1")

    (result,) = model.predict(source=image, imgsz=imgsz, device=device, conf=conf, verbose=False)
    boxes = result.boxes
    detections = []
    if boxes is not None:
        for xyxy, confidence in zip(boxes.xyxy.tolist(), boxes.conf.tolist(), strict=True):
            detections.append({"box_xyxy": xyxy, "confidence": confidence})

    if output is not None:
        output = Path(output)
        output.mkdir(parents=True, exist_ok=True)
        result.save(filename=str(output / "annotated.png"))
        report = {"detections": detections}
        (output / "detections.json").write_text(
            json.dumps(report, indent=2) + "\n", encoding="utf-8"
        )
    return detections
