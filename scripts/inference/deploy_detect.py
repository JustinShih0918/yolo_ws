"""
The caller supplies an already-cropped grayscale image. ``PinDetector`` brings
that crop into the same form used for training, runs a CPU-only YOLO prediction,
returns the strongest detection, and appends the result to a CSV file.
"""

from __future__ import annotations

import csv
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, TextIO

import cv2
import numpy as np


CROP_SIZE = 180
MODEL_IMAGE_SIZE = 192
GLOBAL_LOW_PERCENTILE = 1.0
GLOBAL_HIGH_PERCENTILE = 99.0
DEVICE = "cpu"

CSV_FIELDS = (
    "pin_name",
    "detected",
    "confidence",
    "bbox_x1",
    "bbox_y1",
    "bbox_x2",
    "bbox_y2",
)

__all__ = ["DetectionResult", "PinDetector"]


@dataclass(frozen=True)
class DetectionResult:
    """One pin inference result in the 180x180 crop coordinate system."""

    pin_name: str
    detected: bool
    confidence: float
    bbox_xyxy: tuple[float, float, float, float]


def _load_model(weights_path: Path) -> Any:
    """Load Ultralytics lazily so importing this module has no model side effects."""

    from ultralytics import YOLO

    return YOLO(str(weights_path))


def _stretch(image: np.ndarray, low_value: float, high_value: float) -> np.ndarray:
    """Match the global-stretch implementation used to prepare training data."""

    if high_value <= low_value:
        return image.copy()
    scaled = (image.astype(np.float32) - low_value) * (255.0 / (high_value - low_value))
    return np.clip(scaled, 0, 255).astype(np.uint8)


def _enhance_global_stretch(image: np.ndarray) -> np.ndarray:
    return _stretch(
        image,
        float(np.percentile(image, GLOBAL_LOW_PERCENTILE)),
        float(np.percentile(image, GLOBAL_HIGH_PERCENTILE)),
    )


def _prepare_image(cropped_image: np.ndarray) -> np.ndarray:
    """Validate, resize, enhance, and convert one crop to three-channel BGR."""

    if not isinstance(cropped_image, np.ndarray):
        raise TypeError("cropped_image must be a NumPy array")
    if cropped_image.dtype != np.uint8:
        raise TypeError(f"cropped_image must use uint8 pixels, got {cropped_image.dtype}")
    if cropped_image.size == 0:
        raise ValueError("cropped_image cannot be empty")

    if cropped_image.ndim == 2:
        grayscale = cropped_image
    elif cropped_image.ndim == 3 and cropped_image.shape[2] == 1:
        grayscale = cropped_image[:, :, 0]
    else:
        raise ValueError(
            "cropped_image must be grayscale with shape (height, width) "
            "or (height, width, 1)"
        )

    if grayscale.shape != (CROP_SIZE, CROP_SIZE):
        grayscale = cv2.resize(
            grayscale,
            (CROP_SIZE, CROP_SIZE),
            interpolation=cv2.INTER_LINEAR,
        )

    enhanced = _enhance_global_stretch(grayscale)
    return cv2.cvtColor(enhanced, cv2.COLOR_GRAY2BGR)


def _as_numpy(value: Any) -> np.ndarray:
    """Convert a CPU or torch-like inference value to a NumPy array."""

    if hasattr(value, "detach"):
        value = value.detach()
    if hasattr(value, "cpu"):
        value = value.cpu()
    if hasattr(value, "numpy"):
        value = value.numpy()
    return np.asarray(value)


def _no_detection(pin_name: str) -> DetectionResult:
    nan_bbox = (math.nan, math.nan, math.nan, math.nan)
    return DetectionResult(
        pin_name=pin_name,
        detected=False,
        confidence=math.nan,
        bbox_xyxy=nan_bbox,
    )


def _extract_detection(pin_name: str, predictions: Any) -> DetectionResult:
    """Return the highest-confidence box from one Ultralytics prediction."""

    if predictions is None:
        return _no_detection(pin_name)

    try:
        result = predictions[0]
    except (IndexError, TypeError):
        return _no_detection(pin_name)

    boxes = getattr(result, "boxes", None)
    if boxes is None or len(boxes) == 0:
        return _no_detection(pin_name)

    confidence_values = _as_numpy(getattr(boxes, "conf", None)).reshape(-1)
    coordinate_values = _as_numpy(getattr(boxes, "xyxy", None))
    if confidence_values.size == 0:
        return _no_detection(pin_name)
    if coordinate_values.ndim != 2 or coordinate_values.shape != (confidence_values.size, 4):
        raise RuntimeError(
            "YOLO returned inconsistent box data: expected one xyxy row per confidence"
        )

    best_index = int(np.argmax(confidence_values))
    bbox = tuple(float(value) for value in coordinate_values[best_index])
    return DetectionResult(
        pin_name=pin_name,
        detected=True,
        confidence=float(confidence_values[best_index]),
        bbox_xyxy=bbox,
    )


class PinDetector:
    """Load one pin model and append each inference result to a CSV file."""

    def __init__(
        self,
        weights_path: str | Path,
        csv_path: str | Path,
        *,
        confidence: float = 0.25,
        iou: float = 0.7,
    ) -> None:
        self.weights_path = Path(weights_path).expanduser().resolve()
        if not self.weights_path.is_file():
            raise FileNotFoundError(f"Model weights do not exist: {self.weights_path}")

        self.csv_path = Path(csv_path).expanduser().resolve()
        if self.csv_path.exists() and not self.csv_path.is_file():
            raise IsADirectoryError(f"CSV path is not a file: {self.csv_path}")

        self.confidence = float(confidence)
        self.iou = float(iou)
        if not 0.0 <= self.confidence <= 1.0:
            raise ValueError("confidence must be between 0.0 and 1.0")
        if not 0.0 <= self.iou <= 1.0:
            raise ValueError("iou must be between 0.0 and 1.0")

        self._validate_existing_header()
        self._model = _load_model(self.weights_path)
        self._csv_file: TextIO | None = None
        self._csv_writer: Any = None
        self._open_csv()

    def _validate_existing_header(self) -> None:
        if not self.csv_path.is_file() or self.csv_path.stat().st_size == 0:
            return
        with self.csv_path.open("r", encoding="utf-8-sig", newline="") as input_file:
            header = next(csv.reader(input_file), None)
        if header != list(CSV_FIELDS):
            raise ValueError(
                f"Existing CSV header in {self.csv_path} is incompatible: "
                f"expected {list(CSV_FIELDS)}, got {header}"
            )

    def _open_csv(self) -> None:
        write_header = not self.csv_path.exists() or self.csv_path.stat().st_size == 0
        self.csv_path.parent.mkdir(parents=True, exist_ok=True)
        self._csv_file = self.csv_path.open("a", encoding="utf-8", newline="")
        self._csv_writer = csv.writer(self._csv_file)
        if write_header:
            self._csv_writer.writerow(CSV_FIELDS)
            self._csv_file.flush()

    @property
    def closed(self) -> bool:
        return self._csv_file is None or self._csv_file.closed

    def detect(self, pin_name: str, cropped_image: np.ndarray) -> DetectionResult:
        """Run one inference, append its result to CSV, and return it."""

        if self.closed:
            raise RuntimeError("PinDetector is closed")
        if not isinstance(pin_name, str):
            raise TypeError("pin_name must be a string")
        if not pin_name.strip():
            raise ValueError("pin_name cannot be empty")

        model_input = _prepare_image(cropped_image)
        predictions = self._model.predict(
            source=model_input,
            imgsz=MODEL_IMAGE_SIZE,
            conf=self.confidence,
            iou=self.iou,
            device=DEVICE,
            save=False,
            verbose=False,
        )
        result = _extract_detection(pin_name, predictions)
        self._write_result(result)
        return result

    def _write_result(self, result: DetectionResult) -> None:
        if self.closed or self._csv_writer is None or self._csv_file is None:
            raise RuntimeError("PinDetector is closed")
        self._csv_writer.writerow(
            (
                result.pin_name,
                result.detected,
                result.confidence,
                *result.bbox_xyxy,
            )
        )
        self._csv_file.flush()

    def close(self) -> None:
        """Flush and close the detector's CSV file; safe to call repeatedly."""

        if self._csv_file is not None and not self._csv_file.closed:
            self._csv_file.flush()
            self._csv_file.close()

    def __enter__(self) -> "PinDetector":
        if self.closed:
            raise RuntimeError("PinDetector is closed")
        return self

    def __exit__(self, exc_type: Any, exc_value: Any, traceback: Any) -> None:
        self.close()
