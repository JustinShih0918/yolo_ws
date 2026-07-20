"""Shared crop+enhance+detect inference pipeline for the pin-into-hole task.

Mirrors the training pipeline: raw grayscale frame -> preprocess() (fixed crop +
brightening, from scripts/preprocess/preprocess.py) -> YOLO detect on the crop.
Used by scripts/inference/benchmark_pipeline.py and live-deployment commands.

The crop center normally comes from an upstream detector; since that stage isn't
built yet, load_and_crop() falls back to the filename-encoded ground-truth center
(the same source preprocess.py's own training/batch path uses).
"""

from __future__ import annotations

import sys
from pathlib import Path

import cv2
import numpy as np

_PREPROCESS_DIR = Path(__file__).resolve().parents[1] / "preprocess"
if str(_PREPROCESS_DIR) not in sys.path:
    sys.path.insert(0, str(_PREPROCESS_DIR))

from preprocess import (  # noqa: E402
    DEFAULT_METHOD,
    load_grayscale,
    parse_center,
    preprocess as crop_and_enhance,
    resolve_crop_center,
)

__all__ = [
    "DEFAULT_METHOD",
    "load_and_crop",
    "to_bgr",
    "run_detection",
]


def load_and_crop(path: Path, method: str = DEFAULT_METHOD) -> tuple[np.ndarray, tuple[int, int]]:
    """Load a raw frame and return its crop+enhance output plus the resolved (cx, cy)."""
    x, y, _ = parse_center(path.name)
    cx, cy = resolve_crop_center(x, y)
    image = load_grayscale(path)
    crop = crop_and_enhance(image, cx, cy, method=method)
    return crop, (cx, cy)


def to_bgr(crop: np.ndarray) -> np.ndarray:
    """Replicate a single-channel crop to 3-channel BGR.

    Matches what cv2.imread(path) does by default when Ultralytics loads a
    single-channel PNG from disk during training, so inference sees the same
    channel layout the model was trained on.
    """
    return cv2.cvtColor(crop, cv2.COLOR_GRAY2BGR)


def run_detection(model, crop: np.ndarray, imgsz: int, conf: float, iou: float, device: str):
    """Run a single-frame YOLO prediction on a preprocessed crop, no I/O side effects."""
    return model.predict(
        source=to_bgr(crop),
        imgsz=imgsz,
        conf=conf,
        iou=iou,
        device=device,
        save=False,
        verbose=False,
    )
