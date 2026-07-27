"""Run YOLO inference for deployment targets."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

_SCRIPTS_DIR = Path(__file__).resolve().parents[1]
if str(_SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPTS_DIR))

from workflow import (  # noqa: E402
    configure_container_runtime,
    default_workspace_root,
    require_project,
    resolve_weights,
    validate_component,
)


# User-adjustable deployment defaults. CLI flags may override these values.
DEFAULT_IMAGE_SIZE = 192
DEFAULT_CONFIDENCE = 0.25
DEFAULT_IOU = 0.7
DEFAULT_DEVICE = "0"
DEFAULT_RUN_NAME = "predict"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run YOLO inference for deployment targets.")
    parser.add_argument("project", help="Project that owns the model and prediction output.")
    parser.add_argument("--workspace-root", type=Path, default=default_workspace_root())
    parser.add_argument("--train-run", default=None)
    parser.add_argument("--weights", type=Path, default=None, help="Explicit YOLO .pt model override.")
    parser.add_argument("--source", required=True, help="Image, directory, video file, stream URL, or camera index.")
    parser.add_argument("--imgsz", type=int, default=DEFAULT_IMAGE_SIZE)
    parser.add_argument("--conf", type=float, default=DEFAULT_CONFIDENCE)
    parser.add_argument("--iou", type=float, default=DEFAULT_IOU)
    parser.add_argument("--device", default=DEFAULT_DEVICE, help="Use '0' for the first GPU or 'cpu' for CPU fallback.")
    parser.add_argument("--name", default=DEFAULT_RUN_NAME)
    parser.add_argument("--exist-ok", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--save-txt", action="store_true")
    parser.add_argument("--save-conf", action="store_true")
    parser.add_argument("--show", action="store_true")
    parser.add_argument("--vid-stride", type=int, default=1)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    validate_component(args.name, "prediction run name")
    paths = require_project(args.workspace_root, args.project)
    weights = resolve_weights(paths, args.train_run, args.weights)
    configure_container_runtime(paths.workspace)

    from ultralytics import YOLO

    model = YOLO(str(weights))
    results = model.predict(
        source=args.source,
        imgsz=args.imgsz,
        conf=args.conf,
        iou=args.iou,
        device=args.device,
        project=str(paths.runs / "predict"),
        name=args.name,
        exist_ok=args.exist_ok,
        save=True,
        save_txt=args.save_txt,
        save_conf=args.save_conf,
        show=args.show,
        vid_stride=args.vid_stride,
    )

    save_dir = getattr(results[0], "save_dir", None) if results else None
    if save_dir:
        print(f"Deployment predictions saved to {save_dir}")


if __name__ == "__main__":
    main()
