"""Run YOLO inference for deployment targets."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

_SCRIPTS_DIR = Path(__file__).resolve().parents[1]
if str(_SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPTS_DIR))

from runtime.container_runtime import configure_container_runtime  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run YOLO inference for deployment targets.")
    parser.add_argument("--workspace-root", type=Path, default=Path(__file__).resolve().parents[2])
    parser.add_argument("--weights", required=True, help="Path to a YOLO .pt model.")
    parser.add_argument("--source", required=True, help="Image, directory, video file, stream URL, or camera index.")
    parser.add_argument("--imgsz", type=int, default=192)
    parser.add_argument("--conf", type=float, default=0.25)
    parser.add_argument("--iou", type=float, default=0.7)
    parser.add_argument("--device", default="0", help="Use '0' for the first GPU or 'cpu' for CPU fallback.")
    parser.add_argument("--project", default="runs/deploy")
    parser.add_argument("--name", default="predict")
    parser.add_argument("--exist-ok", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--save-txt", action="store_true")
    parser.add_argument("--save-conf", action="store_true")
    parser.add_argument("--show", action="store_true")
    parser.add_argument("--vid-stride", type=int, default=1)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    workspace_root = args.workspace_root.resolve()
    configure_container_runtime(workspace_root)

    from ultralytics import YOLO

    model = YOLO(args.weights)
    results = model.predict(
        source=args.source,
        imgsz=args.imgsz,
        conf=args.conf,
        iou=args.iou,
        device=args.device,
        project=args.project,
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
