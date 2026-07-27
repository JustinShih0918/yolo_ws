"""Train an Ultralytics detector for one initialized project."""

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
    validate_component,
    validate_dataset,
)


# User-adjustable training defaults. CLI flags may override these values.
DEFAULT_MODEL = "models/pretrained/yolo26n.pt"
DEFAULT_RUN_NAME = "experiment"
DEFAULT_EPOCHS = 100
DEFAULT_IMAGE_SIZE = 192
DEFAULT_BATCH_SIZE = 16
DEFAULT_WORKERS = 0
DEFAULT_DEVICE = None


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("project")
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--name", default=DEFAULT_RUN_NAME)
    parser.add_argument("--epochs", type=int, default=DEFAULT_EPOCHS)
    parser.add_argument("--imgsz", type=int, default=DEFAULT_IMAGE_SIZE)
    parser.add_argument("--batch", type=int, default=DEFAULT_BATCH_SIZE)
    parser.add_argument("--workers", type=int, default=DEFAULT_WORKERS)
    parser.add_argument("--device", default=DEFAULT_DEVICE)
    parser.add_argument("--exist-ok", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--workspace-root", type=Path, default=default_workspace_root())
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    validate_component(args.name, "training run name")
    paths = require_project(args.workspace_root, args.project)
    counts = validate_dataset(paths)
    configure_container_runtime(paths.workspace)

    from ultralytics import YOLO

    print("Dataset: " + ", ".join(f"{split}={count}" for split, count in counts.items()))
    model = YOLO(args.model)
    kwargs = {
        "data": str(paths.data_yaml),
        "epochs": args.epochs,
        "imgsz": args.imgsz,
        "batch": args.batch,
        "workers": args.workers,
        "project": str(paths.runs / "train"),
        "name": args.name,
        "exist_ok": args.exist_ok,
    }
    if args.device:
        kwargs["device"] = args.device
    results = model.train(**kwargs)
    save_dir = getattr(results, "save_dir", None)
    if save_dir:
        print(f"Training artifacts saved to {save_dir}")


if __name__ == "__main__":
    main()
