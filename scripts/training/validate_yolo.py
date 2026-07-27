"""Evaluate a project's trained model on its validation split."""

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
    validate_dataset,
)


DEFAULT_IMAGE_SIZE = 192
DEFAULT_BATCH_SIZE = 16
DEFAULT_WORKERS = 0
DEFAULT_DEVICE = None


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("project")
    parser.add_argument("--train-run", default=None)
    parser.add_argument("--weights", type=Path, default=None)
    parser.add_argument("--imgsz", type=int, default=DEFAULT_IMAGE_SIZE)
    parser.add_argument("--batch", type=int, default=DEFAULT_BATCH_SIZE)
    parser.add_argument("--workers", type=int, default=DEFAULT_WORKERS)
    parser.add_argument("--device", default=DEFAULT_DEVICE)
    parser.add_argument("--exist-ok", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--workspace-root", type=Path, default=default_workspace_root())
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    paths = require_project(args.workspace_root, args.project)
    counts = validate_dataset(paths)
    weights = resolve_weights(paths, args.train_run, args.weights)
    configure_container_runtime(paths.workspace)

    from ultralytics import YOLO

    run_name = args.train_run or weights.stem
    validate_component(run_name, "validation run name")
    print("Dataset: " + ", ".join(f"{split}={count}" for split, count in counts.items()))
    model = YOLO(str(weights))
    kwargs = {
        "data": str(paths.data_yaml),
        "split": "val",
        "imgsz": args.imgsz,
        "batch": args.batch,
        "workers": args.workers,
        "project": str(paths.runs / "eval"),
        "name": run_name,
        "exist_ok": args.exist_ok,
    }
    if args.device:
        kwargs["device"] = args.device
    metrics = model.val(**kwargs)
    save_dir = getattr(metrics, "save_dir", None)
    if save_dir:
        print(f"Validation artifacts saved to {save_dir}")


if __name__ == "__main__":
    main()
