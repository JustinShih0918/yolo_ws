"""Train a standard Ultralytics YOLO detector."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

_SCRIPTS_DIR = Path(__file__).resolve().parents[1]
if str(_SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPTS_DIR))

from dataset.yolo_project import (  # noqa: E402
    load_dataset_layout,
    resolve_data_root,
    resolve_dataset_yaml_path,
    summarize_layout,
    write_dataset_yaml,
)
from runtime.container_runtime import configure_container_runtime  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train an Ultralytics YOLO model on the current dataset layout."
    )
    parser.add_argument(
        "--workspace-root",
        type=Path,
        default=Path(__file__).resolve().parents[2],
    )
    parser.add_argument("--data-root", type=Path, default=Path("data"))
    parser.add_argument(
        "--dataset",
        default=None,
        help="Project-name folder under data-root (data/<dataset>/...).",
    )
    parser.add_argument(
        "--data",
        type=Path,
        default=None,
        help="dataset.yaml to write/use (defaults per dataset).",
    )
    parser.add_argument("--model", default="yolo26n.pt")
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--imgsz", type=int, default=192)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--device", default=None)
    parser.add_argument("--project", default="runs/train")
    parser.add_argument("--name", default="experiment")
    parser.add_argument("--exist-ok", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    workspace_root = args.workspace_root.resolve()
    data_root = resolve_data_root(
        workspace_root,
        args.data_root,
        args.dataset,
    )
    data_path = resolve_dataset_yaml_path(
        workspace_root,
        data_root,
        args.data,
        args.dataset,
    )
    configure_container_runtime(workspace_root)

    from ultralytics import YOLO

    layout = load_dataset_layout(
        workspace_root=workspace_root,
        data_root=data_root,
    )
    write_dataset_yaml(
        workspace_root=workspace_root,
        layout=layout,
        output_path=data_path,
    )
    for line in summarize_layout(layout):
        print(line)

    model = YOLO(args.model)
    train_kwargs = {
        "data": str(data_path),
        "epochs": args.epochs,
        "imgsz": args.imgsz,
        "batch": args.batch,
        "workers": args.workers,
        "project": args.project,
        "name": args.name,
        "exist_ok": args.exist_ok,
    }
    if args.device:
        train_kwargs["device"] = args.device

    results = model.train(**train_kwargs)
    save_dir = getattr(results, "save_dir", None)
    if save_dir:
        print(f"Training artifacts saved to {save_dir}")


if __name__ == "__main__":
    main()
