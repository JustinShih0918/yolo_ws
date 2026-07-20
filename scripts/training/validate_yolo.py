"""Evaluate a trained YOLO detector on the configured validation split."""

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
    resolve_eval_output_dir,
    summarize_layout,
    write_dataset_yaml,
)
from runtime.container_runtime import configure_container_runtime  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run YOLO validation on the configured validation split.")
    parser.add_argument("--workspace-root", type=Path, default=Path(__file__).resolve().parents[2])
    parser.add_argument("--data-root", type=Path, default=Path("data"))
    parser.add_argument("--dataset", default=None, help="Project-name folder under data-root (data/<dataset>/...).")
    parser.add_argument("--data", type=Path, default=None, help="dataset.yaml to write/use (defaults per dataset).")
    parser.add_argument("--weights", required=True)
    parser.add_argument("--imgsz", type=int, default=192)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--device", default=None)
    parser.add_argument("--project", default=None, help="Output dir root (default: the model's own run folder).")
    parser.add_argument("--name", default=None, help="Output subfolder name (default: 'val').")
    parser.add_argument("--exist-ok", action=argparse.BooleanOptionalAction, default=True,
                        help="Overwrite the output folder instead of creating val2, val3, ...")
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    workspace_root = args.workspace_root.resolve()
    data_root = resolve_data_root(workspace_root, args.data_root, args.dataset)
    data_path = resolve_dataset_yaml_path(workspace_root, data_root, args.data, args.dataset)
    configure_container_runtime(workspace_root)

    from ultralytics import YOLO

    layout = load_dataset_layout(workspace_root=workspace_root, data_root=data_root)
    write_dataset_yaml(workspace_root=workspace_root, layout=layout, output_path=data_path)
    for line in summarize_layout(layout):
        print(line)

    output_project, output_name = resolve_eval_output_dir(
        workspace_root, args.weights, "val", args.project, args.name
    )

    model = YOLO(args.weights)
    val_kwargs = {
        "data": str(data_path),
        "split": "val",
        "imgsz": args.imgsz,
        "batch": args.batch,
        "workers": args.workers,
        "project": str(output_project),
        "name": output_name,
        "exist_ok": args.exist_ok,
    }
    if args.device:
        val_kwargs["device"] = args.device

    metrics = model.val(**val_kwargs)
    save_dir = getattr(metrics, "save_dir", None)
    if save_dir:
        print(f"Validation artifacts saved to {save_dir}")


if __name__ == "__main__":
    main()
