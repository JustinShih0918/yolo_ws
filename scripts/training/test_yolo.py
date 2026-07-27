"""Test one project's trained model on its own or other project data."""

from __future__ import annotations

import argparse
import json
import shutil
import sys
import tempfile
from pathlib import Path

_SCRIPTS_DIR = Path(__file__).resolve().parents[1]
if str(_SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPTS_DIR))

from workflow import (  # noqa: E402
    IMAGE_EXTENSIONS,
    configure_container_runtime,
    default_workspace_root,
    index_by_stem,
    parse_names,
    require_project,
    resolve_weights,
    validate_component,
    validate_dataset,
)


DEFAULT_IMAGE_TYPE = "crop"
DEFAULT_IMAGE_SIZE = 192
DEFAULT_BATCH_SIZE = 16
DEFAULT_WORKERS = 0
DEFAULT_DEVICE = None


def _write_eval_yaml(path: Path, root: Path, names: list[str]) -> None:
    lines = [
        f"path: {root.as_posix()}",
        "train: images",
        "val: images",
        "test: images",
        f"nc: {len(names)}",
        "names:",
    ]
    lines.extend(f"  {index}: {json.dumps(name, ensure_ascii=False)}" for index, name in enumerate(names))
    lines.append("")
    path.write_text("\n".join(lines), encoding="utf-8")


def stage_cross_project_data(
    workspace_root: Path,
    model_project: str,
    target_projects: list[str],
    image_type: str,
    staging_root: Path,
) -> tuple[Path, int]:
    model_paths = require_project(workspace_root, model_project)
    model_names = parse_names(model_paths.data_yaml)
    images_dir = staging_root / "images"
    labels_dir = staging_root / "labels"
    images_dir.mkdir(parents=True)
    labels_dir.mkdir(parents=True)
    total = 0

    for target in target_projects:
        target_paths = require_project(workspace_root, target)
        target_names = parse_names(target_paths.data_yaml)
        if target_names != model_names:
            raise ValueError(f"Class names differ for target {target}: {target_names}; model project uses {model_names}")
        images = index_by_stem(target_paths.image_folder(image_type), IMAGE_EXTENSIONS)
        labels = index_by_stem(target_paths.labels, {".txt"})
        missing = sorted(images.keys() - labels.keys())
        orphaned = sorted(labels.keys() - images.keys())
        if missing or orphaned:
            raise ValueError(
                f"Unpaired cross-test files for {target}/{image_type}: "
                f"{len(missing)} missing labels, {len(orphaned)} orphan labels"
            )
        if not images:
            raise ValueError(f"No cross-test images found in {target_paths.image_folder(image_type)}")
        for stem, image in images.items():
            prefix = f"{target}__{stem}"
            shutil.copy2(image, images_dir / f"{prefix}{image.suffix.lower()}")
            shutil.copy2(labels[stem], labels_dir / f"{prefix}.txt")
            total += 1

    yaml_path = staging_root / "data.yaml"
    _write_eval_yaml(yaml_path, staging_root, model_names)
    return yaml_path, total


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("project", help="Project that owns the trained model.")
    parser.add_argument("--train-run", default=None)
    parser.add_argument("--weights", type=Path, default=None)
    parser.add_argument("--target-project", action="append", default=[], help="Repeat to combine target projects.")
    parser.add_argument("--image-type", default=DEFAULT_IMAGE_TYPE)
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
    weights = resolve_weights(paths, args.train_run, args.weights)
    configure_container_runtime(paths.workspace)
    run_name = args.train_run or weights.stem
    validate_component(run_name, "test run name")

    targets = args.target_project
    if len(set(targets)) != len(targets):
        raise ValueError("Cross-test target projects must be unique")
    for target in targets:
        validate_component(target, "target project name")

    from ultralytics import YOLO

    model = YOLO(str(weights))
    common_kwargs = {
        "split": "test",
        "imgsz": args.imgsz,
        "batch": args.batch,
        "workers": args.workers,
        "name": run_name,
        "exist_ok": args.exist_ok,
    }
    if args.device:
        common_kwargs["device"] = args.device

    if not targets:
        counts = validate_dataset(paths)
        print(f"Own test set: {counts['test']} image(s)")
        common_kwargs["data"] = str(paths.data_yaml)
        common_kwargs["project"] = str(paths.runs / "test" / "self")
        metrics = model.val(**common_kwargs)
    else:
        target_key = "__".join(targets)
        with tempfile.TemporaryDirectory(prefix="yolo-cross-test-") as temporary:
            yaml_path, count = stage_cross_project_data(
                paths.workspace,
                paths.name,
                targets,
                args.image_type,
                Path(temporary),
            )
            print(f"Cross test: {count} {args.image_type} image(s) from {target_key}")
            common_kwargs["data"] = str(yaml_path)
            common_kwargs["project"] = str(paths.runs / "test" / target_key)
            metrics = model.val(**common_kwargs)

    save_dir = getattr(metrics, "save_dir", None)
    if save_dir:
        print(f"Test artifacts saved to {save_dir}")


if __name__ == "__main__":
    main()
