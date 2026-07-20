"""Shared dataset layout helpers for the dataset and training commands."""

from __future__ import annotations

import ast
from dataclasses import dataclass
from pathlib import Path


IMAGE_EXTENSIONS = {".bmp", ".jpeg", ".jpg", ".png", ".tif", ".tiff", ".webp"}


@dataclass
class SplitLayout:
    name: str
    images_dir: Path
    labels_dir: Path
    image_count: int
    label_count: int
    missing_labels: list[str]
    missing_images: list[str]


@dataclass
class DatasetLayout:
    names: list[str]
    train: SplitLayout
    val: SplitLayout
    test: SplitLayout


def parse_names_from_metadata(metadata_path: Path) -> list[str]:
    if not metadata_path.exists():
        return []

    lines = metadata_path.read_text(encoding="utf-8").splitlines()
    for index, raw_line in enumerate(lines):
        line = raw_line.strip()
        if not line.startswith("names:"):
            continue

        inline_value = line.split(":", 1)[1].strip()
        if inline_value:
            return list(ast.literal_eval(inline_value))

        names_by_index: dict[int, str] = {}
        for child_raw_line in lines[index + 1 :]:
            if not child_raw_line.strip():
                continue
            if not child_raw_line.startswith((" ", "\t")):
                break

            child_line = child_raw_line.strip()
            if ":" not in child_line:
                continue

            key_text, value_text = child_line.split(":", 1)
            key_text = key_text.strip()
            value_text = value_text.strip()
            if not key_text.isdigit():
                continue

            names_by_index[int(key_text)] = value_text.strip("'\"")

        if names_by_index:
            return [names_by_index[index] for index in sorted(names_by_index)]

    return []


def collect_files(directory: Path, extensions: set[str]) -> list[Path]:
    if not directory.exists():
        return []
    return sorted(path for path in directory.iterdir() if path.is_file() and path.suffix.lower() in extensions)


def resolve_first_existing(candidates: list[Path], split_name: str) -> Path:
    for candidate in candidates:
        if candidate.exists():
            return candidate
    candidate_list = ", ".join(str(path) for path in candidates)
    raise FileNotFoundError(f"Could not find {split_name} images directory. Checked: {candidate_list}")


def resolve_split_layout(data_root: Path, split_name: str, image_candidates: list[Path]) -> SplitLayout:
    images_dir = resolve_first_existing(image_candidates, split_name)
    labels_dir = images_dir.parent / "labels"

    images = collect_files(images_dir, IMAGE_EXTENSIONS)
    labels = collect_files(labels_dir, {".txt"})

    image_stems = {path.stem for path in images}
    label_stems = {path.stem for path in labels}

    return SplitLayout(
        name=split_name,
        images_dir=images_dir,
        labels_dir=labels_dir,
        image_count=len(images),
        label_count=len(labels),
        missing_labels=sorted(image_stems - label_stems),
        missing_images=sorted(label_stems - image_stems),
    )


def load_dataset_layout(workspace_root: Path, data_root: Path) -> DatasetLayout:
    name_candidates = [
        data_root / "data.yaml",
        data_root / "train" / "data.yaml",
        data_root / "val" / "data.yaml",
        data_root / "valid" / "data.yaml",
    ]

    names: list[str] = []
    for candidate in name_candidates:
        names = parse_names_from_metadata(candidate)
        if names:
            break
    if not names:
        names = ["class_0"]

    train = resolve_split_layout(
        data_root,
        "train",
        [
            data_root / "train" / "images",
            data_root / "train" / "train" / "images",
            data_root / "dataset" / "train" / "images",
        ],
    )
    val = resolve_split_layout(
        data_root,
        "val",
        [
            data_root / "val" / "images",
            data_root / "valid" / "images",
            data_root / "val" / "valid" / "images",
            data_root / "val" / "train" / "images",
            data_root / "dataset" / "val" / "images",
        ],
    )
    test = resolve_split_layout(
        data_root,
        "test",
        [
            data_root / "test" / "images",
            data_root / "val" / "test" / "images",
            data_root / "dataset" / "test" / "images",
        ],
    )

    return DatasetLayout(names=names, train=train, val=val, test=test)


def resolve_data_root(workspace_root: Path, data_root: Path, dataset: str | None = None) -> Path:
    """Resolve the dataset root, optionally nested under a project-name folder.

    With ``dataset`` set the layout is ``<data_root>/<dataset>/{train,val,test}``,
    otherwise the legacy flat ``<data_root>/{train,val,test}`` layout is used.
    """
    base = data_root if data_root.is_absolute() else workspace_root / data_root
    if dataset:
        base = base / dataset
    return base.resolve()


def resolve_dataset_yaml_path(
    workspace_root: Path,
    data_root: Path,
    explicit_path: Path | None = None,
    dataset: str | None = None,
) -> Path:
    """Resolve where the generated ``dataset.yaml`` lives.

    An explicit path always wins. Otherwise the config is kept inside the project
    folder (``<data_root>/dataset.yaml``) when a ``dataset`` is given, and at the
    workspace root for the legacy flat layout.
    """
    if explicit_path is not None:
        return explicit_path if explicit_path.is_absolute() else (workspace_root / explicit_path).resolve()
    if dataset:
        return (data_root / "dataset.yaml").resolve()
    return (workspace_root / "dataset.yaml").resolve()


def resolve_eval_output_dir(
    workspace_root: Path,
    weights: str | Path,
    split: str,
    project: str | Path | None = None,
    name: str | None = None,
) -> tuple[Path, str]:
    """Decide where val/test artifacts go, defaulting next to the model's run.

    Weights at ``runs/train/<run>/weights/best.pt`` produce output under
    ``runs/train/<run>/<split>`` so results stay with the project that trained
    them, instead of the generic ``runs/detect/val`` / ``val2`` folders.
    """
    if project is not None:
        project_dir = Path(project)
        if not project_dir.is_absolute():
            project_dir = workspace_root / project_dir
    else:
        weights_path = Path(weights)
        if not weights_path.is_absolute():
            weights_path = workspace_root / weights_path
        weights_path = weights_path.resolve()
        if weights_path.parent.name == "weights":
            project_dir = weights_path.parent.parent
        else:
            project_dir = workspace_root / "runs" / split
    return project_dir.resolve(), (name or split)


def relative_to_workspace(workspace_root: Path, target: Path) -> str:
    return target.resolve().relative_to(workspace_root.resolve()).as_posix()


def write_dataset_yaml(workspace_root: Path, layout: DatasetLayout, output_path: Path) -> None:
    lines = [
        "# Auto-generated for Ultralytics YOLO training in this workspace.",
        "# Preferred layout is data/<project>/{train,val,test}/{images,labels}",
        "# (the legacy flat data/{train,val,test} layout is still supported).",
        "path: .",
        f"train: {relative_to_workspace(workspace_root, layout.train.images_dir)}",
        f"val: {relative_to_workspace(workspace_root, layout.val.images_dir)}",
        f"test: {relative_to_workspace(workspace_root, layout.test.images_dir)}",
        f"nc: {len(layout.names)}",
        "names:",
    ]

    for index, name in enumerate(layout.names):
        lines.append(f"  {index}: {name}")
    lines.append("")

    output_path.write_text("\n".join(lines), encoding="utf-8")


def summarize_layout(layout: DatasetLayout) -> list[str]:
    lines: list[str] = []
    for split in (layout.train, layout.val, layout.test):
        lines.append(f"{split.name}: {split.image_count} images, {split.label_count} labels")
        if split.missing_labels:
            lines.append(f"WARNING {split.name}: {len(split.missing_labels)} images have no label file")
        if split.missing_images:
            lines.append(f"WARNING {split.name}: {len(split.missing_images)} labels have no image file")
    return lines
