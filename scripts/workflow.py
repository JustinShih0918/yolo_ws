"""Shared project layout, dataset metadata, and container runtime helpers."""

from __future__ import annotations

import argparse
import ast
import json
import os
import re
import shlex
import shutil
import time
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable


IMAGE_EXTENSIONS = {".bmp", ".jpeg", ".jpg", ".png", ".tif", ".tiff", ".webp"}
PROJECT_COMPONENT_PATTERN = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*$")
DATA_FOLDERS = ("raw", "crop", "crop_enhance", "labels")
SPLITS = ("train", "val", "test")
RUN_FOLDERS = ("train", "test", "eval", "benchmark")


@dataclass(frozen=True)
class ProjectPaths:
    workspace: Path
    name: str
    data: Path
    raw: Path
    crop: Path
    crop_enhance: Path
    labels: Path
    bbox: Path
    dataset: Path
    data_yaml: Path
    manifest: Path
    runs: Path

    def image_folder(self, folder_name: str) -> Path:
        validate_component(folder_name, "image folder")
        candidate = (self.data / folder_name).resolve()
        try:
            candidate.relative_to(self.data.resolve())
        except ValueError as error:
            raise ValueError(f"Image folder must stay inside {self.data}: {candidate}") from error
        if candidate in {self.labels.resolve(), self.dataset.resolve(), self.bbox.resolve()}:
            raise ValueError(f"Not an image-source folder: {folder_name}")
        return candidate


def default_workspace_root() -> Path:
    return Path(__file__).resolve().parents[1]


def validate_component(value: str, description: str = "name") -> str:
    if not PROJECT_COMPONENT_PATTERN.fullmatch(value):
        raise ValueError(
            f"Invalid {description} {value!r}; use letters, numbers, '.', '_' or '-', "
            "and start with a letter or number"
        )
    if value in {".", ".."}:
        raise ValueError(f"Invalid {description}: {value!r}")
    return value


def project_paths(workspace_root: Path, project: str) -> ProjectPaths:
    workspace = workspace_root.resolve()
    name = validate_component(project, "project name")
    data = (workspace / "data" / name).resolve()
    runs = (workspace / "runs" / name).resolve()
    return ProjectPaths(
        workspace=workspace,
        name=name,
        data=data,
        raw=data / "raw",
        crop=data / "crop",
        crop_enhance=data / "crop_enhance",
        labels=data / "labels",
        bbox=data / "bbox",
        dataset=data / "dataset",
        data_yaml=data / "dataset" / "data.yaml",
        manifest=data / "dataset" / "manifest.json",
        runs=runs,
    )


def require_project(workspace_root: Path, project: str) -> ProjectPaths:
    paths = project_paths(workspace_root, project)
    required = [paths.data, paths.raw, paths.crop, paths.crop_enhance, paths.labels, paths.dataset]
    missing = [path for path in required if not path.is_dir()]
    if missing:
        formatted = ", ".join(str(path) for path in missing)
        raise FileNotFoundError(
            f"Project {project!r} is not initialized; missing: {formatted}. "
            f"Run: python3 scripts/init_project.py {project}"
        )
    if not paths.data_yaml.is_file():
        raise FileNotFoundError(f"Project metadata is missing: {paths.data_yaml}")
    return paths


def build_data_yaml(project: str, names: list[str]) -> str:
    dataset_root = f"/workspace/data/{project}/dataset"
    lines = [
        "# YOLO dataset metadata for this project.",
        "# Class names are user-managed; split paths are managed by the workflow scripts.",
        f"path: {dataset_root}",
        "train: train/images",
        "val: val/images",
        "test: test/images",
        f"nc: {len(names)}",
        "names:",
    ]
    lines.extend(f"  {index}: {json.dumps(name, ensure_ascii=False)}" for index, name in enumerate(names))
    lines.append("")
    return "\n".join(lines)


def write_data_yaml(path: Path, project: str, names: list[str]) -> None:
    if not names or any(not name.strip() for name in names):
        raise ValueError("At least one non-empty class name is required")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(build_data_yaml(project, names), encoding="utf-8")


def parse_names(data_yaml: Path) -> list[str]:
    if not data_yaml.is_file():
        raise FileNotFoundError(f"Dataset metadata does not exist: {data_yaml}")

    lines = data_yaml.read_text(encoding="utf-8").splitlines()
    for index, raw_line in enumerate(lines):
        line = raw_line.strip()
        if not line.startswith("names:"):
            continue
        inline = line.split(":", 1)[1].strip()
        if inline:
            value = ast.literal_eval(inline)
            if isinstance(value, dict):
                return [str(value[key]) for key in sorted(value)]
            return [str(item) for item in value]

        names_by_index: dict[int, str] = {}
        for child in lines[index + 1 :]:
            if not child.strip():
                continue
            if not child.startswith((" ", "\t")):
                break
            text = child.strip()
            if ":" not in text:
                continue
            key, value = text.split(":", 1)
            if key.strip().isdigit():
                cleaned = value.strip()
                if cleaned.startswith(("'", '"')):
                    cleaned = str(ast.literal_eval(cleaned))
                names_by_index[int(key.strip())] = cleaned
        if names_by_index:
            expected = list(range(len(names_by_index)))
            if sorted(names_by_index) != expected:
                raise ValueError(f"Class ids in {data_yaml} must be contiguous from zero")
            return [names_by_index[key] for key in expected]
    raise ValueError(f"No class names found in {data_yaml}")


def collect_files(directory: Path, extensions: Iterable[str]) -> list[Path]:
    allowed = {extension.lower() for extension in extensions}
    if not directory.is_dir():
        return []
    return sorted(path for path in directory.iterdir() if path.is_file() and path.suffix.lower() in allowed)


def index_by_stem(directory: Path, extensions: Iterable[str]) -> dict[str, Path]:
    index: dict[str, Path] = {}
    duplicates: list[str] = []
    for path in collect_files(directory, extensions):
        if path.stem in index:
            duplicates.append(path.stem)
        index[path.stem] = path
    if duplicates:
        examples = ", ".join(sorted(set(duplicates))[:10])
        raise ValueError(f"Duplicate filename stems in {directory}: {examples}")
    return index


def directory_has_files(directory: Path) -> bool:
    return directory.is_dir() and any(path.is_file() for path in directory.rglob("*"))


def create_staging_directory(parent: Path, prefix: str) -> Path:
    """Create a writable, uniquely named staging directory under ``parent``."""
    parent.mkdir(parents=True, exist_ok=True)
    stage = parent / f".{prefix}-{uuid.uuid4().hex}"
    stage.mkdir()
    return stage


def _rename_with_retry(source: Path, target: Path) -> None:
    """Handle short-lived Windows file-indexer locks during directory swaps."""
    for attempt in range(10):
        try:
            source.rename(target)
            return
        except PermissionError:
            if attempt == 9:
                raise
            time.sleep(0.05 * (attempt + 1))


def validate_dataset(paths: ProjectPaths, require_all_splits: bool = True) -> dict[str, int]:
    """Validate paired YOLO files and return image counts by split."""
    counts: dict[str, int] = {}
    for split in SPLITS:
        images_dir = paths.dataset / split / "images"
        labels_dir = paths.dataset / split / "labels"
        images = index_by_stem(images_dir, IMAGE_EXTENSIONS)
        labels = index_by_stem(labels_dir, {".txt"})
        missing = sorted(images.keys() - labels.keys())
        orphaned = sorted(labels.keys() - images.keys())
        if missing or orphaned:
            raise ValueError(
                f"Unpaired dataset files in {paths.name}/{split}: "
                f"{len(missing)} missing labels, {len(orphaned)} orphan labels"
            )
        if require_all_splits and not images:
            raise ValueError(f"Dataset split is empty: {images_dir}")
        counts[split] = len(images)
    parse_names(paths.data_yaml)
    return counts


def install_directories(replacements: dict[Path, Path]) -> None:
    """Atomically install staged sibling directories, rolling back as a group."""
    backups: dict[Path, Path] = {}
    installed: list[Path] = []
    try:
        for target, stage in replacements.items():
            if not stage.is_dir():
                raise FileNotFoundError(f"Staged directory does not exist: {stage}")
            target.parent.mkdir(parents=True, exist_ok=True)
            if target.exists():
                backup = target.parent / f".{target.name}.backup-{uuid.uuid4().hex}"
                _rename_with_retry(target, backup)
                backups[target] = backup
            _rename_with_retry(stage, target)
            installed.append(target)
    except Exception:
        for target in reversed(installed):
            if target.exists():
                shutil.rmtree(target)
        for target, backup in backups.items():
            if backup.exists():
                _rename_with_retry(backup, target)
        raise
    else:
        for backup in backups.values():
            if backup.exists():
                shutil.rmtree(backup)


def resolve_weights(paths: ProjectPaths, train_run: str | None, explicit_weights: Path | None) -> Path:
    if explicit_weights is not None:
        weights = explicit_weights if explicit_weights.is_absolute() else paths.workspace / explicit_weights
        weights = weights.resolve()
    else:
        if not train_run:
            raise ValueError("--train-run is required unless --weights is supplied")
        validate_component(train_run, "training run name")
        weights = (paths.runs / "train" / train_run / "weights" / "best.pt").resolve()
    if not weights.is_file():
        raise FileNotFoundError(f"Model weights do not exist: {weights}")
    return weights


def _existing_system_ca_bundle() -> Path | None:
    for candidate in (
        Path("/etc/ssl/certs/ca-certificates.crt"),
        Path("/etc/pki/tls/certs/ca-bundle.crt"),
        Path("/etc/ssl/cert.pem"),
    ):
        if candidate.exists():
            return candidate
    return None


def configure_container_runtime(workspace_root: Path) -> dict[str, str]:
    workspace = workspace_root.resolve()
    config_dir = workspace / ".config" / "Ultralytics"
    config_dir.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("YOLO_CONFIG_DIR", str(config_dir))

    custom_cert_files = sorted(
        path
        for directory in (workspace / "docker" / "certs", workspace / "certs")
        if directory.exists()
        for path in directory.glob("*.crt")
        if path.is_file()
    )
    merged_bundle = workspace / ".certs" / "ca-certificates.crt"
    system_bundle = _existing_system_ca_bundle()
    wrote_bundle = False
    if system_bundle is not None or custom_cert_files:
        merged_bundle.parent.mkdir(parents=True, exist_ok=True)
    if system_bundle is not None:
        shutil.copyfile(system_bundle, merged_bundle)
        wrote_bundle = True
    if custom_cert_files:
        with merged_bundle.open("ab" if wrote_bundle else "wb") as output:
            for cert_path in custom_cert_files:
                if wrote_bundle:
                    output.write(b"\n")
                content = cert_path.read_bytes()
                output.write(content)
                if not content.endswith(b"\n"):
                    output.write(b"\n")
                wrote_bundle = True
    if wrote_bundle:
        bundle = str(merged_bundle)
        for key in ("SSL_CERT_FILE", "REQUESTS_CA_BUNDLE", "CURL_CA_BUNDLE", "NODE_EXTRA_CA_CERTS"):
            os.environ[key] = bundle
        os.environ.setdefault("CLAUDE_CODE_CERT_STORE", "bundled,system")

    return {
        "YOLO_CONFIG_DIR": os.environ["YOLO_CONFIG_DIR"],
        "SSL_CERT_FILE": os.environ.get("SSL_CERT_FILE", ""),
        "REQUESTS_CA_BUNDLE": os.environ.get("REQUESTS_CA_BUNDLE", ""),
        "CURL_CA_BUNDLE": os.environ.get("CURL_CA_BUNDLE", ""),
        "NODE_EXTRA_CA_CERTS": os.environ.get("NODE_EXTRA_CA_CERTS", ""),
        "CLAUDE_CODE_CERT_STORE": os.environ.get("CLAUDE_CODE_CERT_STORE", ""),
        "CUSTOM_CA_COUNT": str(len(custom_cert_files)),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Print workspace container environment exports.")
    parser.add_argument("--workspace-root", type=Path, default=default_workspace_root())
    parser.add_argument("--print-shell-env", action="store_true")
    args = parser.parse_args()
    if not args.print_shell_env:
        parser.error("--print-shell-env is required when running this internal helper")
    runtime = configure_container_runtime(args.workspace_root)
    for key, value in runtime.items():
        if key != "CUSTOM_CA_COUNT" and value:
            print(f"export {key}={shlex.quote(value)}")


if __name__ == "__main__":
    main()
