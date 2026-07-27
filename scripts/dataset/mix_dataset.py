"""Copy multiple initialized projects into one empty initialized project."""

from __future__ import annotations

import argparse
import random
import shutil
import sys
from pathlib import Path

_SCRIPTS_DIR = Path(__file__).resolve().parents[1]
if str(_SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPTS_DIR))

from workflow import (  # noqa: E402
    DATA_FOLDERS,
    IMAGE_EXTENSIONS,
    SPLITS,
    create_staging_directory,
    default_workspace_root,
    directory_has_files,
    index_by_stem,
    install_directories,
    parse_names,
    require_project,
)


DEFAULT_SEED = 42


def _folder_extensions(folder: str) -> set[str]:
    return {".txt"} if folder == "labels" else IMAGE_EXTENSIONS


def _source_ratios(sources: list[str], ratios: list[float] | None) -> list[float]:
    if ratios is None:
        return [1.0] * len(sources)
    if len(ratios) != len(sources):
        raise ValueError(
            f"Expected one ratio for each of the {len(sources)} source projects; "
            f"received {len(ratios)}"
        )
    for source, ratio in zip(sources, ratios):
        if not 0.0 <= ratio <= 1.0:
            raise ValueError(f"Ratio for {source} must be between 0.0 and 1.0; received {ratio}")
    return ratios


def _sample_stems(stems: set[str], ratio: float, seed: int, source: str) -> set[str]:
    ordered = sorted(stems)
    if ratio == 1.0:
        return set(ordered)
    random.Random(f"{seed}:{source}").shuffle(ordered)
    return set(ordered[: int(len(ordered) * ratio)])


def mix_projects(
    workspace_root: Path,
    destination: str,
    sources: list[str],
    execute: bool = False,
    ratios: list[float] | None = None,
    seed: int = DEFAULT_SEED,
) -> dict[str, int]:
    if len(sources) < 2:
        raise ValueError("At least two source projects are required")
    if len(set(sources)) != len(sources):
        raise ValueError("Source projects must be unique")
    if destination in sources:
        raise ValueError("Destination cannot also be a source project")
    source_ratios = _source_ratios(sources, ratios)

    destination_paths = require_project(workspace_root, destination)
    source_paths = [require_project(workspace_root, source) for source in sources]
    expected_names = parse_names(destination_paths.data_yaml)
    for source, paths in zip(sources, source_paths):
        source_names = parse_names(paths.data_yaml)
        if source_names != expected_names:
            raise ValueError(
                f"Class names differ for {source}: {source_names}; destination uses {expected_names}"
            )

    for folder in DATA_FOLDERS:
        destination_folder = getattr(destination_paths, folder)
        if directory_has_files(destination_folder):
            raise ValueError(f"Destination folder must be empty: {destination_folder}")
    for split in SPLITS:
        for child in ("images", "labels"):
            folder = destination_paths.dataset / split / child
            if directory_has_files(folder):
                raise ValueError(f"Destination dataset must be empty before mixing: {folder}")
    dataset_extras = [
        path
        for path in destination_paths.dataset.rglob("*")
        if path.is_file() and path.resolve() != destination_paths.data_yaml.resolve()
    ]
    if dataset_extras:
        raise ValueError(f"Destination dataset contains generated metadata: {dataset_extras[0]}")

    source_indexes: dict[str, dict[str, dict[str, Path]]] = {}
    selected_stems: dict[str, set[str]] = {}
    source_stem_counts: dict[str, int] = {}
    for source, paths, ratio in zip(sources, source_paths, source_ratios):
        indexes = {
            folder: index_by_stem(getattr(paths, folder), _folder_extensions(folder))
            for folder in DATA_FOLDERS
        }
        all_stems = set().union(*(index.keys() for index in indexes.values()))
        source_indexes[source] = indexes
        source_stem_counts[source] = len(all_stems)
        selected_stems[source] = _sample_stems(all_stems, ratio, seed, source)

    plans: dict[str, list[Path]] = {folder: [] for folder in DATA_FOLDERS}
    for folder in DATA_FOLDERS:
        claimed: dict[str, str] = {}
        for source in sources:
            source_index = source_indexes[source][folder]
            selected_index = {
                stem: path
                for stem, path in source_index.items()
                if stem in selected_stems[source]
            }
            collisions = sorted(set(selected_index) & set(claimed))
            if collisions:
                details = ", ".join(f"{stem} ({claimed[stem]}, {source})" for stem in collisions[:10])
                raise ValueError(f"Filename-stem collision in {folder}: {details}")
            for stem, path in selected_index.items():
                claimed[stem] = source
                plans[folder].append(path)

    counts = {folder: len(files) for folder, files in plans.items()}
    print(f"Destination: {destination}; sources: {', '.join(sources)}")
    for source, ratio in zip(sources, source_ratios):
        print(
            f"{source}: selected {len(selected_stems[source])}/{source_stem_counts[source]} "
            f"stem(s) at ratio {ratio:g}"
        )
    for folder in DATA_FOLDERS:
        print(f"{folder}: {counts[folder]} file(s)")
    print("Mode: execute" if execute else "Mode: dry run (pass --execute to copy)")
    if not execute:
        return counts

    stage_root = create_staging_directory(destination_paths.data, "mix-stage")
    replacements: dict[Path, Path] = {}
    try:
        for folder, files in plans.items():
            stage_folder = stage_root / folder
            stage_folder.mkdir()
            for source in files:
                shutil.copy2(source, stage_folder / source.name)
            replacements[getattr(destination_paths, folder)] = stage_folder
        install_directories(replacements)
    except Exception:
        shutil.rmtree(stage_root, ignore_errors=True)
        raise
    else:
        shutil.rmtree(stage_root, ignore_errors=True)
    print(f"Mixed source files written to {destination_paths.data}; run split_dataset.py next")
    return counts


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("destination")
    parser.add_argument("sources", nargs="+")
    parser.add_argument(
        "--ratios",
        nargs="+",
        type=float,
        metavar="RATIO",
        help="Fraction of each source to copy, in source order (default: copy all).",
    )
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--execute", action="store_true")
    parser.add_argument("--workspace-root", type=Path, default=default_workspace_root())
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    mix_projects(
        args.workspace_root,
        args.destination,
        args.sources,
        execute=args.execute,
        ratios=args.ratios,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
