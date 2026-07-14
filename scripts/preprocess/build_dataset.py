"""Assemble a train/val/test dataset from the preprocessed + empty-hole crops.

Two source groups are combined:

    occupied = data/processed/<project>/preprocessed/{raw,global_stretch}  (labeled hole)
    empty    = data/processed/<project>/empty/{raw,global_stretch}         (detected)

The split is done on image identity (filename), so a given crop lands in the
**same subset across the raw and global_stretch versions** -- the two versions
never disagree. Each group is split independently (stratified), so every subset
contains both occupied and empty crops. Empty crops stay identifiable by the
``empty`` tag already in their filename.

Layout written under ``data/processed/<project>/dataset/`` (flat pool per split)::

    dataset/
      raw/{train,val,test}/
      global_stretch/{train,val,test}/
      manifest.csv

Usage
-----
    python build_dataset.py <project> [--val-frac 0.2] [--test-frac 0.2] [--seed 42]
"""

from __future__ import annotations

import argparse
import csv
import random
import shutil
from pathlib import Path

from init_project import project_paths

VERSIONS = ("raw", "global_stretch")
SPLITS = ("train", "val", "test")

# group name -> subdirectory under data/processed/<project> holding the version folders.
GROUP_SOURCES = {
    "occupied": "preprocessed",
    "empty": "empty",
}

DEFAULT_VAL_FRAC = 0.2
DEFAULT_TEST_FRAC = 0.2
DEFAULT_SEED = 42


def paired_filenames(group_dir: Path) -> list[str]:
    """Filenames present in BOTH version folders of a group (sorted)."""
    raw_names = {p.name for p in (group_dir / "raw").glob("*.png")}
    stretch_names = {p.name for p in (group_dir / "global_stretch").glob("*.png")}
    missing = raw_names ^ stretch_names
    if missing:
        example = sorted(missing)[:3]
        print(f"[warn] {len(missing)} unpaired file(s) skipped in {group_dir}, e.g. {example}")
    return sorted(raw_names & stretch_names)


def assign_splits(
    names: list[str], val_frac: float, test_frac: float, rng: random.Random
) -> dict[str, list[str]]:
    """Deterministically partition names into train/val/test."""
    shuffled = list(names)
    rng.shuffle(shuffled)
    total = len(shuffled)
    n_test = int(total * test_frac)
    n_val = int(total * val_frac)
    n_train = total - n_val - n_test
    return {
        "train": shuffled[:n_train],
        "val": shuffled[n_train : n_train + n_val],
        "test": shuffled[n_train + n_val :],
    }


def reset_dataset_dirs(dataset_dir: Path) -> None:
    if dataset_dir.exists():
        shutil.rmtree(dataset_dir)
    for version in VERSIONS:
        for split in SPLITS:
            (dataset_dir / version / split).mkdir(parents=True, exist_ok=True)


def build_dataset(
    output_dir: Path, val_frac: float, test_frac: float, seed: int
) -> list[dict[str, str]]:
    dataset_dir = output_dir / "dataset"
    reset_dataset_dirs(dataset_dir)

    rng = random.Random(seed)
    manifest: list[dict[str, str]] = []

    for group, subdir in GROUP_SOURCES.items():
        group_dir = output_dir / subdir
        if not (group_dir / "raw").is_dir() or not (group_dir / "global_stretch").is_dir():
            step = "preprocess.py" if group == "occupied" else "detect_empty_holes.py"
            raise SystemExit(f"Missing {group} crops under {group_dir}. Run {step} first.")

        names = paired_filenames(group_dir)
        splits = assign_splits(names, val_frac, test_frac, rng)
        for split, files in splits.items():
            for fname in files:
                for version in VERSIONS:
                    shutil.copy2(
                        group_dir / version / fname,
                        dataset_dir / version / split / fname,
                    )
                manifest.append({"filename": fname, "group": group, "split": split})

    with (dataset_dir / "manifest.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=["filename", "group", "split"])
        writer.writeheader()
        writer.writerows(manifest)

    return manifest


def summarize(manifest: list[dict[str, str]]) -> None:
    print(f"{'split':<6} {'occupied':>9} {'empty':>7} {'total':>7}")
    for split in SPLITS:
        rows = [row for row in manifest if row["split"] == split]
        occ = sum(1 for row in rows if row["group"] == "occupied")
        emp = sum(1 for row in rows if row["group"] == "empty")
        print(f"{split:<6} {occ:>9} {emp:>7} {len(rows):>7}")
    print(f"{'TOTAL':<6} {'':>9} {'':>7} {len(manifest):>7}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument(
        "project",
        help="Project name. Reads data/processed/<project>/{preprocessed,empty}/ and writes data/processed/<project>/dataset/.",
    )
    parser.add_argument("--val-frac", type=float, default=DEFAULT_VAL_FRAC, help=f"Validation fraction. Default: {DEFAULT_VAL_FRAC}")
    parser.add_argument("--test-frac", type=float, default=DEFAULT_TEST_FRAC, help=f"Test fraction. Default: {DEFAULT_TEST_FRAC}")
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED, help=f"Shuffle seed. Default: {DEFAULT_SEED}")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.val_frac + args.test_frac >= 1.0:
        raise SystemExit("--val-frac + --test-frac must be < 1.0")

    _, output_dir = project_paths(args.project)
    if not output_dir.is_dir():
        raise SystemExit(f"Project output folder does not exist: {output_dir}")

    manifest = build_dataset(output_dir, args.val_frac, args.test_frac, args.seed)
    summarize(manifest)
    print(f"Dataset written to {output_dir / 'dataset'}")


if __name__ == "__main__":
    main()
