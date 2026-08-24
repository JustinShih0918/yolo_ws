"""Analyze CV and YOLO box differences for one experiment directory."""

from __future__ import annotations

import argparse
import csv
import json
import shutil
import sys
from pathlib import Path
from typing import Mapping, Sequence

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402

_SCRIPTS_DIR = Path(__file__).resolve().parents[1]
if str(_SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPTS_DIR))

from workflow import create_staging_directory, install_directories  # noqa: E402

from box_comparison import (  # noqa: E402
    DEFAULT_ANALYSIS_OUTPUT_NAME,
    METRIC_FIELDS,
    metric_row,
    resolve_experiment_inputs,
    summarize_metric_rows,
    validate_output_directory,
)


# User-adjustable plot defaults. CLI flags may override output location.
PLOT_DPI = 150
HISTOGRAM_BINS = 20
SCATTER_ALPHA = 0.7


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("experiment_dir", type=Path)
    parser.add_argument(
        "--csv-path",
        type=Path,
        default=None,
        help="Detection CSV override. Default: <experiment-dir>/detect_results.csv.",
    )
    parser.add_argument(
        "--images-dir",
        type=Path,
        default=None,
        help="Recursive image search root. Default: <experiment-dir>.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help=f"Generated output override. Default: <experiment-dir>/{DEFAULT_ANALYSIS_OUTPUT_NAME}.",
    )
    return parser.parse_args()


def _detected_rows(rows: Sequence[Mapping[str, object]]) -> list[Mapping[str, object]]:
    return [row for row in rows if row["detected"] is True]


def _placeholder_figure(title: str) -> plt.Figure:
    figure, axis = plt.subplots(figsize=(8, 5))
    axis.axis("off")
    axis.text(
        0.5,
        0.5,
        "No detected boxes are available for this plot.",
        ha="center",
        va="center",
        fontsize=12,
    )
    figure.suptitle(title)
    return figure


def _save_figure(figure: plt.Figure, path: Path) -> None:
    figure.tight_layout()
    figure.savefig(path, dpi=PLOT_DPI, bbox_inches="tight")
    plt.close(figure)


def _plot_center_offsets(rows: Sequence[Mapping[str, object]], path: Path) -> None:
    detected = _detected_rows(rows)
    if not detected:
        _save_figure(_placeholder_figure("YOLO center offsets from CV center"), path)
        return
    delta_x = [float(row["center_delta_x"]) for row in detected]
    delta_y = [float(row["center_delta_y"]) for row in detected]
    limit = max(1.0, *(abs(value) for value in delta_x + delta_y)) * 1.1
    figure, axis = plt.subplots(figsize=(7, 7))
    scatter = axis.scatter(
        delta_x,
        delta_y,
        c=[float(row["confidence"]) for row in detected],
        cmap="viridis",
        alpha=SCATTER_ALPHA,
        edgecolors="none",
    )
    axis.axhline(0.0, color="black", linewidth=0.8)
    axis.axvline(0.0, color="black", linewidth=0.8)
    axis.set_xlim(-limit, limit)
    axis.set_ylim(-limit, limit)
    axis.set_aspect("equal", adjustable="box")
    axis.set_xlabel("Model center − CV center, x (px)")
    axis.set_ylabel("Model center − CV center, y (px)")
    axis.set_title("YOLO center offsets from CV center")
    figure.colorbar(scatter, ax=axis, label="Confidence")
    axis.grid(alpha=0.25)
    _save_figure(figure, path)


def _plot_metric_distributions(rows: Sequence[Mapping[str, object]], path: Path) -> None:
    detected = _detected_rows(rows)
    if not detected:
        _save_figure(_placeholder_figure("CV–YOLO metric distributions"), path)
        return
    fields = (
        ("center_distance", "Center distance (px)"),
        ("iou", "IoU"),
        ("width_delta", "Width delta (px)"),
        ("height_delta", "Height delta (px)"),
        ("area_ratio", "Model/CV area ratio"),
        ("normalized_region_difference", "Normalized region difference"),
    )
    figure, axes = plt.subplots(2, 3, figsize=(13, 7))
    for axis, (field, label) in zip(axes.flat, fields):
        axis.hist(
            [float(row[field]) for row in detected],
            bins=min(HISTOGRAM_BINS, max(1, len(detected))),
            color="#7b2cbf",
            alpha=0.85,
        )
        axis.set_title(label)
        axis.set_ylabel("Images")
        axis.grid(axis="y", alpha=0.2)
    figure.suptitle("CV–YOLO metric distributions")
    _save_figure(figure, path)


def _plot_confidence_vs_error(rows: Sequence[Mapping[str, object]], path: Path) -> None:
    detected = _detected_rows(rows)
    if not detected:
        _save_figure(_placeholder_figure("Confidence versus box agreement"), path)
        return
    confidence = [float(row["confidence"]) for row in detected]
    figure, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    axes[0].scatter(
        confidence,
        [float(row["center_distance"]) for row in detected],
        color="#d000d0",
        alpha=SCATTER_ALPHA,
        edgecolors="none",
    )
    axes[0].set_ylabel("Center distance (px)")
    axes[1].scatter(
        confidence,
        [float(row["iou"]) for row in detected],
        color="#0077b6",
        alpha=SCATTER_ALPHA,
        edgecolors="none",
    )
    axes[1].set_ylabel("IoU")
    for axis in axes:
        axis.set_xlabel("Confidence")
        axis.grid(alpha=0.25)
    figure.suptitle("Confidence versus box agreement")
    _save_figure(figure, path)


def _write_metrics(path: Path, rows: Sequence[Mapping[str, object]]) -> None:
    with path.open("w", encoding="utf-8", newline="") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=METRIC_FIELDS)
        writer.writeheader()
        writer.writerows(rows)


def analyze_experiment(
    experiment_dir: Path,
    *,
    csv_path: Path | None = None,
    images_dir: Path | None = None,
    output_dir: Path | None = None,
) -> tuple[Path, dict[str, object]]:
    """Write metrics, aggregate statistics, and plots for one experiment."""
    experiment = experiment_dir.expanduser().resolve()
    requested_output = (
        output_dir.expanduser().resolve()
        if output_dir is not None
        else (experiment / DEFAULT_ANALYSIS_OUTPUT_NAME).resolve()
    )
    experiment, resolved_csv, resolved_images, matches = resolve_experiment_inputs(
        experiment,
        csv_path=csv_path,
        images_dir=images_dir,
        excluded_directories=(requested_output,),
    )
    output = validate_output_directory(
        requested_output,
        (experiment, resolved_csv, resolved_images),
    )
    rows = [metric_row(match, experiment) for match in matches]
    summary = summarize_metric_rows(
        rows,
        experiment_dir=experiment,
        csv_path=resolved_csv,
    )

    stage = create_staging_directory(output.parent, output.name)
    try:
        plots_dir = stage / "plots"
        plots_dir.mkdir()
        _write_metrics(stage / "metrics.csv", rows)
        (stage / "summary.json").write_text(
            json.dumps(summary, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        _plot_center_offsets(rows, plots_dir / "center_offsets.png")
        _plot_metric_distributions(rows, plots_dir / "metric_distributions.png")
        _plot_confidence_vs_error(rows, plots_dir / "confidence_vs_error.png")
        install_directories({output: stage})
    except Exception:
        shutil.rmtree(stage, ignore_errors=True)
        raise
    return output, summary


def main() -> None:
    args = parse_args()
    try:
        output, summary = analyze_experiment(
            args.experiment_dir,
            csv_path=args.csv_path,
            images_dir=args.images_dir,
            output_dir=args.output_dir,
        )
    except (OSError, ValueError) as error:
        raise SystemExit(f"error: {error}") from error
    print(
        f"Analyzed {summary['total_rows']} rows in {summary['experiment']} "
        f"({summary['detected_rows']} detected, {summary['missed_rows']} missed; "
        f"detection rate {summary['detection_rate']:.1%})."
    )
    print(f"Metrics, summary, and plots written to {output}")


if __name__ == "__main__":
    main()
