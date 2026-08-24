"""Shared parsing, matching, geometry, and summary helpers for box analysis."""

from __future__ import annotations

import csv
import math
import re
import statistics
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Mapping, Sequence

import cv2
import numpy as np

_SCRIPTS_DIR = Path(__file__).resolve().parents[1]
if str(_SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPTS_DIR))

from workflow import IMAGE_EXTENSIONS  # noqa: E402


CROP_SIZE = 180
DEFAULT_CSV_NAME = "detect_results.csv"
DEFAULT_VISUAL_OUTPUT_NAME = "model_bbox_visuals"
DEFAULT_ANALYSIS_OUTPUT_NAME = "bbox_analysis"
GENERATED_DIRECTORY_NAMES = {
    DEFAULT_VISUAL_OUTPUT_NAME,
    DEFAULT_ANALYSIS_OUTPUT_NAME,
}

# Green CV-result overlay extraction defaults.
GREEN_MIN_VALUE = 90
GREEN_DOMINANCE = 60
GREEN_MIN_COMPONENT_AREA = 20
GREEN_EDGE_PROJECTION_RATIO = 0.5

CSV_FIELDS = (
    "pin_name",
    "detected",
    "confidence",
    "bbox_x1",
    "bbox_y1",
    "bbox_x2",
    "bbox_y2",
)

METRIC_FIELDS = (
    "pin_name",
    "image_path",
    "detected",
    "confidence",
    "input_center_x_global",
    "input_center_y_global",
    "crop_left_global",
    "crop_top_global",
    "cv_x1_global",
    "cv_y1_global",
    "cv_x2_global",
    "cv_y2_global",
    "cv_center_x_global",
    "cv_center_y_global",
    "cv_x1_local",
    "cv_y1_local",
    "cv_x2_local",
    "cv_y2_local",
    "model_x1_local",
    "model_y1_local",
    "model_x2_local",
    "model_y2_local",
    "left_edge_delta",
    "top_edge_delta",
    "right_edge_delta",
    "bottom_edge_delta",
    "center_delta_x",
    "center_delta_y",
    "abs_center_delta_x",
    "abs_center_delta_y",
    "center_distance",
    "cv_width",
    "cv_height",
    "model_width",
    "model_height",
    "width_delta",
    "height_delta",
    "cv_area",
    "model_area",
    "area_delta",
    "area_ratio",
    "intersection_area",
    "union_area",
    "iou",
    "symmetric_difference_area",
    "normalized_region_difference",
)

SUMMARY_FIELDS = (
    "confidence",
    "left_edge_delta",
    "top_edge_delta",
    "right_edge_delta",
    "bottom_edge_delta",
    "center_delta_x",
    "center_delta_y",
    "abs_center_delta_x",
    "abs_center_delta_y",
    "center_distance",
    "model_width",
    "model_height",
    "width_delta",
    "height_delta",
    "model_area",
    "area_delta",
    "area_ratio",
    "intersection_area",
    "union_area",
    "iou",
    "symmetric_difference_area",
    "normalized_region_difference",
)

FILENAME_PATTERN = re.compile(
    r"^.+_"
    r"cx(?P<cx>-?\d+)_"
    r"cy(?P<cy>-?\d+)_"
    r"w(?P<width>\d+(?:\.\d+)?)_"
    r"h(?P<height>\d+(?:\.\d+)?)_"
    r"needle\d+_"
    r"hole\d+$"
)


@dataclass(frozen=True)
class Box:
    """One continuous-coordinate xyxy box."""

    x1: float
    y1: float
    x2: float
    y2: float

    @property
    def width(self) -> float:
        return self.x2 - self.x1

    @property
    def height(self) -> float:
        return self.y2 - self.y1

    @property
    def area(self) -> float:
        return self.width * self.height

    @property
    def center_x(self) -> float:
        return (self.x1 + self.x2) / 2.0

    @property
    def center_y(self) -> float:
        return (self.y1 + self.y2) / 2.0

    def translated(self, dx: float, dy: float) -> Box:
        return Box(self.x1 + dx, self.y1 + dy, self.x2 + dx, self.y2 + dy)


@dataclass(frozen=True)
class FilenameMetadata:
    """Input-center metadata encoded in one experiment image stem."""

    center_x: int
    center_y: int
    width: float
    height: float

    @property
    def crop_left(self) -> int:
        return self.center_x - CROP_SIZE // 2

    @property
    def crop_top(self) -> int:
        return self.center_y - CROP_SIZE // 2


@dataclass(frozen=True)
class DetectionRecord:
    """Validated model output joined with filename-encoded CV geometry."""

    pin_name: str
    detected: bool
    confidence: float | None
    model_box_local: Box | None
    metadata: FilenameMetadata

    @property
    def model_box_global(self) -> Box | None:
        if self.model_box_local is None:
            return None
        return self.model_box_local.translated(
            self.metadata.crop_left,
            self.metadata.crop_top,
        )


@dataclass(frozen=True)
class MatchedDetection:
    """One CSV detection record and its unique source image."""

    record: DetectionRecord
    image_path: Path


def parse_filename_metadata(pin_name: str) -> FilenameMetadata:
    """Parse integer centers and decimal CV dimensions from an image stem."""
    if Path(pin_name).name != pin_name:
        raise ValueError(f"pin_name must be a filename stem, got {pin_name!r}")
    match = FILENAME_PATTERN.fullmatch(pin_name)
    if match is None:
        raise ValueError(
            "Filename does not match the expected "
            f"..._cx<int>_cy<int>_w<number>_h<number>_needle<int>_hole<int> format: {pin_name}"
        )
    width = float(match.group("width"))
    height = float(match.group("height"))
    if width <= 0.0 or height <= 0.0:
        raise ValueError(f"CV box dimensions must be positive in {pin_name}")
    return FilenameMetadata(
        center_x=int(match.group("cx")),
        center_y=int(match.group("cy")),
        width=width,
        height=height,
    )


def _parse_boolean(value: str | None, *, row_number: int) -> bool:
    normalized = "" if value is None else value.strip().lower()
    if normalized == "true":
        return True
    if normalized == "false":
        return False
    raise ValueError(
        f"CSV row {row_number}: detected must be True or False, got {value!r}"
    )


def _parse_optional_number(value: str | None, *, field: str, row_number: int) -> float | None:
    text = "" if value is None else value.strip()
    if not text:
        return None
    try:
        number = float(text)
    except ValueError as error:
        raise ValueError(
            f"CSV row {row_number}: {field} must be numeric, got {value!r}"
        ) from error
    if not math.isfinite(number):
        return None
    return number


def _require_number(value: str | None, *, field: str, row_number: int) -> float:
    number = _parse_optional_number(value, field=field, row_number=row_number)
    if number is None:
        raise ValueError(
            f"CSV row {row_number}: detected rows require a finite {field} value"
        )
    return number


def _parse_detection_row(row: Mapping[str, str], row_number: int) -> DetectionRecord:
    pin_name = (row.get("pin_name") or "").strip()
    if not pin_name:
        raise ValueError(f"CSV row {row_number}: pin_name cannot be empty")
    metadata = parse_filename_metadata(pin_name)
    detected = _parse_boolean(row.get("detected"), row_number=row_number)
    numeric_fields = ("confidence", "bbox_x1", "bbox_y1", "bbox_x2", "bbox_y2")

    if not detected:
        finite_values = {
            field: _parse_optional_number(row.get(field), field=field, row_number=row_number)
            for field in numeric_fields
        }
        unexpected = [field for field, value in finite_values.items() if value is not None]
        if unexpected:
            names = ", ".join(unexpected)
            raise ValueError(
                f"CSV row {row_number}: detected=False requires blank or NaN values for {names}"
            )
        return DetectionRecord(pin_name, False, None, None, metadata)

    confidence = _require_number(row.get("confidence"), field="confidence", row_number=row_number)
    if not 0.0 <= confidence <= 1.0:
        raise ValueError(f"CSV row {row_number}: confidence must be between 0 and 1")
    model_box = Box(
        _require_number(row.get("bbox_x1"), field="bbox_x1", row_number=row_number),
        _require_number(row.get("bbox_y1"), field="bbox_y1", row_number=row_number),
        _require_number(row.get("bbox_x2"), field="bbox_x2", row_number=row_number),
        _require_number(row.get("bbox_y2"), field="bbox_y2", row_number=row_number),
    )
    if model_box.width <= 0.0 or model_box.height <= 0.0:
        raise ValueError(f"CSV row {row_number}: detected bbox must satisfy x1 < x2 and y1 < y2")
    coordinates = (model_box.x1, model_box.y1, model_box.x2, model_box.y2)
    if any(value < 0.0 or value > CROP_SIZE for value in coordinates):
        raise ValueError(
            f"CSV row {row_number}: detected bbox coordinates must stay within [0, {CROP_SIZE}]"
        )
    return DetectionRecord(pin_name, True, confidence, model_box, metadata)


def read_detection_csv(csv_path: Path) -> list[DetectionRecord]:
    """Read and validate all model detections while preserving CSV order."""
    path = csv_path.expanduser().resolve()
    if not path.is_file():
        raise FileNotFoundError(f"Detection CSV does not exist: {path}")

    with path.open("r", encoding="utf-8-sig", newline="") as csv_file:
        reader = csv.DictReader(csv_file)
        header = tuple(reader.fieldnames or ())
        missing_fields = [field for field in CSV_FIELDS if field not in header]
        if missing_fields:
            raise ValueError(
                f"Detection CSV is missing required fields: {', '.join(missing_fields)}"
            )
        records = [
            _parse_detection_row(row, row_number)
            for row_number, row in enumerate(reader, start=2)
        ]

    if not records:
        raise ValueError(f"Detection CSV contains no data rows: {path}")
    duplicates = sorted(
        pin_name
        for pin_name in {record.pin_name for record in records}
        if sum(record.pin_name == pin_name for record in records) > 1
    )
    if duplicates:
        examples = ", ".join(duplicates[:10])
        raise ValueError(f"Detection CSV contains duplicate pin_name values: {examples}")
    return records


def _is_in_directory(path: Path, directory: Path) -> bool:
    try:
        path.relative_to(directory)
    except ValueError:
        return False
    return True


def index_source_images(
    images_dir: Path,
    *,
    excluded_directories: Iterable[Path] = (),
) -> dict[str, Path]:
    """Index experiment images recursively, rejecting ambiguous duplicate stems."""
    root = images_dir.expanduser().resolve()
    if not root.is_dir():
        raise NotADirectoryError(f"Image directory does not exist: {root}")
    excluded = [directory.expanduser().resolve() for directory in excluded_directories]
    image_index: dict[str, Path] = {}
    duplicate_paths: dict[str, list[Path]] = {}

    for path in sorted(root.rglob("*")):
        if not path.is_file() or path.suffix.lower() not in IMAGE_EXTENSIONS:
            continue
        resolved = path.resolve()
        try:
            relative = resolved.relative_to(root)
        except ValueError:
            continue
        if any(part in GENERATED_DIRECTORY_NAMES for part in relative.parts[:-1]):
            continue
        if any(_is_in_directory(resolved, directory) for directory in excluded):
            continue
        if path.stem in image_index:
            duplicate_paths.setdefault(path.stem, [image_index[path.stem]]).append(resolved)
            continue
        image_index[path.stem] = resolved

    if duplicate_paths:
        details = "; ".join(
            f"{stem}: {', '.join(str(path) for path in paths)}"
            for stem, paths in sorted(duplicate_paths.items())[:5]
        )
        raise ValueError(f"Duplicate source image stems found: {details}")
    if not image_index:
        raise ValueError(f"No source images found under {root}")
    return image_index


def match_detection_images(
    records: Sequence[DetectionRecord],
    images_dir: Path,
    *,
    excluded_directories: Iterable[Path] = (),
) -> list[MatchedDetection]:
    """Match every detection to exactly one source image by filename stem."""
    image_index = index_source_images(
        images_dir,
        excluded_directories=excluded_directories,
    )
    missing = [record.pin_name for record in records if record.pin_name not in image_index]
    if missing:
        examples = ", ".join(missing[:10])
        raise FileNotFoundError(
            f"No source image matched {len(missing)} CSV row(s); examples: {examples}"
        )
    return [MatchedDetection(record, image_index[record.pin_name]) for record in records]


def resolve_experiment_inputs(
    experiment_dir: Path,
    *,
    csv_path: Path | None = None,
    images_dir: Path | None = None,
    excluded_directories: Iterable[Path] = (),
) -> tuple[Path, Path, Path, list[MatchedDetection]]:
    """Resolve conventional experiment inputs and return validated matches."""
    experiment = experiment_dir.expanduser().resolve()
    if not experiment.is_dir():
        raise NotADirectoryError(f"Experiment directory does not exist: {experiment}")
    resolved_csv = (
        csv_path.expanduser().resolve()
        if csv_path is not None
        else (experiment / DEFAULT_CSV_NAME).resolve()
    )
    resolved_images = (
        images_dir.expanduser().resolve()
        if images_dir is not None
        else experiment
    )
    records = read_detection_csv(resolved_csv)
    matches = match_detection_images(
        records,
        resolved_images,
        excluded_directories=excluded_directories,
    )
    return experiment, resolved_csv, resolved_images, matches


def validate_output_directory(output_dir: Path, protected_paths: Iterable[Path]) -> Path:
    """Reject an output directory that could replace an input or its ancestor."""
    output = output_dir.expanduser().resolve()
    if output.exists() and not output.is_dir():
        raise NotADirectoryError(f"Output path exists and is not a directory: {output}")
    for protected_path in protected_paths:
        protected = protected_path.expanduser().resolve()
        if protected == output or _is_in_directory(protected, output):
            raise ValueError(
                f"Output directory cannot equal or contain an input path: {output}"
            )
    return output


def _contiguous_groups(indices: np.ndarray) -> list[np.ndarray]:
    if indices.size == 0:
        return []
    split_points = np.where(np.diff(indices) > 1)[0] + 1
    return [group for group in np.split(indices, split_points) if group.size]


def extract_green_cv_box_from_image(image: np.ndarray) -> Box:
    """Recover the CV-result rectangle centerlines from a BGR overlay image."""
    if not isinstance(image, np.ndarray) or image.ndim != 3 or image.shape[2] != 3:
        raise ValueError("CV box extraction requires a non-empty three-channel BGR image")
    if image.size == 0:
        raise ValueError("CV box extraction requires a non-empty three-channel BGR image")

    blue, green, red = cv2.split(image)
    strongest_other = np.maximum(blue, red).astype(np.int16)
    green_mask = (
        (green > GREEN_MIN_VALUE)
        & (green.astype(np.int16) - strongest_other > GREEN_DOMINANCE)
    ).astype(np.uint8)
    component_count, labels, stats, _ = cv2.connectedComponentsWithStats(
        green_mask,
        connectivity=8,
    )
    candidates = [
        component
        for component in range(1, component_count)
        if int(stats[component, cv2.CC_STAT_AREA]) >= GREEN_MIN_COMPONENT_AREA
        and int(stats[component, cv2.CC_STAT_WIDTH]) >= 5
        and int(stats[component, cv2.CC_STAT_HEIGHT]) >= 5
    ]
    if not candidates:
        raise ValueError("No green CV rectangle component was found")
    rectangle_component = max(
        candidates,
        key=lambda component: int(stats[component, cv2.CC_STAT_AREA]),
    )
    x = int(stats[rectangle_component, cv2.CC_STAT_LEFT])
    y = int(stats[rectangle_component, cv2.CC_STAT_TOP])
    width = int(stats[rectangle_component, cv2.CC_STAT_WIDTH])
    height = int(stats[rectangle_component, cv2.CC_STAT_HEIGHT])
    component_mask = labels[y : y + height, x : x + width] == rectangle_component

    column_counts = component_mask.sum(axis=0)
    row_counts = component_mask.sum(axis=1)
    vertical_edges = np.where(column_counts >= height * GREEN_EDGE_PROJECTION_RATIO)[0]
    horizontal_edges = np.where(row_counts >= width * GREEN_EDGE_PROJECTION_RATIO)[0]
    vertical_groups = _contiguous_groups(vertical_edges)
    horizontal_groups = _contiguous_groups(horizontal_edges)
    if len(vertical_groups) < 2 or len(horizontal_groups) < 2:
        raise ValueError("Green CV component does not contain four recoverable rectangle edges")

    x1 = x + float(np.median(vertical_groups[0]))
    x2 = x + float(np.median(vertical_groups[-1]))
    y1 = y + float(np.median(horizontal_groups[0]))
    y2 = y + float(np.median(horizontal_groups[-1]))
    box = Box(x1, y1, x2, y2)
    if box.width <= 0.0 or box.height <= 0.0:
        raise ValueError("Recovered green CV rectangle has invalid dimensions")
    return box


def extract_green_cv_box(image_path: Path) -> Box:
    """Load an experiment image and recover its green CV-result rectangle."""
    path = image_path.expanduser().resolve()
    image = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(f"OpenCV could not read source image: {path}")
    try:
        return extract_green_cv_box_from_image(image)
    except ValueError as error:
        raise ValueError(f"Could not extract green CV bbox from {path}: {error}") from error


def compare_boxes(cv_box: Box, model_box: Box) -> dict[str, float]:
    """Calculate signed geometry, overlap, and region-difference metrics."""
    intersection_width = max(0.0, min(cv_box.x2, model_box.x2) - max(cv_box.x1, model_box.x1))
    intersection_height = max(0.0, min(cv_box.y2, model_box.y2) - max(cv_box.y1, model_box.y1))
    intersection_area = intersection_width * intersection_height
    union_area = cv_box.area + model_box.area - intersection_area
    iou = intersection_area / union_area
    symmetric_difference_area = cv_box.area + model_box.area - 2.0 * intersection_area
    normalized_region_difference = symmetric_difference_area / union_area
    center_delta_x = model_box.center_x - cv_box.center_x
    center_delta_y = model_box.center_y - cv_box.center_y
    return {
        "left_edge_delta": model_box.x1 - cv_box.x1,
        "top_edge_delta": model_box.y1 - cv_box.y1,
        "right_edge_delta": model_box.x2 - cv_box.x2,
        "bottom_edge_delta": model_box.y2 - cv_box.y2,
        "center_delta_x": center_delta_x,
        "center_delta_y": center_delta_y,
        "abs_center_delta_x": abs(center_delta_x),
        "abs_center_delta_y": abs(center_delta_y),
        "center_distance": math.hypot(center_delta_x, center_delta_y),
        "cv_width": cv_box.width,
        "cv_height": cv_box.height,
        "model_width": model_box.width,
        "model_height": model_box.height,
        "width_delta": model_box.width - cv_box.width,
        "height_delta": model_box.height - cv_box.height,
        "cv_area": cv_box.area,
        "model_area": model_box.area,
        "area_delta": model_box.area - cv_box.area,
        "area_ratio": model_box.area / cv_box.area,
        "intersection_area": intersection_area,
        "union_area": union_area,
        "iou": iou,
        "symmetric_difference_area": symmetric_difference_area,
        "normalized_region_difference": normalized_region_difference,
    }


def metric_row(match: MatchedDetection, experiment_dir: Path) -> dict[str, object]:
    """Build one stable-order CSV row for a matched detection."""
    record = match.record
    metadata = record.metadata
    cv_box_global = extract_green_cv_box(match.image_path)
    cv_box = cv_box_global.translated(-metadata.crop_left, -metadata.crop_top)
    cv_coordinates = (cv_box.x1, cv_box.y1, cv_box.x2, cv_box.y2)
    if any(value < 0.0 or value > CROP_SIZE for value in cv_coordinates):
        raise ValueError(
            f"Green CV bbox for {record.pin_name} falls outside the 180x180 model crop: "
            f"{cv_box}"
        )
    try:
        image_path = str(match.image_path.relative_to(experiment_dir))
    except ValueError:
        image_path = str(match.image_path)
    row: dict[str, object] = {
        "pin_name": record.pin_name,
        "image_path": image_path,
        "detected": record.detected,
        "confidence": "" if record.confidence is None else record.confidence,
        "input_center_x_global": metadata.center_x,
        "input_center_y_global": metadata.center_y,
        "crop_left_global": metadata.crop_left,
        "crop_top_global": metadata.crop_top,
        "cv_x1_global": cv_box_global.x1,
        "cv_y1_global": cv_box_global.y1,
        "cv_x2_global": cv_box_global.x2,
        "cv_y2_global": cv_box_global.y2,
        "cv_center_x_global": cv_box_global.center_x,
        "cv_center_y_global": cv_box_global.center_y,
        "cv_x1_local": cv_box.x1,
        "cv_y1_local": cv_box.y1,
        "cv_x2_local": cv_box.x2,
        "cv_y2_local": cv_box.y2,
        "cv_width": cv_box.width,
        "cv_height": cv_box.height,
        "cv_area": cv_box.area,
    }
    for field in METRIC_FIELDS:
        row.setdefault(field, "")
    if record.model_box_local is None:
        return row

    model_box = record.model_box_local
    row.update(
        {
            "model_x1_local": model_box.x1,
            "model_y1_local": model_box.y1,
            "model_x2_local": model_box.x2,
            "model_y2_local": model_box.y2,
        }
    )
    row.update(compare_boxes(cv_box, model_box))
    return row


def percentile(values: Sequence[float], quantile: float) -> float:
    """Return a linearly interpolated percentile for a non-empty sequence."""
    if not values:
        raise ValueError("Cannot calculate a percentile of an empty sequence")
    if not 0.0 <= quantile <= 1.0:
        raise ValueError("quantile must be between 0 and 1")
    ordered = sorted(values)
    position = (len(ordered) - 1) * quantile
    lower = math.floor(position)
    upper = math.ceil(position)
    if lower == upper:
        return ordered[lower]
    fraction = position - lower
    return ordered[lower] * (1.0 - fraction) + ordered[upper] * fraction


def summarize_metric_rows(
    metric_rows: Sequence[Mapping[str, object]],
    *,
    experiment_dir: Path,
    csv_path: Path,
) -> dict[str, object]:
    """Build independent aggregate statistics for one experiment directory."""
    detected_rows = [row for row in metric_rows if row["detected"] is True]
    statistics_by_metric: dict[str, dict[str, float | int | None]] = {}
    for field in SUMMARY_FIELDS:
        values = [float(row[field]) for row in detected_rows]
        if not values:
            statistics_by_metric[field] = {
                "count": 0,
                "mean": None,
                "median": None,
                "std": None,
                "min": None,
                "max": None,
                "p05": None,
                "p95": None,
            }
            continue
        statistics_by_metric[field] = {
            "count": len(values),
            "mean": statistics.fmean(values),
            "median": statistics.median(values),
            "std": statistics.pstdev(values),
            "min": min(values),
            "max": max(values),
            "p05": percentile(values, 0.05),
            "p95": percentile(values, 0.95),
        }

    total = len(metric_rows)
    detected = len(detected_rows)
    return {
        "experiment": experiment_dir.name,
        "experiment_dir": str(experiment_dir),
        "csv_path": str(csv_path),
        "crop_size": CROP_SIZE,
        "total_rows": total,
        "detected_rows": detected,
        "missed_rows": total - detected,
        "detection_rate": detected / total,
        "statistics": statistics_by_metric,
    }
