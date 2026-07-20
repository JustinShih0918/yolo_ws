"""Analyze and visualize domain shift between two YOLO image datasets.

The analysis reports image-intensity statistics, spatial illumination maps, and
YOLO-label alignment. It also creates controlled test-only dataset variants:

* photometric transfer changes intensity while preserving pixels/labels in place;
* translation changes crop alignment and updates labels by the same amount;
* combined variants apply both changes.

Optionally, two YOLO checkpoints can be evaluated on the original and controlled
variants to separate photometric sensitivity from the full cross-machine gap.
Generated artifacts are written below ``runs/analysis`` by default.
"""

from __future__ import annotations

import argparse
import json
import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import cv2
import numpy as np


IMAGE_SUFFIXES = {".bmp", ".jpeg", ".jpg", ".png", ".tif", ".tiff"}
SPLITS = ("train", "val", "test")
EMPTY_STEM_PATTERN = re.compile(r"^(?P<source>.+)_empty\d+_x(?P<x>\d+)_y(?P<y>\d+)$")
OCCUPIED_CENTER_PATTERN = re.compile(r"(?:^|_)x(?P<x>\d+)_y(?P<y>\d+)(?:_|$)")
CURRENT_CENTER_OFFSET = (40, 50)


@dataclass(frozen=True)
class Record:
    split: str
    image_path: Path
    label_path: Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset_a", type=Path)
    parser.add_argument("dataset_b", type=Path)
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("runs/analysis/dataset_shift"),
    )
    parser.add_argument("--weights-a", type=Path, default=None)
    parser.add_argument("--weights-b", type=Path, default=None)
    parser.add_argument("--imgsz", type=int, default=192)
    parser.add_argument("--batch", type=int, default=32)
    parser.add_argument("--device", default=None)
    return parser.parse_args()


def collect_records(dataset: Path, splits: tuple[str, ...] = SPLITS) -> list[Record]:
    records: list[Record] = []
    for split in splits:
        image_dir = dataset / split / "images"
        label_dir = dataset / split / "labels"
        for image_path in sorted(image_dir.iterdir()):
            if image_path.suffix.lower() not in IMAGE_SUFFIXES:
                continue
            records.append(Record(split, image_path, label_dir / f"{image_path.stem}.txt"))
    return records


def read_gray(path: Path) -> np.ndarray:
    image = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if image is None:
        raise ValueError(f"Unable to read image: {path}")
    return image


def read_boxes(path: Path) -> list[list[float]]:
    if not path.exists():
        return []
    boxes: list[list[float]] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        fields = line.split()
        if len(fields) != 5:
            continue
        boxes.append([float(value) for value in fields])
    return boxes


def records_with_labels(records: list[Record], present: bool) -> list[Record]:
    return [record for record in records if bool(read_boxes(record.label_path)) is present]


def histogram_quantile(histogram: np.ndarray, quantile: float) -> float:
    cumulative = np.cumsum(histogram)
    if cumulative[-1] == 0:
        return 0.0
    index = int(np.searchsorted(cumulative, cumulative[-1] * quantile))
    return float(np.clip(index, 0, 255))


def array_summary(values: list[float]) -> dict[str, float | None]:
    if not values:
        return {key: None for key in ("mean", "std", "p10", "p50", "p90")}
    data = np.asarray(values, dtype=np.float64)
    return {
        "mean": float(data.mean()),
        "std": float(data.std()),
        "p10": float(np.percentile(data, 10)),
        "p50": float(np.percentile(data, 50)),
        "p90": float(np.percentile(data, 90)),
    }


def summarize_records(records: list[Record]) -> tuple[dict[str, object], dict[str, np.ndarray]]:
    if not records:
        raise ValueError("Dataset has no images")

    histogram = np.zeros(256, dtype=np.int64)
    image_means: list[float] = []
    image_stds: list[float] = []
    central_means: list[float] = []
    box_x: list[float] = []
    box_y: list[float] = []
    box_w: list[float] = []
    box_h: list[float] = []
    split_counts: Counter[str] = Counter()
    shape_counts: Counter[str] = Counter()
    positive_images = 0
    negative_images = 0
    image_sum: np.ndarray | None = None
    relative_field_sum: np.ndarray | None = None
    grid_sum = np.zeros((3, 3), dtype=np.float64)

    for record in records:
        image = read_gray(record.image_path)
        height, width = image.shape
        split_counts[record.split] += 1
        shape_counts[f"{width}x{height}"] += 1
        current_hist = np.bincount(image.ravel(), minlength=256)
        histogram += current_hist
        image_means.append(float(image.mean()))
        image_stds.append(float(image.std()))

        y0, y1 = height // 3, 2 * height // 3
        x0, x1 = width // 3, 2 * width // 3
        central_means.append(float(image[y0:y1, x0:x1].mean()))
        for row in range(3):
            for col in range(3):
                tile = image[
                    row * height // 3 : (row + 1) * height // 3,
                    col * width // 3 : (col + 1) * width // 3,
                ]
                grid_sum[row, col] += float(tile.mean())

        float_image = image.astype(np.float64)
        image_sum = float_image if image_sum is None else image_sum + float_image
        field = cv2.GaussianBlur(float_image, (0, 0), sigmaX=24.0, sigmaY=24.0)
        field /= max(float(field.mean()), 1e-6)
        relative_field_sum = field if relative_field_sum is None else relative_field_sum + field

        boxes = read_boxes(record.label_path)
        if boxes:
            positive_images += 1
        else:
            negative_images += 1
        for _, x, y, w, h in boxes:
            box_x.append(x)
            box_y.append(y)
            box_w.append(w)
            box_h.append(h)

    assert image_sum is not None and relative_field_sum is not None
    pixel_count = int(histogram.sum())
    intensity_values = np.arange(256, dtype=np.float64)
    pixel_mean = float((histogram * intensity_values).sum() / pixel_count)
    pixel_variance = float((histogram * (intensity_values - pixel_mean) ** 2).sum() / pixel_count)

    summary: dict[str, object] = {
        "images": len(records),
        "split_counts": dict(split_counts),
        "shape_counts": dict(shape_counts),
        "positive_images": positive_images,
        "negative_images": negative_images,
        "boxes": len(box_x),
        "pixel_intensity": {
            "mean": pixel_mean,
            "std": pixel_variance**0.5,
            "p01": histogram_quantile(histogram, 0.01),
            "p05": histogram_quantile(histogram, 0.05),
            "p50": histogram_quantile(histogram, 0.50),
            "p95": histogram_quantile(histogram, 0.95),
            "p99": histogram_quantile(histogram, 0.99),
        },
        "per_image_mean": array_summary(image_means),
        "per_image_contrast_std": array_summary(image_stds),
        "central_third_mean": array_summary(central_means),
        "grid_3x3_mean": (grid_sum / len(records)).tolist(),
        "box_x_center": array_summary(box_x),
        "box_y_center": array_summary(box_y),
        "box_width": array_summary(box_w),
        "box_height": array_summary(box_h),
    }
    arrays = {
        "histogram": histogram,
        "mean_image": image_sum / len(records),
        "relative_field": relative_field_sum / len(records),
    }
    return summary, arrays


def panel_label(image: np.ndarray, label: str) -> np.ndarray:
    output = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR) if image.ndim == 2 else image.copy()
    cv2.rectangle(output, (0, 0), (output.shape[1], 22), (0, 0, 0), -1)
    cv2.putText(output, label, (5, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1)
    return output


def colorize(values: np.ndarray, low: float | None = None, high: float | None = None) -> np.ndarray:
    low = float(np.percentile(values, 1)) if low is None else low
    high = float(np.percentile(values, 99)) if high is None else high
    scaled = np.clip((values - low) * 255.0 / max(high - low, 1e-6), 0, 255).astype(np.uint8)
    return cv2.applyColorMap(scaled, cv2.COLORMAP_TURBO)


def write_domain_maps(
    output: Path,
    name_a: str,
    name_b: str,
    arrays_a: dict[str, np.ndarray],
    arrays_b: dict[str, np.ndarray],
) -> None:
    mean_a = arrays_a["mean_image"]
    mean_b = arrays_b["mean_image"]
    field_a = arrays_a["relative_field"]
    field_b = arrays_b["relative_field"]
    shared_high = float(max(np.percentile(mean_a, 99), np.percentile(mean_b, 99)))
    panels = [
        panel_label(colorize(mean_a, 0.0, shared_high), f"mean image: {name_a}"),
        panel_label(colorize(mean_b, 0.0, shared_high), f"mean image: {name_b}"),
        panel_label(colorize(np.abs(mean_a - mean_b), 0.0), "absolute mean difference"),
        panel_label(colorize(field_a, 0.55, 1.8), f"relative light field: {name_a}"),
        panel_label(colorize(field_b, 0.55, 1.8), f"relative light field: {name_b}"),
        panel_label(colorize(field_b - field_a, -0.5, 0.5), "relative field B - A"),
    ]
    first_row = np.hstack(panels[:3])
    second_row = np.hstack(panels[3:])
    cv2.imwrite(str(output / "domain_maps.png"), np.vstack([first_row, second_row]))
    np.save(output / "mean_image_a.npy", mean_a)
    np.save(output / "mean_image_b.npy", mean_b)
    np.save(output / "relative_field_a.npy", field_a)
    np.save(output / "relative_field_b.npy", field_b)


def choose_examples(records: list[Record], count: int = 6) -> list[Record]:
    positives = [record for record in records if read_boxes(record.label_path)]
    negatives = [record for record in records if not read_boxes(record.label_path)]
    selected: list[Record] = []
    for group, amount in ((positives, count), (negatives, 2)):
        if not group:
            continue
        indices = np.linspace(0, len(group) - 1, min(amount, len(group)), dtype=int)
        selected.extend(group[index] for index in indices)
    return selected


def draw_example(record: Record, label: str) -> np.ndarray:
    image = cv2.cvtColor(read_gray(record.image_path), cv2.COLOR_GRAY2BGR)
    height, width = image.shape[:2]
    for _, x, y, w, h in read_boxes(record.label_path):
        left = round((x - w / 2) * width)
        top = round((y - h / 2) * height)
        right = round((x + w / 2) * width)
        bottom = round((y + h / 2) * height)
        cv2.rectangle(image, (left, top), (right, bottom), (0, 255, 0), 2)
    return panel_label(image, label)


def write_montage(output: Path, name_a: str, records_a: list[Record], name_b: str, records_b: list[Record]) -> None:
    examples_a = choose_examples(records_a)
    examples_b = choose_examples(records_b)
    count = max(len(examples_a), len(examples_b))
    blank = np.zeros((180, 180, 3), dtype=np.uint8)
    rows: list[np.ndarray] = []
    for name, examples in ((name_a, examples_a), (name_b, examples_b)):
        panels = [draw_example(record, f"{name} {record.split}") for record in examples]
        panels.extend(panel_label(blank, name) for _ in range(count - len(panels)))
        rows.append(np.hstack(panels))
    cv2.imwrite(str(output / "labeled_examples.png"), np.vstack(rows))


def histogram_map(source_hist: np.ndarray, target_hist: np.ndarray) -> np.ndarray:
    source_cdf = np.cumsum(source_hist).astype(np.float64)
    target_cdf = np.cumsum(target_hist).astype(np.float64)
    source_cdf /= source_cdf[-1]
    target_cdf /= target_cdf[-1]
    return np.interp(source_cdf, target_cdf, np.arange(256)).astype(np.uint8)


def affine_mapper(source: dict[str, object], target: dict[str, object]) -> Callable[[np.ndarray], np.ndarray]:
    source_stats = source["pixel_intensity"]
    target_stats = target["pixel_intensity"]
    assert isinstance(source_stats, dict) and isinstance(target_stats, dict)
    source_mean = float(source_stats["mean"])
    source_std = float(source_stats["std"])
    target_mean = float(target_stats["mean"])
    target_std = float(target_stats["std"])

    def apply(image: np.ndarray) -> np.ndarray:
        mapped = (image.astype(np.float32) - source_mean) * (target_std / max(source_std, 1e-6)) + target_mean
        return np.clip(mapped, 0, 255).astype(np.uint8)

    return apply


def lut_mapper(lut: np.ndarray) -> Callable[[np.ndarray], np.ndarray]:
    return lambda image: cv2.LUT(image, lut)


def shift_image(image: np.ndarray, dx: int, dy: int) -> np.ndarray:
    matrix = np.float32([[1.0, 0.0, dx], [0.0, 1.0, dy]])
    return cv2.warpAffine(image, matrix, (image.shape[1], image.shape[0]), borderValue=0)


def shift_boxes(boxes: list[list[float]], dx_norm: float, dy_norm: float) -> list[list[float]]:
    shifted: list[list[float]] = []
    for class_id, x, y, w, h in boxes:
        left = max(0.0, x - w / 2 + dx_norm)
        right = min(1.0, x + w / 2 + dx_norm)
        top = max(0.0, y - h / 2 + dy_norm)
        bottom = min(1.0, y + h / 2 + dy_norm)
        if right <= left or bottom <= top:
            continue
        shifted.append([class_id, (left + right) / 2, (top + bottom) / 2, right - left, bottom - top])
    return shifted


def write_boxes(path: Path, boxes: list[list[float]]) -> None:
    text = "".join(" ".join(f"{value:.8f}" for value in box) + "\n" for box in boxes)
    path.write_text(text, encoding="utf-8")


def create_variant(
    root: Path,
    source_records: list[Record],
    image_transform: Callable[[np.ndarray], np.ndarray] | None = None,
    shift: tuple[int, int] | None = None,
) -> Path:
    image_dir = root / "test" / "images"
    label_dir = root / "test" / "labels"
    image_dir.mkdir(parents=True, exist_ok=True)
    label_dir.mkdir(parents=True, exist_ok=True)
    for record in source_records:
        image = read_gray(record.image_path)
        if image_transform is not None:
            image = image_transform(image)
        boxes = read_boxes(record.label_path)
        if shift is not None:
            dx, dy = shift
            image = shift_image(image, dx, dy)
            boxes = shift_boxes(boxes, dx / image.shape[1], dy / image.shape[0])
        cv2.imwrite(str(image_dir / record.image_path.name), image)
        write_boxes(label_dir / f"{record.image_path.stem}.txt", boxes)
    yaml_text = (
        f"path: {root.resolve().as_posix()}\n"
        "train: test/images\n"
        "val: test/images\n"
        "test: test/images\n"
        "nc: 1\n"
        "names:\n  0: pin\n"
    )
    (root / "dataset.yaml").write_text(yaml_text, encoding="utf-8")
    return root / "dataset.yaml"


def crop_fixed(image: np.ndarray, cx: int, cy: int, size: int = 180) -> np.ndarray:
    half = size // 2
    left, top = cx - half, cy - half
    right, bottom = left + size, top + size
    height, width = image.shape
    src_left, src_top = max(0, left), max(0, top)
    src_right, src_bottom = min(width, right), min(height, bottom)
    crop = image[src_top:src_bottom, src_left:src_right]
    return cv2.copyMakeBorder(
        crop,
        src_top - top,
        bottom - src_bottom,
        src_left - left,
        right - src_right,
        cv2.BORDER_REPLICATE,
    )


def global_stretch(image: np.ndarray) -> np.ndarray:
    low = float(np.percentile(image, 1.0))
    high = float(np.percentile(image, 99.0))
    if high <= low:
        return image.copy()
    scaled = (image.astype(np.float32) - low) * (255.0 / (high - low))
    return np.clip(scaled, 0, 255).astype(np.uint8)


def source_crop(record: Record, raw_index: dict[str, Path]) -> tuple[np.ndarray, int, int]:
    empty_match = EMPTY_STEM_PATTERN.fullmatch(record.image_path.stem)
    if empty_match:
        source_stem = empty_match.group("source")
        cx = int(empty_match.group("x"))
        cy = int(empty_match.group("y"))
    else:
        source_stem = record.image_path.stem
        center_match = OCCUPIED_CENTER_PATTERN.search(source_stem)
        if center_match is None:
            raise ValueError(f"Unable to parse crop center: {record.image_path.name}")
        cx = int(center_match.group("x")) + CURRENT_CENTER_OFFSET[0]
        cy = int(center_match.group("y")) + CURRENT_CENTER_OFFSET[1]
    try:
        raw_path = raw_index[source_stem]
    except KeyError:
        raise FileNotFoundError(f"Raw source not found for {record.image_path.name}") from None
    return read_gray(raw_path), cx, cy


def create_recrop_variant(
    root: Path,
    source_records: list[Record],
    raw_root: Path,
    content_shift: tuple[int, int],
) -> tuple[Path, dict[str, float | int]]:
    raw_index: dict[str, Path] = {}
    duplicate_stems: set[str] = set()
    for path in raw_root.rglob("*"):
        if path.suffix.lower() not in IMAGE_SUFFIXES:
            continue
        if path.stem in raw_index:
            duplicate_stems.add(path.stem)
        else:
            raw_index[path.stem] = path
    if duplicate_stems:
        raise ValueError(f"Duplicate raw stems prevent unambiguous recropping: {sorted(duplicate_stems)[:3]}")

    image_dir = root / "test" / "images"
    label_dir = root / "test" / "labels"
    image_dir.mkdir(parents=True, exist_ok=True)
    label_dir.mkdir(parents=True, exist_ok=True)
    dx, dy = content_shift
    reproduction_mae: list[float] = []
    exact_reproductions = 0
    for record in source_records:
        raw, old_cx, old_cy = source_crop(record, raw_index)
        reproduced = global_stretch(crop_fixed(raw, old_cx, old_cy))
        original = read_gray(record.image_path)
        reproduction_mae.append(float(np.abs(reproduced.astype(np.int16) - original.astype(np.int16)).mean()))
        exact_reproductions += int(np.array_equal(reproduced, original))

        # Moving the crop center opposite to the requested content shift obtains
        # real surrounding pixels from the raw frame instead of black padding.
        recropped = global_stretch(crop_fixed(raw, old_cx - dx, old_cy - dy))
        boxes = shift_boxes(read_boxes(record.label_path), dx / recropped.shape[1], dy / recropped.shape[0])
        cv2.imwrite(str(image_dir / record.image_path.name), recropped)
        write_boxes(label_dir / f"{record.image_path.stem}.txt", boxes)

    yaml_text = (
        f"path: {root.resolve().as_posix()}\n"
        "train: test/images\nval: test/images\ntest: test/images\n"
        "nc: 1\nnames:\n  0: pin\n"
    )
    yaml_path = root / "dataset.yaml"
    yaml_path.write_text(yaml_text, encoding="utf-8")
    verification: dict[str, float | int] = {
        "images": len(source_records),
        "exact_original_reproductions": exact_reproductions,
        "original_reproduction_mean_absolute_error": float(np.mean(reproduction_mae)),
    }
    return yaml_path, verification


def original_dataset_yaml(dataset: Path) -> Path:
    candidate = dataset / "dataset.yaml"
    if not candidate.exists():
        raise FileNotFoundError(candidate)
    return candidate.resolve()


def evaluate_variants(
    output: Path,
    weights_a: Path,
    weights_b: Path,
    datasets: dict[str, Path],
    imgsz: int,
    batch: int,
    device: str | None,
) -> dict[str, dict[str, float]]:
    from ultralytics import YOLO

    experiments = [
        ("model_a_on_a_original", weights_a, datasets["a_original"]),
        ("model_a_on_a_affine_to_b", weights_a, datasets["a_affine_to_b"]),
        ("model_a_on_a_hist_to_b", weights_a, datasets["a_hist_to_b"]),
        ("model_a_on_b_original", weights_a, datasets["b_original"]),
        ("model_a_on_b_affine_to_a", weights_a, datasets["b_affine_to_a"]),
        ("model_a_on_b_hist_to_a", weights_a, datasets["b_hist_to_a"]),
        ("model_a_on_b_shift_to_a", weights_a, datasets["b_shift_to_a"]),
        ("model_a_on_b_recrop_to_a", weights_a, datasets["b_recrop_to_a"]),
        ("model_a_on_b_affine_shift_to_a", weights_a, datasets["b_affine_shift_to_a"]),
        ("model_b_on_b_original", weights_b, datasets["b_original"]),
        ("model_b_on_a_original", weights_b, datasets["a_original"]),
    ]
    models: dict[Path, YOLO] = {}
    results: dict[str, dict[str, float]] = {}
    for name, weights, data in experiments:
        resolved_weights = weights.resolve()
        if resolved_weights not in models:
            models[resolved_weights] = YOLO(str(resolved_weights))
        model = models[resolved_weights]
        kwargs: dict[str, object] = {
            "data": str(data),
            "split": "test",
            "imgsz": imgsz,
            "batch": batch,
            "workers": 0,
            "plots": True,
            "verbose": False,
            "project": str((output / "evaluation").resolve()),
            "name": name,
            "exist_ok": True,
        }
        if device:
            kwargs["device"] = device
        metrics = model.val(**kwargs)
        results[name] = {
            "precision": float(metrics.box.mp),
            "recall": float(metrics.box.mr),
            "map50": float(metrics.box.map50),
            "map50_95": float(metrics.box.map),
        }
        print(name, json.dumps(results[name], sort_keys=True))
    return results


def main() -> None:
    args = parse_args()
    dataset_a = args.dataset_a.resolve()
    dataset_b = args.dataset_b.resolve()
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)

    records_a = collect_records(dataset_a)
    records_b = collect_records(dataset_b)
    train_a = [record for record in records_a if record.split == "train"]
    train_b = [record for record in records_b if record.split == "train"]
    test_a = [record for record in records_a if record.split == "test"]
    test_b = [record for record in records_b if record.split == "test"]

    positive_a = records_with_labels(records_a, True)
    positive_b = records_with_labels(records_b, True)
    negative_a = records_with_labels(records_a, False)
    negative_b = records_with_labels(records_b, False)
    positive_train_a = records_with_labels(train_a, True)
    positive_train_b = records_with_labels(train_b, True)

    summary_a, _ = summarize_records(records_a)
    summary_b, _ = summarize_records(records_b)
    positive_summary_a, positive_arrays_a = summarize_records(positive_a)
    positive_summary_b, positive_arrays_b = summarize_records(positive_b)
    negative_summary_a, _ = summarize_records(negative_a)
    negative_summary_b, _ = summarize_records(negative_b)
    train_summary_a, train_arrays_a = summarize_records(positive_train_a)
    train_summary_b, train_arrays_b = summarize_records(positive_train_b)

    name_a = dataset_a.name
    name_b = dataset_b.name
    write_domain_maps(output, name_a, name_b, positive_arrays_a, positive_arrays_b)
    write_montage(output, name_a, records_a, name_b, records_b)

    center_a_x = train_summary_a["box_x_center"]
    center_a_y = train_summary_a["box_y_center"]
    center_b_x = train_summary_b["box_x_center"]
    center_b_y = train_summary_b["box_y_center"]
    assert all(isinstance(item, dict) for item in (center_a_x, center_a_y, center_b_x, center_b_y))
    dx_norm = float(center_a_x["mean"]) - float(center_b_x["mean"])
    dy_norm = float(center_a_y["mean"]) - float(center_b_y["mean"])
    sample_shape = read_gray(test_b[0].image_path).shape
    shift = (round(dx_norm * sample_shape[1]), round(dy_norm * sample_shape[0]))

    affine_a_to_b = affine_mapper(train_summary_a, train_summary_b)
    affine_b_to_a = affine_mapper(train_summary_b, train_summary_a)
    hist_a_to_b = lut_mapper(histogram_map(train_arrays_a["histogram"], train_arrays_b["histogram"]))
    hist_b_to_a = lut_mapper(histogram_map(train_arrays_b["histogram"], train_arrays_a["histogram"]))

    variants_root = output / "variants"
    recrop_yaml, recrop_verification = create_recrop_variant(
        variants_root / "b_recrop_to_a",
        test_b,
        dataset_b.parent / "raw",
        shift,
    )
    datasets = {
        "a_original": original_dataset_yaml(dataset_a),
        "b_original": original_dataset_yaml(dataset_b),
        "a_affine_to_b": create_variant(variants_root / "a_affine_to_b", test_a, affine_a_to_b),
        "a_hist_to_b": create_variant(variants_root / "a_hist_to_b", test_a, hist_a_to_b),
        "b_affine_to_a": create_variant(variants_root / "b_affine_to_a", test_b, affine_b_to_a),
        "b_hist_to_a": create_variant(variants_root / "b_hist_to_a", test_b, hist_b_to_a),
        "b_shift_to_a": create_variant(variants_root / "b_shift_to_a", test_b, shift=shift),
        "b_recrop_to_a": recrop_yaml,
        "b_affine_shift_to_a": create_variant(
            variants_root / "b_affine_shift_to_a", test_b, affine_b_to_a, shift
        ),
    }

    report: dict[str, object] = {
        "dataset_a": {
            "path": str(dataset_a),
            "all_images": summary_a,
            "positive_images_only": positive_summary_a,
            "negative_images_only": negative_summary_a,
        },
        "dataset_b": {
            "path": str(dataset_b),
            "all_images": summary_b,
            "positive_images_only": positive_summary_b,
            "negative_images_only": negative_summary_b,
        },
        "training_alignment_shift_b_to_a": {
            "dx_normalized": dx_norm,
            "dy_normalized": dy_norm,
            "dx_pixels": shift[0],
            "dy_pixels": shift[1],
        },
        "recrop_verification": recrop_verification,
        "variant_datasets": {key: str(value) for key, value in datasets.items()},
    }
    if args.weights_a and args.weights_b:
        report["evaluation"] = evaluate_variants(
            output,
            args.weights_a,
            args.weights_b,
            datasets,
            args.imgsz,
            args.batch,
            args.device,
        )

    (output / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Analysis written to {output}")


if __name__ == "__main__":
    main()
