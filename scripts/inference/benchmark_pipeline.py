"""Benchmark the raw frame -> crop+enhance -> YOLO detect inference pipeline.

Measures three stages over a fixed number of frames (after a warmup period):

    preprocess    load_grayscale + preprocess() only, no model
    model         YOLO predict() only, on pre-computed crops
    full_pipeline preprocess + predict, combined, per frame

Usage
-----
    python3 scripts/inference/benchmark_pipeline.py pin_n_0702 \\
        --train-run yolo26n --n 200 --device 0
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from pathlib import Path

_SCRIPTS_DIR = Path(__file__).resolve().parents[1]
if str(_SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPTS_DIR))

from workflow import (  # noqa: E402
    configure_container_runtime,
    default_workspace_root,
    require_project,
    resolve_weights,
    validate_component,
)
from infer_pipeline import DEFAULT_METHOD, load_and_crop, run_detection  # noqa: E402

IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}

# User-adjustable benchmark defaults. CLI flags may override these values.
DEFAULT_IMAGE_SIZE = 192
DEFAULT_CONFIDENCE = 0.25
DEFAULT_IOU = 0.7
DEFAULT_DEVICE = "0"
DEFAULT_FRAME_COUNT = 200
DEFAULT_WARMUP_COUNT = 20


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("project", help="Project that owns the source frames and benchmark output.")
    parser.add_argument("--workspace-root", type=Path, default=default_workspace_root())
    parser.add_argument("--train-run", default=None)
    parser.add_argument("--weights", type=Path, default=None, help="Explicit YOLO .pt model override.")
    parser.add_argument("--source", type=Path, default=None, help="Defaults to data/<project>/raw.")
    parser.add_argument("--method", default=DEFAULT_METHOD, help=f"Brightening method. Default: {DEFAULT_METHOD}")
    parser.add_argument("--imgsz", type=int, default=DEFAULT_IMAGE_SIZE)
    parser.add_argument("--conf", type=float, default=DEFAULT_CONFIDENCE)
    parser.add_argument("--iou", type=float, default=DEFAULT_IOU)
    parser.add_argument("--device", default=DEFAULT_DEVICE, help="Use '0' for GPU or 'cpu' for CPU fallback.")
    parser.add_argument("--n", type=int, default=DEFAULT_FRAME_COUNT, help="Number of timed frames per stage.")
    parser.add_argument("--warmup", type=int, default=DEFAULT_WARMUP_COUNT, help="Untimed warmup frames before timing starts.")
    parser.add_argument("--name", default=None, help="Defaults to a timestamp.")
    return parser.parse_args()


def iter_source_images(input_dir: Path) -> list[Path]:
    return sorted(
        path for path in input_dir.iterdir() if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES
    )


def select_frames(paths: list[Path], count: int) -> list[Path]:
    """Return exactly `count` paths, cycling through `paths` if there aren't enough."""
    if not paths:
        return []
    if len(paths) >= count:
        return paths[:count]
    repeats = (count // len(paths)) + 1
    return (paths * repeats)[:count]


def summarize(latencies_ms: list[float]) -> dict[str, float]:
    ordered = sorted(latencies_ms)
    n = len(ordered)
    p95_index = min(n - 1, int(round(0.95 * (n - 1))))
    total_s = sum(latencies_ms) / 1000.0
    return {
        "frames": n,
        "mean_ms": statistics.mean(latencies_ms),
        "median_ms": statistics.median(latencies_ms),
        "p95_ms": ordered[p95_index],
        "fps": n / total_s if total_s > 0 else float("inf"),
    }


def main() -> None:
    args = parse_args()
    paths = require_project(args.workspace_root, args.project)
    weights = resolve_weights(paths, args.train_run, args.weights)
    configure_container_runtime(paths.workspace)

    from ultralytics import YOLO

    if args.source is None:
        source_dir = paths.raw
    else:
        source_dir = args.source if args.source.is_absolute() else paths.workspace / args.source
        source_dir = source_dir.resolve()
    if not source_dir.is_dir():
        raise SystemExit(f"Source directory does not exist: {source_dir}")

    available = iter_source_images(source_dir)
    if not available:
        raise SystemExit(f"No image frames found in {source_dir}")

    frames = select_frames(available, args.warmup + args.n)
    warmup_frames = frames[: args.warmup]
    timed_frames = frames[args.warmup :]

    model = YOLO(str(weights))

    for path in warmup_frames:
        crop, _ = load_and_crop(path, method=args.method)
        run_detection(model, crop, args.imgsz, args.conf, args.iou, args.device)

    # Stage 1: preprocess only.
    preprocess_latencies_ms: list[float] = []
    crops = []
    for path in timed_frames:
        start = time.perf_counter()
        crop, _ = load_and_crop(path, method=args.method)
        preprocess_latencies_ms.append((time.perf_counter() - start) * 1000.0)
        crops.append(crop)

    # Stage 2: model only, on the crops computed above (isolates detector cost).
    model_latencies_ms: list[float] = []
    for crop in crops:
        start = time.perf_counter()
        run_detection(model, crop, args.imgsz, args.conf, args.iou, args.device)
        model_latencies_ms.append((time.perf_counter() - start) * 1000.0)

    # Stage 3: full pipeline, preprocess + detect combined per frame.
    full_latencies_ms: list[float] = []
    for path in timed_frames:
        start = time.perf_counter()
        crop, _ = load_and_crop(path, method=args.method)
        run_detection(model, crop, args.imgsz, args.conf, args.iou, args.device)
        full_latencies_ms.append((time.perf_counter() - start) * 1000.0)

    results = {
        "project": paths.name,
        "weights": str(weights),
        "source": str(source_dir),
        "method": args.method,
        "imgsz": args.imgsz,
        "device": args.device,
        "warmup_frames": len(warmup_frames),
        "timed_frames": len(timed_frames),
        "preprocess": summarize(preprocess_latencies_ms),
        "model": summarize(model_latencies_ms),
        "full_pipeline": summarize(full_latencies_ms),
    }

    print(f"{'stage':<14}{'fps':>10}{'mean_ms':>10}{'median_ms':>12}{'p95_ms':>10}")
    for stage in ("preprocess", "model", "full_pipeline"):
        s = results[stage]
        print(f"{stage:<14}{s['fps']:>10.1f}{s['mean_ms']:>10.2f}{s['median_ms']:>12.2f}{s['p95_ms']:>10.2f}")

    name = args.name or time.strftime("%Y%m%d_%H%M%S")
    validate_component(name, "benchmark run name")
    out_dir = paths.runs / "benchmark" / name
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "results.json"
    out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"Results written to {out_path}")


if __name__ == "__main__":
    main()
