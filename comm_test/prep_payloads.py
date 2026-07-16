"""One-time payload builder for the communication benchmark (run in the YOLO container).

The sender container is deliberately CV-free (python:3-alpine, no cv2/numpy), so it
cannot decode a JPEG into raw grayscale pixels itself. This script pre-bakes both
payload formats plus a manifest, so at run time the sender only streams raw bytes:

    payloads/jpeg/<stem>.jpg   the original frame bytes (what a camera would emit)
    payloads/raw/<stem>.bin    decoded single-channel grayscale pixels, height*width uint8
    payloads/manifest.json     per-frame dims + crop center (cx, cy), so the receiver
                               can reshape raw bytes and preprocess without the filename

The crop center is parsed from the filename with the SAME parse_center /
resolve_crop_center used everywhere else, preserving the train/infer-identical crop.

Usage
-----
    python3 comm_test/prep_payloads.py --source data/raw/0702_n --count 120
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

import cv2

_WORKSPACE_ROOT = Path(__file__).resolve().parents[1]
_PREPROCESS_DIR = _WORKSPACE_ROOT / "scripts" / "preprocess"
if str(_PREPROCESS_DIR) not in sys.path:
    sys.path.insert(0, str(_PREPROCESS_DIR))

from preprocess import load_grayscale, parse_center, resolve_crop_center  # noqa: E402

IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}


def iter_source_images(input_dir: Path) -> list[Path]:
    return sorted(
        path for path in input_dir.iterdir() if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--source", type=Path, default=Path("data/raw/0702_n"), help="Directory of raw frames.")
    parser.add_argument("--count", type=int, default=120, help="Max frames to bake (enough for warmup + timed).")
    parser.add_argument("--out", type=Path, default=Path("comm_test/payloads"), help="Output payload directory.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    source_dir = args.source if args.source.is_absolute() else _WORKSPACE_ROOT / args.source
    out_dir = args.out if args.out.is_absolute() else _WORKSPACE_ROOT / args.out
    if not source_dir.is_dir():
        raise SystemExit(f"Source directory does not exist: {source_dir}")

    jpeg_dir = out_dir / "jpeg"
    raw_dir = out_dir / "raw"
    for directory in (jpeg_dir, raw_dir):
        directory.mkdir(parents=True, exist_ok=True)

    frames = iter_source_images(source_dir)[: args.count]
    if not frames:
        raise SystemExit(f"No image frames found in {source_dir}")

    manifest = []
    for path in frames:
        x, y, _ = parse_center(path.name)
        cx, cy = resolve_crop_center(x, y)
        image = load_grayscale(path)  # single-channel uint8, full frame
        height, width = image.shape[:2]

        stem = path.stem
        shutil.copyfile(path, jpeg_dir / f"{stem}.jpg")
        (raw_dir / f"{stem}.bin").write_bytes(image.tobytes())

        manifest.append(
            {
                "stem": stem,
                "jpeg": f"jpeg/{stem}.jpg",
                "raw": f"raw/{stem}.bin",
                "height": int(height),
                "width": int(width),
                "cx": int(cx),
                "cy": int(cy),
                "jpeg_bytes": (jpeg_dir / f"{stem}.jpg").stat().st_size,
                "raw_bytes": height * width,
            }
        )

    manifest_path = out_dir / "manifest.json"
    manifest_path.write_text(json.dumps({"source": str(source_dir), "frames": manifest}, indent=2), encoding="utf-8")

    raw_bytes = manifest[0]["raw_bytes"]
    jpeg_bytes = sum(f["jpeg_bytes"] for f in manifest) // len(manifest)
    print(f"Baked {len(manifest)} frames -> {out_dir}")
    print(f"  raw payload : {raw_bytes/1024:.1f} KiB/frame ({manifest[0]['height']}x{manifest[0]['width']} gray)")
    print(f"  jpeg payload: ~{jpeg_bytes/1024:.1f} KiB/frame (mean)")
    print(f"  manifest    : {manifest_path}")


if __name__ == "__main__":
    main()
