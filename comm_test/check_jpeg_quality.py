"""Does JPEG transport hurt detection? Measure it (run in the yolo-ws container).

Two things are checked:

1. NO-LOSS CLAIM: the benchmark's source frames are already JPEG, and the model was
   trained on those JPEG-decoded pixels. So the jpeg-transport path (decode original
   .jpg on the receiver) and the raw-transport path (send decoded pixels) should feed
   the model BITWISE-IDENTICAL images. We verify that and confirm detections match.

2. COMPRESSION HEADROOM: if you compress *harder* than the source to save more
   bandwidth, when does detection degrade? We re-encode each frame at a range of JPEG
   quality levels, run the real detector, and compare against the raw/full-quality
   baseline (detection count, top-box confidence, center shift, payload size).

Usage::

    docker exec comm_receiver python3 comm_test/check_jpeg_quality.py --n 60
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np

_WORKSPACE_ROOT = Path(__file__).resolve().parents[1]
for _sub in ("scripts", "scripts/preprocess"):
    _p = str(_WORKSPACE_ROOT / _sub)
    if _p not in sys.path:
        sys.path.insert(0, _p)

from container_runtime import configure_container_runtime  # noqa: E402
from infer_pipeline import run_detection  # noqa: E402
from preprocess import DEFAULT_METHOD, preprocess  # noqa: E402


def top_box(results):
    """Return (conf, cx, cy) of the highest-confidence detection, or None."""
    boxes = results[0].boxes
    if boxes is None or len(boxes) == 0:
        return None
    confs = boxes.conf.cpu().numpy()
    xyxy = boxes.xyxy.cpu().numpy()
    i = int(np.argmax(confs))
    x1, y1, x2, y2 = xyxy[i]
    return float(confs[i]), float((x1 + x2) / 2), float((y1 + y2) / 2)


def detect(model, image_gray, cx, cy, args):
    crop = preprocess(image_gray, cx, cy, method=args.method)
    return top_box(run_detection(model, crop, args.imgsz, args.conf, args.iou, args.device))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--payload-dir", default=str(_WORKSPACE_ROOT / "comm_test" / "payloads"))
    parser.add_argument("--weights", default="runs/detect/runs/train/pin_n_0702/weights/best.pt")
    parser.add_argument("--n", type=int, default=60)
    parser.add_argument("--qualities", default="95,75,50,25,10")
    parser.add_argument("--method", default=DEFAULT_METHOD)
    parser.add_argument("--imgsz", type=int, default=192)
    parser.add_argument("--conf", type=float, default=0.25)
    parser.add_argument("--iou", type=float, default=0.7)
    parser.add_argument("--device", default="cpu")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    configure_container_runtime(_WORKSPACE_ROOT)
    from ultralytics import YOLO

    payload_dir = Path(args.payload_dir)
    manifest = json.loads((payload_dir / "manifest.json").read_text(encoding="utf-8"))
    frames = manifest["frames"][: args.n]
    weights = args.weights if Path(args.weights).is_absolute() else _WORKSPACE_ROOT / args.weights
    model = YOLO(str(weights))
    qualities = [int(q) for q in args.qualities.split(",")]

    identical = 0
    src_jpeg_match = 0
    # Per-quality accumulators.
    stats = {q: {"det": 0, "conf": [], "shift": [], "bytes": []} for q in qualities}
    baseline_det = 0

    for frame in frames:
        raw_img = np.frombuffer((payload_dir / frame["raw"]).read_bytes(), dtype=np.uint8) \
            .reshape(frame["height"], frame["width"])
        src_jpeg_bytes = (payload_dir / frame["jpeg"]).read_bytes()
        src_jpeg_img = cv2.imdecode(np.frombuffer(src_jpeg_bytes, np.uint8), cv2.IMREAD_GRAYSCALE)

        # (1) no-loss claim: original .jpg decode vs sent raw pixels
        if np.array_equal(raw_img, src_jpeg_img):
            identical += 1

        cx, cy = frame["cx"], frame["cy"]
        base = detect(model, raw_img, cx, cy, args)          # ground-truth = raw/full quality
        base_det = base is not None
        baseline_det += int(base_det)

        src = detect(model, src_jpeg_img, cx, cy, args)      # source-jpeg transport path
        if (src is not None) == base_det and (base is None or (
                src is not None and abs(src[0] - base[0]) < 1e-6)):
            src_jpeg_match += 1

        # (2) compression headroom: re-encode raw frame at each quality
        for q in qualities:
            ok, enc = cv2.imencode(".jpg", raw_img, [cv2.IMWRITE_JPEG_QUALITY, q])
            reimg = cv2.imdecode(enc, cv2.IMREAD_GRAYSCALE)
            det = detect(model, reimg, cx, cy, args)
            stats[q]["bytes"].append(len(enc))
            if det is not None:
                stats[q]["det"] += 1
                if base is not None:
                    stats[q]["conf"].append(det[0] - base[0])
                    stats[q]["shift"].append(((det[1] - base[1]) ** 2 + (det[2] - base[2]) ** 2) ** 0.5)

    n = len(frames)
    print(f"\nFrames: {n}   (device={args.device}, conf>={args.conf})")
    print(f"[no-loss] raw pixels == original .jpg decode : {identical}/{n} frames bitwise-identical")
    print(f"[no-loss] source-jpeg detection == raw detection: {src_jpeg_match}/{n} frames match")
    print(f"[baseline] frames with a detection (raw)       : {baseline_det}/{n}\n")

    header = f"{'quality':>8}{'det/'+str(n):>10}{'mean_conf_delta':>18}{'mean_center_shift_px':>22}{'KiB/frame':>12}"
    print(header)
    print("-" * len(header))
    for q in qualities:
        s = stats[q]
        conf_delta = float(np.mean(s["conf"])) if s["conf"] else float("nan")
        shift = float(np.mean(s["shift"])) if s["shift"] else float("nan")
        kib = float(np.mean(s["bytes"])) / 1024 if s["bytes"] else float("nan")
        print(f"{q:>8}{s['det']:>10}{conf_delta:>18.4f}{shift:>22.2f}{kib:>12.1f}")

    print("\nInterpretation:")
    print("- Row 'no-loss' = 100% means jpeg transport at source quality does NOT change the")
    print("  image or the detection vs sending raw pixels.")
    print("- As quality drops, watch det/N (detections kept), conf delta (confidence lost),")
    print("  and center shift (localization drift). That is your safe compression headroom.")


if __name__ == "__main__":
    main()
