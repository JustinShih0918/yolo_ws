"""Communication-benchmark RECEIVER (runs in the yolo-ws container).

Listens on the chosen transport, and for every frame:

    decode      jpeg -> cv2.imdecode / raw -> np.frombuffer + reshape
    preprocess  the EXISTING scripts/preprocess.preprocess() (train/infer-identical)
    infer       the EXISTING scripts/infer_pipeline.run_detection()

Each ACK carries the receiver-side clock (t_recv) plus per-stage timings, so the
sender can attribute end-to-end latency to transport vs decode vs preprocess vs
infer. The pipeline code is imported and reused, never forked, to preserve the
bitwise-identical crop guarantee the project depends on.

Usage (inside the yolo-ws container)::

    python3 comm_test/receiver.py --transport tcp-bridge \\
        --weights runs/detect/runs/train/pin_n_0702/weights/best.pt --device cpu
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import cv2
import numpy as np

_WORKSPACE_ROOT = Path(__file__).resolve().parents[1]
for _sub in ("scripts", "scripts/preprocess"):
    _path = str(_WORKSPACE_ROOT / _sub)
    if _path not in sys.path:
        sys.path.insert(0, _path)
sys.path.insert(0, str(Path(__file__).resolve().parent))  # transports.py

from container_runtime import configure_container_runtime  # noqa: E402
from infer_pipeline import run_detection  # noqa: E402
from preprocess import DEFAULT_METHOD, preprocess  # noqa: E402
from transports import DEFAULT_PORT, DEFAULT_SHM_DIR, DEFAULT_UNIX_PATH, make_server  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--transport", required=True, choices=["shm-file", "unix-socket", "tcp-bridge", "tcp-host"])
    parser.add_argument("--port", type=int, default=DEFAULT_PORT)
    parser.add_argument("--unix-path", default=DEFAULT_UNIX_PATH)
    parser.add_argument("--shm-dir", default=DEFAULT_SHM_DIR)
    parser.add_argument("--weights", default="runs/detect/runs/train/pin_n_0702/weights/best.pt")
    parser.add_argument("--method", default=DEFAULT_METHOD)
    parser.add_argument("--imgsz", type=int, default=192)
    parser.add_argument("--conf", type=float, default=0.25)
    parser.add_argument("--iou", type=float, default=0.7)
    parser.add_argument("--device", default="cpu", help="'0' for GPU or 'cpu'.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    configure_container_runtime(_WORKSPACE_ROOT)

    from ultralytics import YOLO

    weights = args.weights if Path(args.weights).is_absolute() else _WORKSPACE_ROOT / args.weights
    model = YOLO(str(weights))
    print(f"[receiver] model loaded: {weights} (device={args.device})", flush=True)

    def handle(header: dict, payload: bytes) -> dict:
        t_recv = time.time()
        fmt = header["fmt"]

        decode_start = time.perf_counter()
        buffer = np.frombuffer(payload, dtype=np.uint8)
        if fmt == "jpeg":
            image = cv2.imdecode(buffer, cv2.IMREAD_GRAYSCALE)
        else:  # raw
            image = buffer.reshape(header["height"], header["width"])
        decode_ms = (time.perf_counter() - decode_start) * 1000.0

        preprocess_start = time.perf_counter()
        crop = preprocess(image, header["cx"], header["cy"], method=args.method)
        preprocess_ms = (time.perf_counter() - preprocess_start) * 1000.0

        infer_start = time.perf_counter()
        results = run_detection(model, crop, args.imgsz, args.conf, args.iou, args.device)
        infer_ms = (time.perf_counter() - infer_start) * 1000.0

        n_det = int(len(results[0].boxes)) if results and results[0].boxes is not None else 0
        return {
            "seq": header["seq"],
            "t_recv": t_recv,
            "decode_ms": decode_ms,
            "preprocess_ms": preprocess_ms,
            "infer_ms": infer_ms,
            "n_det": n_det,
        }

    server = make_server(args.transport, args.port, args.unix_path, args.shm_dir)
    print(f"[receiver] serving transport={args.transport}", flush=True)
    processed = server.serve(handle)
    print(f"[receiver] done, processed {processed} frames", flush=True)


if __name__ == "__main__":
    main()
