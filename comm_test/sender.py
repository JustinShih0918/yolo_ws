"""Communication-benchmark SENDER (runs in the minimal python:3-alpine container).

Its only job is to push pre-baked frame bytes across a chosen transport and time
the result. It has no cv2/torch/numpy — it just reads bytes produced by
prep_payloads.py and streams them, one synchronous request/ACK per frame.

Metrics recorded (mirrors the single-docker benchmark style: warmup + timed):

    rtt_ms       sender send -> ACK received (perf_counter; clock-independent)
    one_way_ms   receiver t_recv - sender t_send (shared host CLOCK_REALTIME)
    decode/preprocess/infer_ms   reported back by the receiver in each ACK
    fps          timed frames / wall time (headline, comparable to single-docker)
    bandwidth    total payload bytes / wall time

Usage (inside the sender container)::

    python3 comm_test/sender.py --transport tcp-bridge --payload jpeg \\
        --n 100 --warmup 10 --profile ideal --label tcp-bridge_jpeg_ideal
"""

from __future__ import annotations

import argparse
import json
import statistics
import time
from pathlib import Path

from transports import DEFAULT_PORT, DEFAULT_SHM_DIR, DEFAULT_UNIX_PATH, make_client


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--transport", required=True, choices=["shm-file", "unix-socket", "tcp-bridge", "tcp-host"])
    parser.add_argument("--payload", required=True, choices=["raw", "jpeg"])
    parser.add_argument("--host", default="comm_receiver", help="Receiver host for tcp transports.")
    parser.add_argument("--port", type=int, default=DEFAULT_PORT)
    parser.add_argument("--unix-path", default=DEFAULT_UNIX_PATH)
    parser.add_argument("--shm-dir", default=DEFAULT_SHM_DIR)
    parser.add_argument("--payload-dir", default="/workspace/comm_test/payloads")
    parser.add_argument("--n", type=int, default=100, help="Timed frames.")
    parser.add_argument("--warmup", type=int, default=10, help="Untimed warmup frames.")
    parser.add_argument("--profile", default="ideal", help="netem link profile in effect (recorded only).")
    parser.add_argument("--label", default=None, help="Run label / output subdir name.")
    parser.add_argument("--out-dir", default="/workspace/comm_test/runs")
    return parser.parse_args()


def summarize(values_ms: list[float]) -> dict:
    if not values_ms:
        return {"count": 0}
    ordered = sorted(values_ms)
    n = len(ordered)
    return {
        "count": n,
        "mean_ms": statistics.mean(values_ms),
        "median_ms": statistics.median(values_ms),
        "p95_ms": ordered[min(n - 1, int(round(0.95 * (n - 1))))],
        "p99_ms": ordered[min(n - 1, int(round(0.99 * (n - 1))))],
    }


def select_frames(frames: list[dict], count: int) -> list[dict]:
    """Return exactly `count` frames, cycling if the source has fewer."""
    if len(frames) >= count:
        return frames[:count]
    repeats = (count // len(frames)) + 1
    return (frames * repeats)[:count]


def main() -> None:
    args = parse_args()
    payload_dir = Path(args.payload_dir)
    manifest = json.loads((payload_dir / "manifest.json").read_text(encoding="utf-8"))
    frames = manifest["frames"]
    if not frames:
        raise SystemExit("manifest has no frames; run prep_payloads.py first")

    selected = select_frames(frames, args.warmup + args.n)

    # Preload payload bytes so disk I/O is not part of the transport timing.
    key = args.payload  # "raw" or "jpeg"
    loaded = []
    for frame in selected:
        payload_bytes = (payload_dir / frame[key]).read_bytes()
        loaded.append((frame, payload_bytes))

    client = make_client(args.transport, args.host, args.port, args.unix_path, args.shm_dir)
    print(f"[sender] connecting via {args.transport} (payload={args.payload}, profile={args.profile})", flush=True)
    client.connect()

    seq = 0
    # Warmup: fill caches / JIT / model warm on the receiver, untimed.
    for frame, payload_bytes in loaded[: args.warmup]:
        client.send_frame({"seq": seq, "t_send": time.time(), "fmt": key,
                           "height": frame["height"], "width": frame["width"],
                           "cx": frame["cx"], "cy": frame["cy"]}, payload_bytes)
        seq += 1

    rtt_ms: list[float] = []
    one_way_ms: list[float] = []
    decode_ms: list[float] = []
    preprocess_ms: list[float] = []
    infer_ms: list[float] = []
    total_bytes = 0

    wall_start = time.perf_counter()
    for frame, payload_bytes in loaded[args.warmup :]:
        header = {"seq": seq, "t_send": time.time(), "fmt": key,
                  "height": frame["height"], "width": frame["width"],
                  "cx": frame["cx"], "cy": frame["cy"]}
        send_start = time.perf_counter()
        ack = client.send_frame(header, payload_bytes)
        rtt_ms.append((time.perf_counter() - send_start) * 1000.0)
        one_way_ms.append((ack["t_recv"] - header["t_send"]) * 1000.0)
        decode_ms.append(ack.get("decode_ms", 0.0))
        preprocess_ms.append(ack.get("preprocess_ms", 0.0))
        infer_ms.append(ack.get("infer_ms", 0.0))
        total_bytes += len(payload_bytes)
        seq += 1
    wall_s = time.perf_counter() - wall_start

    # Sentinel so the receiver stops cleanly.
    client.send_frame({"seq": seq, "done": True}, b"")
    client.close()

    fps = args.n / wall_s if wall_s > 0 else float("inf")
    mean_payload = total_bytes / args.n
    bandwidth_mbps = (total_bytes * 8.0) / (wall_s * 1e6) if wall_s > 0 else float("inf")

    results = {
        "label": args.label or f"{args.transport}_{args.payload}_{args.profile}",
        "transport": args.transport,
        "payload": args.payload,
        "profile": args.profile,
        "host": args.host,
        "timed_frames": args.n,
        "warmup_frames": args.warmup,
        "wall_s": wall_s,
        "fps": fps,
        "mean_payload_bytes": mean_payload,
        "bandwidth_mbps": bandwidth_mbps,
        "rtt": summarize(rtt_ms),
        "one_way": summarize(one_way_ms),
        "decode": summarize(decode_ms),
        "preprocess": summarize(preprocess_ms),
        "infer": summarize(infer_ms),
    }

    print(f"[sender] {results['label']}: {fps:.1f} FPS | "
          f"rtt(med) {results['rtt']['median_ms']:.2f} ms | "
          f"one-way(med) {results['one_way']['median_ms']:.2f} ms | "
          f"payload {mean_payload/1024:.1f} KiB | bw {bandwidth_mbps:.1f} Mbps", flush=True)

    out_dir = Path(args.out_dir) / results["label"]
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "results.json"
    out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"[sender] results -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
