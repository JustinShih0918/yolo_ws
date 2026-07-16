"""Aggregate communication-benchmark results into a CSV, charts, and a report.

Reads every ``comm_test/runs/<cell>/results.json`` and produces:

    comm_test/runs/summary.csv
    comm_test/runs/charts/fps_by_transport.png
    comm_test/runs/charts/latency_breakdown.png
    comm_test/runs/charts/link_profile_sweep.png
    comm_test/COMMUNICATION_BENCHMARK_REPORT.md

Run in the yolo-ws container (it has matplotlib via ultralytics)::

    docker exec comm_receiver python3 comm_test/analyze.py
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

TRANSPORT_ORDER = ["shm-file", "unix-socket", "tcp-host", "tcp-bridge"]
PROFILE_ORDER = ["ideal", "gigabit-cable", "fast-eth-100", "wifi-good", "wifi-congested", "lte-4g"]
PAYLOADS = ["raw", "jpeg"]

_WORKSPACE_ROOT = Path(__file__).resolve().parents[1]


def load_results(runs_dir: Path) -> list[dict]:
    rows = []
    for results_path in sorted(runs_dir.glob("*/results.json")):
        rows.append(json.loads(results_path.read_text(encoding="utf-8")))
    return rows


def _get(row: dict, *keys, default=0.0):
    node = row
    for key in keys:
        node = node.get(key, {}) if isinstance(node, dict) else {}
    return node if not isinstance(node, dict) else default


def write_csv(rows: list[dict], out_path: Path) -> None:
    fields = ["label", "transport", "payload", "profile", "fps", "mean_payload_bytes",
              "bandwidth_mbps", "rtt_median_ms", "one_way_median_ms",
              "decode_median_ms", "preprocess_median_ms", "infer_median_ms"]
    with out_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({
                "label": row["label"],
                "transport": row["transport"],
                "payload": row["payload"],
                "profile": row["profile"],
                "fps": round(row["fps"], 2),
                "mean_payload_bytes": int(row["mean_payload_bytes"]),
                "bandwidth_mbps": round(row["bandwidth_mbps"], 2),
                "rtt_median_ms": round(row["rtt"].get("median_ms", 0.0), 3),
                "one_way_median_ms": round(row["one_way"].get("median_ms", 0.0), 3),
                "decode_median_ms": round(row["decode"].get("median_ms", 0.0), 3),
                "preprocess_median_ms": round(row["preprocess"].get("median_ms", 0.0), 3),
                "infer_median_ms": round(row["infer"].get("median_ms", 0.0), 3),
            })


def index_rows(rows: list[dict]) -> dict[tuple[str, str, str], dict]:
    return {(r["transport"], r["payload"], r["profile"]): r for r in rows}


def chart_fps_by_transport(rows_by_key: dict, out_path: Path) -> None:
    transports = [t for t in TRANSPORT_ORDER
                  if any((t, p, "ideal") in rows_by_key for p in PAYLOADS)]
    if not transports:
        return
    x = range(len(transports))
    width = 0.38
    fig, ax = plt.subplots(figsize=(8, 4.5))
    for i, payload in enumerate(PAYLOADS):
        values = [rows_by_key.get((t, payload, "ideal"), {}).get("fps", 0.0) for t in transports]
        ax.bar([xi + (i - 0.5) * width for xi in x], values, width, label=payload)
    ax.set_xticks(list(x))
    ax.set_xticklabels(transports, rotation=15)
    ax.set_ylabel("FPS (timed frames / wall time)")
    ax.set_title("Throughput by transport (ideal link)")
    ax.legend(title="payload")
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_path, dpi=120)
    plt.close(fig)


def chart_latency_breakdown(rows_by_key: dict, out_path: Path, payload: str = "jpeg") -> None:
    transports = [t for t in TRANSPORT_ORDER if (t, payload, "ideal") in rows_by_key]
    if not transports:
        return
    stages = ["one_way", "decode", "preprocess", "infer"]
    labels = {"one_way": "transport (one-way)", "decode": "decode",
              "preprocess": "preprocess", "infer": "infer"}
    fig, ax = plt.subplots(figsize=(8, 4.5))
    bottoms = [0.0] * len(transports)
    for stage in stages:
        values = [rows_by_key[(t, payload, "ideal")][stage].get("median_ms", 0.0) for t in transports]
        ax.bar(transports, values, bottom=bottoms, label=labels[stage])
        bottoms = [b + v for b, v in zip(bottoms, values)]
    ax.set_ylabel("median latency per frame (ms)")
    ax.set_title(f"Latency breakdown by transport (ideal link, payload={payload})")
    ax.legend()
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_path, dpi=120)
    plt.close(fig)


def chart_link_sweep(rows_by_key: dict, out_path: Path) -> None:
    profiles = [p for p in PROFILE_ORDER
                if any(("tcp-bridge", pay, p) in rows_by_key for pay in PAYLOADS)]
    if not profiles:
        return
    fig, (ax_fps, ax_rtt) = plt.subplots(1, 2, figsize=(12, 4.5))
    for payload in PAYLOADS:
        fps = [rows_by_key.get(("tcp-bridge", payload, p), {}).get("fps", float("nan")) for p in profiles]
        rtt = [rows_by_key.get(("tcp-bridge", payload, p), {}).get("rtt", {}).get("median_ms", float("nan"))
               for p in profiles]
        ax_fps.plot(profiles, fps, marker="o", label=payload)
        ax_rtt.plot(profiles, rtt, marker="o", label=payload)
    for ax, title, ylabel in ((ax_fps, "FPS vs link profile (tcp-bridge)", "FPS"),
                              (ax_rtt, "Median RTT vs link profile (tcp-bridge)", "RTT median (ms)")):
        ax.set_title(title)
        ax.set_ylabel(ylabel)
        ax.tick_params(axis="x", rotation=25)
        ax.grid(alpha=0.3)
        ax.legend(title="payload")
    fig.tight_layout()
    fig.savefig(out_path, dpi=120)
    plt.close(fig)


def write_report(rows: list[dict], rows_by_key: dict, charts_dir: Path, out_path: Path) -> None:
    def fmt(row):
        return (f"| {row['transport']} | {row['payload']} | {row['profile']} | "
                f"{row['fps']:.1f} | {row['mean_payload_bytes']/1024:.1f} | "
                f"{row['bandwidth_mbps']:.1f} | {row['rtt'].get('median_ms', 0):.2f} | "
                f"{row['one_way'].get('median_ms', 0):.2f} | "
                f"{row['decode'].get('median_ms', 0):.2f} | "
                f"{row['preprocess'].get('median_ms', 0):.2f} | "
                f"{row['infer'].get('median_ms', 0):.2f} |")

    ordered = sorted(rows, key=lambda r: (
        TRANSPORT_ORDER.index(r["transport"]) if r["transport"] in TRANSPORT_ORDER else 99,
        PROFILE_ORDER.index(r["profile"]) if r["profile"] in PROFILE_ORDER else 99,
        r["payload"]))

    lines = [
        "# Communication Benchmark Report",
        "",
        "Two-container image-transfer test: a minimal Alpine **sender** streams raw frame",
        "bytes to the Ubuntu **yolo-ws receiver**, which decodes + preprocesses + infers",
        "(reusing the existing `preprocess()` and `run_detection()`). This isolates the",
        "**communication overhead** on top of the single-container pipeline.",
        "",
        "## Results",
        "",
        "| transport | payload | profile | FPS | payload KiB | bandwidth Mbps | RTT med ms | one-way med ms | decode ms | preprocess ms | infer ms |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
        *[fmt(r) for r in ordered],
        "",
        "## Charts",
        "",
        f"![FPS by transport]({charts_dir.name}/fps_by_transport.png)",
        "",
        f"![Latency breakdown]({charts_dir.name}/latency_breakdown.png)",
        "",
        f"![Link profile sweep]({charts_dir.name}/link_profile_sweep.png)",
        "",
        "## How to read this",
        "",
        "- **one-way med ms** is pure transport arrival time (`t_recv - t_send`, shared host",
        "  clock). Ordering should be `shm-file` <= `unix-socket` < `tcp-host` < `tcp-bridge`.",
        "- **decode/preprocess/infer** are receiver-side stages; they should be roughly",
        "  constant across transports and match the single-docker benchmark.",
        "- The **link sweep** (tcp-bridge across profiles) is the cable-vs-WiFi-vs-4G story:",
        "  RTT should climb and FPS should fall as the emulated link degrades. If applying",
        "  `lte-4g` (50 ms) does NOT move RTT by ~50-100 ms, netem is not on the used path.",
        "- **raw vs jpeg**: raw has much larger payload/bandwidth and degrades faster on slow",
        "  links; jpeg is smaller but adds receiver decode time.",
        "",
        "## Caveats (single-host)",
        "",
        "- WiFi/cable are **emulated** with `tc netem`, not physical. shm-file / unix-socket",
        "  do not traverse a shaped NIC (no-wire floor); only tcp-bridge is shaped.",
        "- On Docker Desktop, `tcp-host` = the Linux VM's loopback, not the Windows host.",
    ]
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--runs-dir", default=str(_WORKSPACE_ROOT / "comm_test" / "runs"))
    parser.add_argument("--report", default=str(_WORKSPACE_ROOT / "comm_test" / "COMMUNICATION_BENCHMARK_REPORT.md"))
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    runs_dir = Path(args.runs_dir)
    rows = load_results(runs_dir)
    if not rows:
        raise SystemExit(f"No results found under {runs_dir}. Run the matrix first.")

    charts_dir = runs_dir / "charts"
    charts_dir.mkdir(parents=True, exist_ok=True)

    write_csv(rows, runs_dir / "summary.csv")
    rows_by_key = index_rows(rows)
    chart_fps_by_transport(rows_by_key, charts_dir / "fps_by_transport.png")
    chart_latency_breakdown(rows_by_key, charts_dir / "latency_breakdown.png")
    chart_link_sweep(rows_by_key, charts_dir / "link_profile_sweep.png")
    write_report(rows, rows_by_key, charts_dir, Path(args.report))

    print(f"Aggregated {len(rows)} cell(s).")
    print(f"  CSV    : {runs_dir / 'summary.csv'}")
    print(f"  charts : {charts_dir}")
    print(f"  report : {args.report}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
