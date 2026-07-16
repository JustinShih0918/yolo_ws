"""Drive the communication-benchmark matrix via ``docker exec`` (run on the host).

For each matrix cell it: (1) shapes the sender veth with netem, (2) starts the
receiver server detached inside the receiver container, (3) runs the sender
(blocking) which writes results.json, (4) clears netem. The sender's connect
retry handles the receiver-startup race.

Prerequisites (see README): images built, payloads baked, and the relevant
compose project already ``up -d``.

Examples
--------
    # bridge project (shm-file / unix-socket / tcp-bridge transports + link sweep)
    python comm_test/run_matrix.py --sweep transport
    python comm_test/run_matrix.py --sweep link
    # host-networking project (tcp-host)
    python comm_test/run_matrix.py --sweep host
    # everything on the bridge project in one go
    python comm_test/run_matrix.py --sweep all
"""

from __future__ import annotations

import argparse
import subprocess
import sys
import time

LINK_PROFILES = ["ideal", "gigabit-cable", "fast-eth-100", "wifi-good", "wifi-congested", "lte-4g"]
PAYLOADS = ["raw", "jpeg"]

RECEIVER_LOG_DIR = "/workspace/comm_test/runs/_receiver_logs"


def build_cells(sweep: str) -> list[dict]:
    """Return the list of (transport, payload, profile) cells for a sweep."""
    cells: list[dict] = []
    if sweep in ("transport", "all"):
        for transport in ("shm-file", "unix-socket", "tcp-bridge"):
            for payload in PAYLOADS:
                cells.append({"transport": transport, "payload": payload, "profile": "ideal"})
    if sweep in ("link", "all"):
        for profile in LINK_PROFILES:
            for payload in PAYLOADS:
                # ideal x tcp-bridge is already covered by the transport sweep in "all".
                if sweep == "all" and profile == "ideal":
                    continue
                cells.append({"transport": "tcp-bridge", "payload": payload, "profile": profile})
    if sweep == "host":
        for payload in PAYLOADS:
            cells.append({"transport": "tcp-host", "payload": payload, "profile": "ideal"})
    return cells


def docker_exec(container: str, argv: list[str], detached: bool = False, check: bool = True):
    cmd = ["docker", "exec"]
    if detached:
        cmd.append("-d")
    cmd += [container, *argv]
    print(f"  $ {' '.join(cmd)}", flush=True)
    completed = subprocess.run(cmd, check=False)
    if check and completed.returncode != 0:
        raise SystemExit(f"docker exec failed ({completed.returncode})")
    return completed.returncode


def run_cell(cell: dict, args) -> None:
    transport, payload, profile = cell["transport"], cell["payload"], cell["profile"]
    label = f"{transport}_{payload}_{profile}"
    print(f"\n=== cell: {label} ===", flush=True)

    shape = transport == "tcp-bridge"
    if shape:
        docker_exec(args.sender, ["python3", "comm_test/netem.py", "apply",
                                  "--profile", profile, "--iface", args.iface], check=False)

    log_path = f"{RECEIVER_LOG_DIR}/{label}.log"
    receiver_cmd = (
        f"mkdir -p {RECEIVER_LOG_DIR} && "
        f"python3 comm_test/receiver.py --transport {transport} "
        f"--weights {args.weights} --device {args.device} > {log_path} 2>&1"
    )
    docker_exec(args.receiver, ["bash", "-lc", receiver_cmd], detached=True)

    docker_exec(args.sender, ["python3", "comm_test/sender.py",
                              "--transport", transport, "--payload", payload,
                              "--n", str(args.n), "--warmup", str(args.warmup),
                              "--profile", profile, "--host", args.host, "--label", label])

    if shape:
        docker_exec(args.sender, ["python3", "comm_test/netem.py", "clear", "--iface", args.iface], check=False)
    time.sleep(args.settle)  # let the detached receiver fully exit before the next cell


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--sweep", choices=["transport", "link", "host", "all"], default="all")
    parser.add_argument("--n", type=int, default=100)
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--device", default="cpu", help="'0' for GPU or 'cpu'.")
    parser.add_argument("--weights", default="runs/detect/runs/train/pin_n_0702/weights/best.pt")
    parser.add_argument("--iface", default="eth0")
    parser.add_argument("--settle", type=float, default=2.0, help="Seconds to wait between cells.")
    # Container / host wiring. Defaults target the bridge compose project; override for host.
    parser.add_argument("--receiver", default="comm_receiver")
    parser.add_argument("--sender", default="comm_sender")
    parser.add_argument("--host", default="comm_receiver", help="Receiver address the sender dials.")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if args.sweep == "host":
        # Point at the host-networking compose project unless the user overrode it.
        if args.receiver == "comm_receiver":
            args.receiver = "comm_receiver_host"
        if args.sender == "comm_sender":
            args.sender = "comm_sender_host"
        if args.host == "comm_receiver":
            args.host = "127.0.0.1"

    cells = build_cells(args.sweep)
    print(f"Running {len(cells)} cell(s) for sweep='{args.sweep}' "
          f"(receiver={args.receiver}, sender={args.sender}, host={args.host})")
    for cell in cells:
        run_cell(cell, args)

    print("\nAll cells done. Aggregate with:\n  "
          "docker exec comm_receiver python3 comm_test/analyze.py", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
