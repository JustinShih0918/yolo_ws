"""Emulate named link profiles (cable / wifi / 4G) with Linux ``tc netem``.

Runs INSIDE the shaped container (the sender), which needs the NET_ADMIN
capability and the iproute2 package. netem shapes *egress*, so applying it on the
sender's interface shapes the data-heavy direction (frame -> receiver) — exactly
the path whose bandwidth/latency we want to vary.

Only the tcp-bridge transport has a private, shapeable veth; shm-file and
unix-socket do not traverse a shaped NIC and are the "no-wire" floor, so netem is
a no-op for them.

Profiles (delay / jitter / rate / loss):

    ideal           no shaping (baseline)
    gigabit-cable   0.3ms / -    / 1000mbit / -
    fast-eth-100    0.5ms / -    /  100mbit / -
    wifi-good         3ms / 2ms  /  200mbit / 0.1%
    wifi-congested   15ms / 20ms /   40mbit / 1%
    lte-4g           50ms / 30ms /   20mbit / 0.5%

Usage (inside the sender container)::

    python3 comm_test/netem.py apply --profile wifi-good --iface eth0
    python3 comm_test/netem.py show  --iface eth0
    python3 comm_test/netem.py clear --iface eth0
"""

from __future__ import annotations

import argparse
import subprocess
import sys

PROFILES: dict[str, dict[str, str]] = {
    "ideal": {},
    "gigabit-cable": {"delay": "0.3ms", "rate": "1000mbit"},
    "fast-eth-100": {"delay": "0.5ms", "rate": "100mbit"},
    "wifi-good": {"delay": "3ms", "jitter": "2ms", "rate": "200mbit", "loss": "0.1%"},
    "wifi-congested": {"delay": "15ms", "jitter": "20ms", "rate": "40mbit", "loss": "1%"},
    "lte-4g": {"delay": "50ms", "jitter": "30ms", "rate": "20mbit", "loss": "0.5%"},
}


def netem_spec(profile: str) -> list[str]:
    """Return the ``netem ...`` argument list for a profile (empty for 'ideal')."""
    if profile not in PROFILES:
        raise ValueError(f"unknown profile '{profile}'. Choose from {sorted(PROFILES)}")
    params = PROFILES[profile]
    spec: list[str] = []
    if "delay" in params:
        spec += ["delay", params["delay"]]
        if "jitter" in params:
            spec += [params["jitter"], "distribution", "normal"]
    if "loss" in params:
        spec += ["loss", params["loss"]]
    if "rate" in params:
        spec += ["rate", params["rate"]]
    return spec


def _run(cmd: list[str], check: bool = True) -> int:
    print(f"[netem] $ {' '.join(cmd)}", flush=True)
    completed = subprocess.run(cmd, check=False)
    if check and completed.returncode != 0:
        raise SystemExit(f"command failed ({completed.returncode}): {' '.join(cmd)}")
    return completed.returncode


def clear(iface: str) -> None:
    # Deleting a non-existent qdisc is fine; ignore its error.
    _run(["tc", "qdisc", "del", "dev", iface, "root"], check=False)


def apply(profile: str, iface: str) -> None:
    clear(iface)
    spec = netem_spec(profile)
    if not spec:
        print(f"[netem] profile '{profile}' -> no shaping", flush=True)
        return
    _run(["tc", "qdisc", "add", "dev", iface, "root", "netem", *spec])


def show(iface: str) -> None:
    _run(["tc", "qdisc", "show", "dev", iface])


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("action", choices=["apply", "clear", "show"])
    parser.add_argument("--profile", default="ideal", choices=sorted(PROFILES))
    parser.add_argument("--iface", default="eth0")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.action == "apply":
        apply(args.profile, args.iface)
    elif args.action == "clear":
        clear(args.iface)
    else:
        show(args.iface)
    return 0


if __name__ == "__main__":
    sys.exit(main())
