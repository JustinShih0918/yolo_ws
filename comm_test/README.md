# Communication Benchmark (two-container image transfer)

Measures the **communication overhead** of moving a raw frame from a data-source
container into the YOLO container before inference — across several transports and
emulated link profiles. Companion to the single-container FPS test
(`../INFERENCE_BENCHMARK_REPORT.md`).

- **Sender** (`comm-sender:latest`, Alpine/musl, CV-free) — only streams frame bytes.
- **Receiver** (`yolo-ws:latest`, Ubuntu) — decodes → `preprocess()` → `run_detection()` → ACK.
- Both reuse `transports.py`; the receiver reuses the existing pipeline unchanged.

## What gets compared

| axis | values |
|---|---|
| transport | `shm-file`, `unix-socket`, `tcp-bridge`, `tcp-host` |
| link profile (tcp-bridge only, via `tc netem`) | `ideal`, `gigabit-cable`, `fast-eth-100`, `wifi-good`, `wifi-congested`, `lte-4g` |
| payload | `raw` (uncompressed gray) , `jpeg` |

**Single-host honesty:** WiFi/cable are *emulated* with `tc netem`, not physical.
`shm-file`/`unix-socket` are the no-wire floor (not shaped). On Docker Desktop
`tcp-host` is the Linux VM loopback, not Windows.

## One-time setup

```powershell
# 1. Build the sender image + bake payloads (needs the yolo-ws image already built).
docker compose -f comm_test/compose.comm.yaml build
docker compose -f comm_test/compose.comm.yaml up -d
# The yolo-ws receiver runs as non-root `user`, but the shared /shm volume is
# root-owned. Make it writable so the shm-file / unix-socket transports can
# create their dir + socket there (one-time per volume).
docker exec -u root comm_receiver chmod 777 /shm
docker exec comm_receiver python3 comm_test/prep_payloads.py --source data/raw/0702_n --count 120
```

`prep_payloads.py` runs in the receiver (it has cv2) and writes
`comm_test/payloads/{jpeg,raw,manifest.json}`, shared with the sender via the repo bind-mount.

## Run the matrix (driver on the host)

```powershell
# bridge project: transports (shm/unix/tcp-bridge) + link sweep
python comm_test/run_matrix.py --sweep all --n 100 --warmup 10 --device cpu

# tcp-host cell (separate compose project)
docker compose -f comm_test/compose.comm.host.yaml up -d
python comm_test/run_matrix.py --sweep host --n 100 --warmup 10 --device cpu
```

Use `--device 0` once GPU passthrough is enabled (uncomment `gpus: all`).

## Aggregate the evidence

```powershell
docker exec comm_receiver python3 comm_test/analyze.py
```

Produces `comm_test/runs/summary.csv`, `comm_test/runs/charts/*.png`, and
`comm_test/COMMUNICATION_BENCHMARK_REPORT.md`.

## Run a single cell manually (reliable fallback)

If the driver can't run on your host, do any one cell by hand:

```powershell
# shape the link (tcp-bridge only)
docker exec comm_sender   python3 comm_test/netem.py apply --profile lte-4g --iface eth0
# start the receiver server (detached)
docker exec -d comm_receiver bash -lc "python3 comm_test/receiver.py --transport tcp-bridge --device cpu > /tmp/recv.log 2>&1"
# run the sender (blocking) -> writes comm_test/runs/<label>/results.json
docker exec comm_sender   python3 comm_test/sender.py --transport tcp-bridge --payload jpeg --n 100 --warmup 10 --profile lte-4g --host comm_receiver --label tcp-bridge_jpeg_lte-4g
# clear shaping
docker exec comm_sender   python3 comm_test/netem.py clear --iface eth0
```

## Verifying it actually works (obvious evidence)

1. **Smoke** — one `tcp-bridge / jpeg / ideal` cell, `--n 20`; receiver log shows detections, no drops.
2. **Shaping proof** — same cell with `lte-4g`: median RTT jumps ~50-100 ms, FPS drops sharply vs `ideal`.
   (If it doesn't move, netem isn't on the used path.)
3. **Transport ordering** — one-way median should be `shm-file` ≤ `unix-socket` < `tcp-host` < `tcp-bridge`.
4. **Payload effect** — `raw` shows far higher bandwidth and worse FPS on `wifi-congested`/`lte-4g`; `jpeg`
   adds decode time. Both appear in the breakdown chart.

## Files

| file | role |
|---|---|
| `transports.py` | shared framing + shm/unix/tcp transports (stdlib-only) |
| `prep_payloads.py` | one-time: decode frames → raw/jpeg payloads + manifest |
| `sender.py` | Alpine client: stream + time frames, write results.json |
| `receiver.py` | yolo-ws server: decode + reuse preprocess/run_detection |
| `netem.py` | apply/clear emulated link profiles (`tc netem`) |
| `run_matrix.py` | host driver: iterate cells via `docker exec` |
| `analyze.py` | aggregate → CSV + charts + report |
| `Dockerfile.sender`, `compose.comm*.yaml` | the two-container setup |
