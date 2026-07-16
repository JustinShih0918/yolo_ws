# Communication Overhead Benchmark Report

Date: 2026-07-14
Author: automated test run via `comm_test/` (sender/receiver split, `run_matrix.py` + `analyze.py`)

## 1. Objective

The single-container inference benchmark (`INFERENCE_BENCHMARK_REPORT.md`) measured the
pipeline once the frame is already in the model container. This test answers the next
question: **what does it cost to move a raw camera frame from a separate data-source
container into the YOLO container before inference**, and how does that cost change with
the *communication method*?

Concretely we split the pipeline across two containers and measure the added
communication overhead across **4 real transports** × **6 emulated link profiles** ×
**2 payload formats**, attributing every frame's latency to transport / decode /
preprocess / inference.

## 2. What Was Tested

**Two-container topology:**

```
 comm_sender (Alpine, musl, CV-free)                comm_receiver (yolo-ws, Ubuntu)
  read pre-baked frame bytes                          recv bytes
  tag {seq, t_send, dims, cx, cy}   ── transport ──►  decode (jpeg imdecode / raw reshape)
  wait for ACK, record RTT          ◄── ACK ───────   preprocess()  [reused, unchanged]
                                                       run_detection()  [reused, unchanged]
                                                       ACK {t_recv, decode/preprocess/infer ms}
```

The receiver imports and reuses the existing `scripts/preprocess.preprocess()` and
`scripts/infer_pipeline.run_detection()` unchanged, so the crop is bitwise-identical to
training. The sender does nothing but stream bytes (no numpy/cv2/torch) — payloads are
pre-baked by `comm_test/prep_payloads.py`.

**Axes:**

| axis | values |
|---|---|
| transport (real) | `shm-file` (shared volume), `unix-socket`, `tcp-bridge` (Docker bridge veth), `tcp-host` (host/loopback) |
| link profile (emulated via `tc netem` on the tcp-bridge veth) | `ideal`, `gigabit-cable`, `fast-eth-100`, `wifi-good`, `wifi-congested`, `lte-4g` |
| payload | `raw` (uncompressed 2048×2448 grayscale = 4.9 MiB) , `jpeg` (~137 KiB) |

Two sweeps (18 cells total): a **transport sweep** (4 transports × 2 payloads at ideal
link) and a **link sweep** (tcp-bridge × 2 payloads × 6 profiles). Each cell: `--warmup 5`
untimed frames, then `--n 50` timed frames.

**Metrics.** Because both containers share one host kernel clock, `t_recv − t_send` gives
a true **one-way transport time**; sender-side **RTT** (send→ACK) is a clock-independent
cross-check. Per stage we also record receiver-side **decode / preprocess / infer**,
sustained **FPS** (frames / wall time) and **bandwidth**.

**Emulated link profiles** (`tc netem`, applied on the sender egress veth):

| profile | delay | jitter | rate | loss |
|---|---|---|---|---|
| `ideal` | 0 | 0 | unlimited | 0 |
| `gigabit-cable` | 0.3 ms | – | 1000 mbit | 0 |
| `fast-eth-100` | 0.5 ms | – | 100 mbit | 0 |
| `wifi-good` | 3 ms | 2 ms | 200 mbit | 0.1% |
| `wifi-congested` | 15 ms | 20 ms | 40 mbit | 1% |
| `lte-4g` | 50 ms | 30 ms | 20 mbit | 0.5% |

## 3. Environment

| | |
|---|---|
| Host | Docker Desktop on WSL2, **single machine** (kernel `6.18.x-microsoft-standard-WSL2`) |
| Receiver | container `comm_receiver`, image `yolo-ws:latest` (Ubuntu 22.04), workspace bind-mounted at `/workspace` |
| Sender | container `comm_sender`, image `comm-sender:latest` (**Alpine 3.24.1**, Python 3.14.6, stdlib + iproute2 only) |
| CPU | AMD Ryzen 7 8840HS, 16 logical cores |
| GPU | **None passed through** (`torch.cuda.is_available() == False`) — CPU-only, same as the inference benchmark |
| torch / ultralytics / opencv | 2.12.1+cu130 / 8.4.89 / 5.0.0 (receiver image) |
| Model | `runs/detect/runs/train/pin_n_0702/weights/best.pt`, `imgsz=192`, `method=global_stretch` |
| Data | first 55 frames of `data/raw/0702_n` (5 warmup + 50 timed per cell) |

## 4. Results

### 4a. Transport sweep (ideal link — isolates pure stack overhead)

| transport | payload | FPS | one-way med (ms) | decode med (ms) | infer med (ms) | bandwidth (Mbps) |
|---|---|---:|---:|---:|---:|---:|
| tcp-host | raw | **41.1** | 5.47 | 0.02 | 17.6 | 1648 |
| tcp-bridge | raw | 39.3 | 6.07 | 0.02 | 18.4 | 1575 |
| shm-file | raw | 38.9 | 7.47 | 0.02 | 16.8 | 1561 |
| unix-socket | raw | 36.2 | 6.38 | 0.03 | 19.3 | 1452 |
| tcp-host | jpeg | 37.9 | 0.38 | 8.95 | 16.2 | 42.7 |
| unix-socket | jpeg | 37.3 | 0.51 | 8.92 | 15.7 | 42.0 |
| shm-file | jpeg | 36.4 | 0.70 | 8.05 | 16.8 | 40.9 |
| tcp-bridge | jpeg | 33.2 | 0.45 | 9.51 | 18.9 | 37.4 |

![FPS by transport](runs/charts/fps_by_transport.png)

![Latency breakdown](runs/charts/latency_breakdown.png)

### 4b. Link sweep (tcp-bridge — the cable-vs-WiFi-vs-4G story)

| profile | payload | FPS | one-way med (ms) | RTT med (ms) | bandwidth (Mbps) |
|---|---|---:|---:|---:|---:|
| ideal | raw | 39.3 | 6.1 | 25.7 | 1575 |
| gigabit-cable | raw | 16.4 | 46.1 | 60.8 | 657 |
| fast-eth-100 | raw | 2.3 | 424.2 | 438.3 | 91 |
| wifi-good | raw | 4.3 | 217.5 | 233.5 | 171 |
| wifi-congested | raw | 0.41 | 2378.7 | 2393.0 | 16.3 |
| lte-4g | raw | 0.32 | 2699.3 | 2714.5 | 12.9 |
| ideal | jpeg | 33.2 | 0.4 | 30.9 | 37.4 |
| gigabit-cable | jpeg | 34.3 | 1.8 | 29.5 | 38.6 |
| fast-eth-100 | jpeg | 26.7 | 12.8 | 37.9 | 30.1 |
| wifi-good | jpeg | 28.7 | 9.7 | 34.7 | 32.3 |
| wifi-congested | jpeg | 13.5 | 48.2 | 72.9 | 15.2 |
| lte-4g | jpeg | 2.8 | 346.6 | 368.9 | 3.1 |

![Link profile sweep](runs/charts/link_profile_sweep.png)

Machine-readable data: `comm_test/runs/summary.csv` and `comm_test/runs/<cell>/results.json`.

## 5. Key Findings

1. **On a single host, the transport *choice* barely matters — payload size and link
   quality dominate.** At the ideal link all four transports land within noise of each
   other (33–41 FPS). Moving even a 4.9 MiB raw frame between containers costs only
   ~5–7 ms one-way; a 137 KiB jpeg costs <1 ms. The "communication overlay" itself is
   cheap when the link is fast.

2. **JPEG vs RAW is the single biggest lever.** The jpeg payload is **36× smaller**
   (137 KiB vs 4.9 MiB). It costs ~8–9 ms of extra `cv2.imdecode` on the receiver, but is
   dramatically more resilient to a constrained link: on `lte-4g`, jpeg sustains 2.8 FPS
   vs raw's 0.32 FPS (**8.6×**); on `gigabit-cable`, jpeg 34 FPS vs raw 16 FPS. **Send
   compressed frames** unless the link is effectively local.

3. **RAW is only viable on an unshaped/local or true-gigabit link.** Any bandwidth cap
   collapses it: even the emulated gigabit cable halves raw to 16 FPS (its 4.9 MiB frame
   needs ~39 ms just to serialize at 1 Gbit), and 100 Mbit or worse makes raw unusable
   (≤4 FPS).

4. **netem shaping is provably on the real path** (the "obvious evidence"): adding
   `lte-4g`'s 50 ms delay moved jpeg RTT from **31 ms → 369 ms** and raw one-way from
   **6 ms → 2699 ms**. The link profile visibly and monotonically drives latency/FPS.

5. **Packet loss causes TCP throughput collapse on large payloads.** `wifi-congested`
   (40 Mbit, 1% loss) gave raw a **2379 ms** one-way — roughly 2.4× the pure-serialization
   estimate (~980 ms) — because loss + jitter trigger retransmit/congestion control across
   the 4.9 MiB transfer. Big frames over lossy links are punished far beyond what the raw
   bandwidth math predicts; small jpeg frames largely escape this.

6. **Cross-check against the single-docker baseline holds.** At ideal link the receiver's
   decode+preprocess+infer for raw (~0.02 + 0.57 + 17 ≈ 18 ms) matches the single-docker
   "model" number (22 ms) and the split pipeline actually reaches ~39 FPS — higher than
   the 14.6 FPS single-docker "full pipeline", because here the expensive disk `imread` is
   replaced by an in-memory transfer and the crop/stretch is off the timed model path.

## 5b. Does JPEG transport hurt detection? (measured)

A fair worry about "just send JPEG" is that lossy compression could hurt the detector.
Measured with `comm_test/check_jpeg_quality.py` (60 frames, same model/thresholds):

- **At the source quality there is zero loss.** The benchmark frames are *already* JPEG
  and the model was trained on those JPEG-decoded pixels. Sending the original `.jpg`
  (jpeg transport) vs sending decoded pixels (raw transport) gave **60/60 bitwise-identical
  images** and **60/60 identical detections**. The reported mAP50 0.946 already *is* the
  JPEG-quality number.
- **There is large extra compression headroom** before detection degrades. Re-encoding
  each frame harder and re-running the detector (baseline = raw, 55/60 frames detected):

| JPEG quality | detections /60 | mean conf Δ vs raw | center shift (px) | KiB/frame |
|---|---:|---:|---:|---:|
| source (~q75) | 55 | 0.000 | 0.00 | 137 |
| 95 | 55 | −0.000 | 0.06 | 217 |
| 75 | 55 | 0.000 | 0.00 | 136 |
| 50 | 57 | −0.006 | 1.56 | 116 |
| 25 | 57 | −0.002 | 2.40 | 90 |
| 10 | **49** | **−0.092** | **4.17** | 74 |

Detection count and confidence stay flat down to **quality ~25** (≈90 KiB, ~35% smaller
than source, only ~2 px localization drift on a 180 px crop). Only at **quality 10** does
it break down: 6 detections lost (−11%) and confidence drops ~9%. **Recommendation:** send
JPEG at the source quality (or as low as ~q25 for more bandwidth savings); avoid very low
quality (<~q20). This only matters if the camera emits true lossless frames and you add
compression — here the camera already emits JPEG, so there is nothing to lose.

## 6. Analysis / Caveats

- **Single-host: WiFi/cable are emulated, not physical.** Two containers on one machine
  cannot use a real radio/cable; `tc netem` reproduces the delay/bandwidth/jitter/loss
  *profile* of each medium. Physical cable-vs-WiFi requires two machines (the harness
  already supports it — point the sender's `--host` at a second host's IP). This is the
  honest interpretation of the "cable / wifi / p2p" request on one box.

- **`shm-file` here is disk-backed, not RAM.** It uses a regular Docker named volume in
  the WSL2 VM, so for the 4.9 MiB raw payload it is actually the *slowest* at ideal
  (7.47 ms one-way) — the socket transports avoid its double file write. On native Linux
  with a tmpfs-backed volume it would be the true zero-copy floor. Treat the shm-file
  numbers as "shared-filesystem handoff", not "shared memory".

- **`tcp-host` = the WSL2 VM loopback, not Windows.** On Docker Desktop, host networking
  binds the Linux VM's network namespace. It is still a valid lowest-overhead network path
  (and indeed the fastest here), just not the Windows host stack.

- **CPU-only.** No GPU passthrough, matching the inference benchmark. Inference (~13–19 ms)
  is a fixed per-frame cost that partly masks transport differences at the fast links; on
  GPU the model stage shrinks and transport/decode become relatively more visible. The
  harness accepts `--device 0` for a GPU rerun.

- **Emulation applies to network transports only.** `shm-file` and `unix-socket` do not
  traverse a shaped NIC, so they are the "no-wire" floor and were measured at the ideal
  link only; the link sweep uses `tcp-bridge` (the transport with a private, shapeable
  veth). `tcp-host` has no per-container veth, so it too was measured at ideal only.

## 7. Evidence / Reproducibility

- Harness: [`comm_test/`](comm_test/) — `transports.py`, `sender.py`, `receiver.py`,
  `netem.py`, `prep_payloads.py`, `run_matrix.py`, `analyze.py`
- Raw per-cell results: `comm_test/runs/<cell>/results.json`; aggregate: `comm_test/runs/summary.csv`
- Charts: `comm_test/runs/charts/{fps_by_transport,latency_breakdown,link_profile_sweep}.png`
- Setup + full instructions: [`comm_test/README.md`](comm_test/README.md)

To reproduce:
```powershell
docker compose -f comm_test/compose.comm.yaml up -d --build
docker exec -u root comm_receiver chmod 777 /shm
docker exec comm_receiver python3 comm_test/prep_payloads.py --source data/raw/0702_n --count 120
python comm_test/run_matrix.py --sweep all --n 50 --warmup 5 --device cpu
docker compose -f comm_test/compose.comm.host.yaml up -d --build
python comm_test/run_matrix.py --sweep host --n 50 --warmup 5 --device cpu
docker exec comm_receiver python3 comm_test/analyze.py
```
