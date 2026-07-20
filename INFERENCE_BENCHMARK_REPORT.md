# Inference Pipeline Benchmark Report

Date: 2026-07-14
Author: automated test run via `scripts/inference/benchmark_pipeline.py`

## 1. Objective

Measure the local inference speed of the pin-into-hole detection pipeline now
that `cv_ws`'s preprocessing (crop + brightness enhancement) has been folded
into `yolo_ws` as the real first stage of inference (the YOLO models are
trained on crop+enhance output, not raw full frames — see
`scripts/preprocess/README.md`). Three numbers were requested:

- preprocessing speed (FPS)
- model inference speed (FPS)
- full end-to-end pipeline speed (FPS)

## 2. What Was Tested

**Pipeline under test** (`scripts/inference/infer_pipeline.py`):

```
raw grayscale frame
  -> parse_center(filename)            # ground-truth hole center, stand-in for a future upstream detector
  -> resolve_crop_center()             # +40/+50 px needle->hole offset
  -> crop_fixed()                      # fixed 180x180 crop
  -> enhance(method="global_stretch")  # 1st/99th percentile brightness stretch
  -> to_bgr()                          # replicate to 3-channel, matching how Ultralytics loads a saved PNG
  -> YOLO.predict()                    # pin detection on the 180x180 crop, imgsz=192
```

**Test harness** (`scripts/inference/benchmark_pipeline.py`):

- Loads frames from a `data/raw/<session>` directory.
- Runs `--warmup 10` untimed frames first (model load / lazy CUDA-or-CPU init,
  thread pool warmup) before any timing starts.
- Times three stages independently over the same `--n 100` frames:
  1. **preprocess** — `load_and_crop()` only, no model involved.
  2. **model** — `YOLO.predict()` only, run on the crops already produced in
     stage 1 (isolates detector cost from image I/O/crop cost).
  3. **full_pipeline** — `load_and_crop()` + `YOLO.predict()` back-to-back,
     per frame, timed as one unit (what a live deployment would actually pay).
- Per stage reports mean / median / p95 latency (ms) and FPS = frames / total
  wall time. `save=False, verbose=False` on `predict()` so no disk I/O or
  logging skews the timing.
- Uses `time.perf_counter()` around each frame.

**Command run:**
```bash
docker exec yolo_ws bash -lc "cd /workspace && python3 scripts/inference/benchmark_pipeline.py \
  --weights runs/detect/runs/train/pin_n_0702/weights/best.pt \
  --source data/raw/0702_n --n 100 --warmup 10 --device cpu --name cpu_test"
```

## 3. Environment

| | |
|---|---|
| Host | Docker container `yolo_ws` (image `yolo-ws:latest`), workspace bind-mounted at `/workspace` |
| CPU | AMD Ryzen 7 8840HS w/ Radeon 780M Graphics, 16 logical cores |
| RAM | 15 GiB total (9.7 GiB free at test time) |
| GPU | **None passed through to this container** (`nvidia-smi` not found, `torch.cuda.is_available() == False`) — this run is CPU-only |
| Python | 3.10.12 |
| torch | 2.12.1+cu130 |
| ultralytics | 8.4.89 |
| opencv-python | 5.0.0 |
| numpy | 1.26.4 |

## 4. Model and Data Under Test

- **Weights**: `runs/detect/runs/train/pin_n_0702/weights/best.pt` (5.34 MB,
  YOLO26n-based), the most complete existing training run — 100 epochs on the
  `pin_n_0702` dataset, final training metrics from `results.csv`:
  precision **0.934**, recall **0.795**, mAP50 **0.946**, mAP50-95 **0.600**.
- **Test frames**: `data/raw/0702_n/` — 401 raw grayscale camera frames
  (untouched source data, relocated from the old `cv_ws/data/0702_n/`). The
  first 110 frames (10 warmup + 100 timed, sorted by filename) were used.
- **Inference size**: `imgsz=192` (matches training), `conf=0.25`, `iou=0.7`.
- **Preprocessing method**: `global_stretch` (the pipeline default).

## 5. Results

| Stage | FPS | Mean latency | Median latency | p95 latency |
|---|---:|---:|---:|---:|
| Preprocess only | 27.4 | 36.56 ms | 36.49 ms | 41.20 ms |
| Model only | 44.6 | 22.41 ms | 21.67 ms | 28.46 ms |
| **Full pipeline** | **14.6** | **68.43 ms** | 54.14 ms | 149.03 ms |

Raw numbers are machine-readable at
`runs/benchmark/cpu_test/results.json` (reproduced below):

```json
{
  "weights": "runs/detect/runs/train/pin_n_0702/weights/best.pt",
  "source": "/workspace/data/raw/0702_n",
  "method": "global_stretch",
  "imgsz": 192,
  "device": "cpu",
  "warmup_frames": 10,
  "timed_frames": 100,
  "preprocess": {"frames": 100, "mean_ms": 36.56, "median_ms": 36.49, "p95_ms": 41.20, "fps": 27.35},
  "model":      {"frames": 100, "mean_ms": 22.41, "median_ms": 21.67, "p95_ms": 28.46, "fps": 44.63},
  "full_pipeline": {"frames": 100, "mean_ms": 68.43, "median_ms": 54.14, "p95_ms": 149.03, "fps": 14.61}
}
```

## 6. Analysis / Caveats

- **CPU-only result.** No GPU was passed through to the `yolo_ws` container for
  this run, so these numbers represent a CPU floor, not the expected
  deployment performance. Re-running with `--device 0` on the target
  GPU-enabled container or host is needed for a production-relevant number.
- **Full pipeline > preprocess + model.** Mean full-pipeline latency
  (68.4 ms) is noticeably higher than the sum of the isolated stages
  (36.6 + 22.4 = 59.0 ms), and its p95 (149 ms) is far above its mean. This
  gap is consistent with CPU resource contention / cache-locality loss when
  the two stages run back-to-back instead of in separate warmed-up loops, and
  is worth re-checking on a less noisy / GPU-backed run before treating it as
  a hard per-frame budget.
- **Preprocessing is the bottleneck stage on CPU**, not the model — 27.4 FPS
  vs. 44.6 FPS for the model alone. On CPU this rules out real-time-video use
  without further work (e.g. resizing/percentile-stretch optimization, or
  moving brightening to GPU/numpy vectorized ops already in use). Whether
  this holds on GPU is untested (GPU accelerates the model stage much more
  than the CPU-bound crop/percentile-stretch preprocessing stage).
- **Single session, single method.** Only `global_stretch` and one 401-frame
  raw session (`0702_n`) were tested. The other three enhancement methods
  (`region_norm`, `gamma`, `clahe`) and the four larger `0707_n_part*`
  sessions were not benchmarked in this run; `--method` and `--source` are
  both CLI flags on `scripts/inference/benchmark_pipeline.py` if that comparison is
  wanted later.

## 7. Evidence / Reproducibility

- Benchmark script: [`scripts/inference/benchmark_pipeline.py`](scripts/inference/benchmark_pipeline.py)
- Pipeline module under test: [`scripts/inference/infer_pipeline.py`](scripts/inference/infer_pipeline.py)
- Preprocessing core: [`scripts/preprocess/preprocess.py`](scripts/preprocess/preprocess.py)
- Raw results file: `runs/benchmark/cpu_test/results.json`
- Model checkpoint: `runs/detect/runs/train/pin_n_0702/weights/best.pt`
  (training log: `runs/detect/runs/train/pin_n_0702/results.csv`,
  `args.yaml`)
- Test data: `data/raw/0702_n/` (401 frames, filename-encoded ground truth)

To reproduce or extend:
```bash
docker exec -it yolo_ws bash
cd /workspace
python3 scripts/inference/benchmark_pipeline.py \
  --weights runs/detect/runs/train/pin_n_0702/weights/best.pt \
  --source data/raw/0702_n \
  --n 100 --warmup 10 --device cpu --name cpu_test
# GPU run (once a GPU is passed through to the container):
python3 scripts/inference/benchmark_pipeline.py \
  --weights runs/detect/runs/train/pin_n_0702/weights/best.pt \
  --source data/raw/0702_n \
  --n 200 --warmup 20 --device 0 --name gpu_test
```
