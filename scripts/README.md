# Script Categories

Run commands from `/workspace` inside the container.

| Category | Purpose |
|---|---|
| [`dataset/`](dataset/README.md) | Create, import, inspect, split, and validate YOLO datasets. |
| [`preprocess/`](preprocess/README.md) | Crop and enhance raw frames, mine empty holes, and assemble datasets. |
| [`training/`](training/README.md) | Download weights, train detectors, and evaluate val/test splits. |
| [`inference/`](inference/README.md) | Run deployment inference and benchmark the full pipeline. |
| [`analysis/`](analysis/README.md) | Diagnose differences between prepared datasets. |
| [`runtime/`](runtime/README.md) | Shared container environment and certificate helpers. |

Generated outputs belong under `runs/`; raw source frames under `data/raw/` are read-only.
