# Repository Guidelines

## Project Structure & Module Organization
This workspace is organized around YOLO training scripts rather than a Python package. Put operational code in `scripts/`, container setup in `docker/`, datasets in `data/{train,val,test}/{images,labels}/`, pretrained checkpoints in `models/pretrained/`, and generated artifacts in `runs/`. Treat `dataset.yaml` as generated output: refresh it with `python3 scripts/prepare_dataset.py` instead of editing it by hand.

## Build, Test, and Development Commands
Run the project inside the container from `/workspace`.

```powershell
docker compose -f docker\compose.yaml up -d --build
docker exec -it yolo_ws /bin/bash
```

```bash
python3 scripts/prepare_dataset.py
python3 scripts/download_weights.py
python3 scripts/train_yolo.py --model models/pretrained/yolo26n.pt --epochs 100 --imgsz 640 --batch 16 --name pin_experiment
python3 scripts/validate_yolo.py --weights runs/train/pin_experiment/weights/best.pt
python3 scripts/test_yolo.py --weights runs/train/pin_experiment/weights/best.pt
```

Use `python3 scripts/split_dataset.py --val-ratio 0.1 --test-ratio 0.1` for a dry run, then add `--execute` to apply it.

## Coding Style & Naming Conventions
Follow the existing Python style: 4-space indentation, `from __future__ import annotations`, type hints on public functions, and `pathlib.Path` for filesystem work. Use `snake_case` for modules, functions, and CLI flags, `UPPER_SNAKE_CASE` for constants, and `PascalCase` for dataclasses such as `DatasetLayout`. Keep scripts focused on one workflow each and prefer descriptive names like `prepare_dataset.py` or `download_weights.py`.

## Testing Guidelines
There is no dedicated `pytest` suite in this snapshot; validation is script-driven. Before opening a PR, run `prepare_dataset.py` to confirm split integrity, then run `validate_yolo.py` and `test_yolo.py` against the target weights. If you change dataset import or split logic, include the exact command used and summarize before/after counts or metrics.

## Commit & Pull Request Guidelines
The `.git` metadata in this checkout is not usable, so commit conventions could not be verified from local history. Use short imperative subjects such as `Add CVAT import guard for missing labels`, keep each commit scoped to one change, and explain any dataset or model artifact updates in the body. PRs should include purpose, commands run, affected paths, and sample metrics or screenshots when `runs/` outputs change.

## Data & Artifact Hygiene
Large datasets, weights, and generated plots can grow quickly. Avoid committing new files under `runs/` or `models/pretrained/` unless the change explicitly requires them, and document any required custom certificates placed under `docker/certs/` or `.certs/`.
