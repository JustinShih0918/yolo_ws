# Repository Guidelines

## Project Structure

This workspace is organized around project-oriented YOLO workflow scripts rather than a Python package. Run commands inside the Docker container from `/workspace`.

Each project owns its complete lifecycle:

- `data/<project>/raw/` — untouched source camera frames; never write or delete these from processing commands.
- `data/<project>/{crop,crop_enhance}/` — generated preprocessing outputs.
- `data/<project>/labels/` — manually placed flat YOLO label text files.
- `data/<project>/dataset/{train,val,test}/{images,labels}/` — generated training splits with `data.yaml` and `manifest.json`.
- `runs/<project>/{train,test,eval,benchmark}/` — project-owned model and evaluation artifacts.

Use `scripts/init_project.py` to create projects. `scripts/workflow.py` is the internal source of truth for paths and metadata.

## Build, Test, and Development Commands

```powershell
docker compose -f docker\compose.yaml up -d --build
docker exec -it yolo_ws /bin/bash
```

```bash
python3 scripts/init_project.py pin_project --names pin
python3 scripts/preprocess/preprocess.py pin_project  # includes empty-hole background crops by default
python3 scripts/dataset/split_dataset.py pin_project --image-type crop
python3 scripts/dataset/split_dataset.py pin_project --image-type crop --execute
python3 scripts/training/train_yolo.py pin_project --model models/pretrained/yolo26n.pt --name experiment
python3 scripts/training/validate_yolo.py pin_project --train-run experiment
python3 scripts/training/test_yolo.py pin_project --train-run experiment
python3 -m unittest discover -s tests -v
```

Dataset mix, split, and type-change commands are dry runs unless `--execute` is supplied.

## Coding Style

Use 4-space indentation, `from __future__ import annotations`, public type hints, and `pathlib.Path`. Use `snake_case` for modules/functions/CLI flags, `UPPER_SNAKE_CASE` for constants, and `PascalCase` for dataclasses. Keep user-adjustable defaults grouped near the top of each command.

## Testing Guidelines

Run the standard-library workflow tests plus syntax/CLI smoke tests. For preprocessing or inference changes, run the image fixture and relevant command inside the container where OpenCV, Pillow, and Ultralytics are installed. Report exact commands, before/after counts, and metrics when generated artifacts change.

## Data and Artifact Hygiene

`raw/` is source material. Dataset splits and preprocessing outputs are generated and may be atomically replaced only by their owning commands. Do not commit new files under `data/`, `runs/`, or `models/pretrained/` unless explicitly requested. Document custom certificates placed under `docker/certs/`.

## Commits and Pull Requests

Use short imperative subjects, keep commits scoped, and include purpose, commands run, affected paths, and sample counts, metrics, or screenshots when generated outputs change.
