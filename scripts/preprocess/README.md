# scripts/preprocess/

## What this is

A small Python computer-vision workflow for a "pin-into-hole" inspection task. Given raw grayscale camera frames of holes, it produces fixed-size, brightness-normalized crops centered on each hole. These crops are what the YOLO models in this workspace are actually trained and run on (see `data/pin_f_0706_enhance` vs `data/pin_f_0706_original`) — `preprocess()` is the exact same transform used at training time and at inference time, so both paths see bitwise-identical inputs.

This was originally a standalone workspace (`cv_ws`) with its own git history; it has been folded into `yolo_ws` with its raw/output folders relocated under the shared `data/` tree (see below).

## Commands

Run with the workspace's Python (inside the Docker container — `opencv-python`, `numpy`, `Pillow` are already installed there):

```bash
# Scaffold data/raw/<project>/ and data/processed/<project>/ for a new project
python3 scripts/preprocess/init_project.py <project>

# Build the training set: writes data/processed/<project>/preprocessed/{raw,<method>}/
python3 scripts/preprocess/preprocess.py <project>
python3 scripts/preprocess/preprocess.py <project> --method region_norm

# Preview all brightening methods side by side (data/processed/<project>/preprocess_preview/)
python3 scripts/preprocess/preprocess.py <project> --preview

# Mine empty-hole negatives from raw frames (data/processed/<project>/empty/)
python3 scripts/preprocess/detect_empty_holes.py <project>

# Draw the crop region + hole center over brightened full frames (data/processed/<project>/box/)
python3 scripts/preprocess/draw_filename_boxes.py <project>

# Assemble the final train/val/test split (data/processed/<project>/dataset/)
python3 scripts/preprocess/build_dataset.py <project>

# Syntax smoke test (there is no formal test suite)
python3 -m py_compile scripts/preprocess/*.py
```

Dependencies: `opencv-python` (cv2), `numpy`, `Pillow` (PIL) — already installed by `docker/modules/install_ultralytics.sh`.

## Architecture

`preprocess.py` is the core; the other scripts import from it.

- **`init_project.py`** — the source of truth for the per-project folder convention. `project_paths(name)` returns `(data/raw/<name>, data/processed/<name>)`; every other script imports this so paths stay consistent.

- **`preprocess.py`** — both a CLI batch tool and an importable library, deliberately. `preprocess(image_gray, cx, cy, method)` is the single shared train/infer entry point: it does a fixed crop then a named brightening pass. The whole point of keeping crop + brightening in one function is that **training and edge inference must see bitwise-identical inputs** — change the transform here and both paths change together.

- **`detect_empty_holes.py`** — mines negative/background samples (empty holes are bright; occupied holes are dark) from raw frames, for use as YOLO negatives.

- **`build_dataset.py`** — assembles the final train/val/test split from `preprocessed/` (occupied) + `empty/` (empty) crops into `data/processed/<project>/dataset/`, with a `manifest.csv`.

- **`draw_filename_boxes.py`** — a debugging/visualization tool that brightens full frames and overlays the crop window and hole center, to sanity-check the offset/crop geometry.

- **`scripts/infer_pipeline.py`** (one level up, not in this folder) — the shared crop+enhance+detect inference entry point that reuses `preprocess()` from here plus a loaded YOLO model. Used by `scripts/benchmark_pipeline.py`.

### Key domain concepts (these tie the scripts together)

- **Filename metadata.** Source images encode everything in the filename, parsed by `FILENAME_PATTERN` / `parse_center()` in `preprocess.py`: `<date>_<time>_<micro>_x<X>_y<Y>_w<W>_h<H>_needle<N>_hole<N>`. The `(x, y)` is the detected **needle** center, not the hole.
- **Center offset.** The hole sits a fixed offset from the needle marker, so `resolve_crop_center()` adds `CENTER_OFFSET_X/Y` (40, 50) before cropping. At inference the detector supplies `(x, y)` and the same offset must be applied — this is why the constant lives in `preprocess.py` and is imported elsewhere.
- **Fixed crop.** `crop_fixed()` always returns exactly `CROP_SIZE` (180x180), edge-replicating (padding) when the hole is near a border so the hole stays centered.
- **Brightening methods** live in the `ENHANCERS` registry (`region_norm`, `gamma`, `global_stretch`, `clahe`); `DEFAULT_METHOD` is `global_stretch`. The CLI `--method` and the `--preview` strip both iterate this same registry — add a new method by adding one function and one registry entry. `region_norm` is the notable one: it takes contrast-stretch percentiles from only the central hole patch (`_central_patch`), not the ~95%-black surround.

### Data / output convention

- `data/raw/<project>/` is **read-only source material** — never write or delete there.
- All generated artifacts go under `data/processed/<project>/` (`preprocessed/`, `preprocess_preview/`, `box/`, `empty/`, `dataset/`).
- Both `data/raw/` and `data/processed/` are gitignored (via the root `data/` ignore rule), so generated files never get committed.

## Conventions

- PEP 8, 4-space indent, `snake_case`, `from __future__ import annotations` with modern type hints. Small single-purpose helpers; keep new files ASCII unless the file already has non-ASCII.
- When adding a script that operates on a project, follow the existing pattern: import `project_paths` from `init_project`, take a `project` positional arg, and error out pointing the user to `init_project.py` if the data folder is missing.
