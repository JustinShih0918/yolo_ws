# YOLO Training Guide

This project is intended to run inside the Linux container with the workspace mounted at:

```text
/workspace
```

## Project structure

Use this dataset layout, with an optional project-name folder so multiple datasets can live side by side:

```text
data/
  <project>/          # e.g. pin_f — pass it as --dataset <project>
    train/
      images/
      labels/
    val/
      images/
      labels/
    test/
      images/
      labels/
```

Every script accepts `--dataset <project>` to select `data/<project>/...`. When it is
given, the generated config is written to `data/<project>/dataset.yaml`. Omit
`--dataset` to keep the legacy flat `data/{train,val,test}` layout with `dataset.yaml`
at the workspace root.

### Two YAML files, one source of truth

Each dataset has two config files with different roles — do not confuse them:

| File | Who writes it | Purpose |
|------|---------------|---------|
| `data/<project>/data.yaml` | **You** (hand-edit) | Class metadata. Set `nc` and `names` here. |
| `data/<project>/dataset.yaml` | `prepare_dataset.py` (auto) | The config Ultralytics trains on. **Do not edit** — it is regenerated. |

`prepare_dataset.py` reads the class `names` from `data/<project>/data.yaml` and copies
them into the generated `dataset.yaml`. So to rename or add a class, edit `data.yaml`
and re-run `prepare_dataset.py`. The generated `dataset.yaml` looks like:

```yaml
path: .
train: data/<project>/train/images
val: data/<project>/val/images
test: data/<project>/test/images
nc: 1
names:
  0: pin
```

> **Pitfall:** keep exactly one `data.yaml` per dataset, at `data/<project>/data.yaml`.
> A CVAT/Roboflow export ships its own `data.yaml`; if it lands somewhere else (e.g.
> `data/<project>/train/data.yaml`) it becomes a stray, conflicting source of class
> names. Delete the stray and put the correct `names` in the top-level `data.yaml`.
> Also make sure you actually replaced the scaffold default (`class_0`) with your real
> class name — an unedited `data.yaml` will silently train on `class_0`.

## Container workflow

Start the container from Windows PowerShell:

```powershell
docker compose -f docker\compose.yaml up -d --build
docker exec -it yolo_ws /bin/bash
```

All remaining commands below are meant to run inside the container from `/workspace`.

## Commands

Create the folder structure for a new project (makes
`data/<project>/{train,val,test}/{images,labels}` and a starter `data.yaml`):

```bash
python3 scripts/dataset/init_project.py pin_f --names pin
```

Then drop your images and YOLO label `.txt` files into the matching
`data/pin_f/<split>/{images,labels}` folders.

Refresh `dataset.yaml` from the current folder layout (add `--dataset <project>` to
target `data/<project>`):

```bash
python3 scripts/dataset/prepare_dataset.py --dataset pin_f
```

If some images are background samples (no objects) and therefore have no label file,
add `--fill-background-labels` to write an empty `.txt` label for each unpaired image.
An empty label file is how YOLO marks an image as background. Run this before
splitting so `split_dataset.py` finds a label for every image:

```bash
python3 scripts/dataset/prepare_dataset.py --dataset pin_f --fill-background-labels
```

Split a prepared training set into validation and test sets:

```bash
python3 scripts/dataset/split_dataset.py --dataset pin_f --val-ratio 0.1 --test-ratio 0.1
python3 scripts/dataset/split_dataset.py --dataset pin_f --val-ratio 0.1 --test-ratio 0.1 --execute
python3 scripts/dataset/prepare_dataset.py --dataset pin_f
```

The first command is a **dry run** — it only prints the plan and moves nothing.
`split_dataset.py` requires `--execute` to actually move paired files from
`data/<project>/train` into `val` and `test`. If you skip `--execute`, everything
stays in `train/` and `val`/`test` will still show `0 images`.

`split_dataset.py` also requires every train image to have a matching label file. If
some images are background samples with no objects, give them empty label files first
(see below), otherwise the split fails with `Missing label for train image: ...`.

Import a CVAT YOLO export after you place or locate the raw images:

```bash
python3 scripts/dataset/import_cvat_yolo.py --dataset pin_f --export-root tmp --images-source /path/to/raw/images --execute
python3 scripts/dataset/prepare_dataset.py --dataset pin_f
```

If the export intentionally includes background images with no objects, you can write empty label files for them during import:

```bash
python3 scripts/dataset/import_cvat_yolo.py --dataset pin_f --export-root tmp --images-source /path/to/raw/images --execute --write-empty-labels-for-missing
```

Download pretrained weights:

```bash
python3 scripts/training/download_weights.py
```

Download specific checkpoints:

```bash
python3 scripts/training/download_weights.py --models yolo26n.pt yolov8n.pt yolov8s.pt
```

Downloaded checkpoints are copied into:

```text
models/
  pretrained/
```

Train with YOLO26:

```bash
python3 scripts/training/train_yolo.py --dataset pin_f --model models/pretrained/yolo26n.pt --epochs 100 --imgsz 192 --batch 16 --name pin_experiment
```

Train with YOLOv8:

```bash
python3 scripts/training/train_yolo.py --dataset pin_f --model models/pretrained/yolov8n.pt --epochs 100 --imgsz 192 --batch 16 --name pin_v8_experiment
```

Validate (use the same `--imgsz` you trained with, or detections collapse). By
default the results are written next to the model, at
`runs/train/pin_experiment/val`:

```bash
python3 scripts/training/validate_yolo.py --dataset pin_f --weights runs/train/pin_experiment/weights/best.pt --imgsz 192
```

Test (results land in `runs/train/pin_experiment/test`):

```bash
python3 scripts/training/test_yolo.py --dataset pin_f --weights runs/train/pin_experiment/weights/best.pt --imgsz 192
```

Override the output location with `--project`/`--name` if you want them elsewhere.

## Notes

- Use `python3` inside the container.
- Run commands from `/workspace`.
- If your network requires a custom CA certificate, place it at `docker/certs/<name>.crt` or `certs/<name>.crt`. The container runtime merges it into `/workspace/.certs/ca-certificates.crt` and exports `SSL_CERT_FILE`, `REQUESTS_CA_BUNDLE`, `CURL_CA_BUNDLE`, and `NODE_EXTRA_CA_CERTS` for tools such as Python, `curl`, and `claude`.

下禮拜三提規格
