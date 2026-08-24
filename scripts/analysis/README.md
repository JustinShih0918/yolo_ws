# Detection Box Analysis

These commands visualize and compare the green CV-result box rendered in an
experiment image with the YOLO box recorded in `detect_results.csv`. Run them
inside the workspace container from `/workspace`.

N and F are different pin populations, so run and interpret them independently:

```bash
python3 scripts/analysis/draw_detection_boxes.py experiments/N
python3 scripts/analysis/analyze_detection_boxes.py experiments/N

python3 scripts/analysis/draw_detection_boxes.py experiments/F
python3 scripts/analysis/analyze_detection_boxes.py experiments/F
```

Both commands recursively match each CSV `pin_name` to one image stem. Use
`--csv-path`, `--images-dir`, or `--output-dir` to override the conventional
paths. Source images are never modified. Each command stages and atomically
replaces only its own generated output directory.

## Coordinates

The filename `cx` and `cy` values identify the input center and the exact center
of the 180x180 model crop; they are not the CV-result center, and no
preprocessing offset is applied. For a crop-local YOLO box, the global
coordinates are:

```text
crop_left = cx - 90
crop_top  = cy - 90
global_xyxy = local_xyxy + (crop_left, crop_top)
```

The blue rectangle in the source JPEG is an input ROI. The green rectangle is
the CV-result bbox and the green cross marks its center. Analysis segments the
green overlay, selects its rectangular connected component, and recovers each
edge at the center of the rendered stroke. The recovered global box is shifted
by `(crop_left, crop_top)` into the same 180x180 local coordinates as YOLO
before center, size, area, and IoU metrics are calculated. Filename `w` and `h`
are not used as the CV-result bbox.

## Visualization output

`model_bbox_visuals/full/` contains full-size JPEG copies with a thin yellow
crop boundary and a labeled magenta YOLO box. `model_bbox_visuals/crop/`
contains 4x enlarged PNG views of the exact 180x180 source crop. Missed rows are
retained and labeled `YOLO: NO DETECTION` in red.

## Analysis output

`bbox_analysis/metrics.csv` contains one row per source image. Detected rows
include signed edge and center deltas, center distance, size and area deltas,
intersection/union, IoU, and symmetric region difference. Missed rows keep the
CV geometry while model-specific fields remain blank.

`bbox_analysis/summary.json` records detection counts/rate and population
statistics (`mean`, `median`, `std`, `min`, `max`, `p05`, and `p95`) over
detected rows only. The standard deviation is the population standard
deviation. `bbox_analysis/plots/` contains center-offset, metric-distribution,
and confidence-versus-agreement plots.
