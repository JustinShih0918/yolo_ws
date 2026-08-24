# Inference

## Importable deployment detector

`deploy_detect.py` is a standalone deployment module. The caller supplies an
already-cropped grayscale `uint8` NumPy array; the detector resizes it to
180x180 when necessary, applies the same global stretch used for training,
runs CPU inference, and records one CSV row.

```python
import cv2

from scripts.inference.deploy_detect import PinDetector


crop = cv2.imread("cropped-pin.png", cv2.IMREAD_GRAYSCALE)

with PinDetector(
    "runs/pin_n_0702/train/cpu_pin_n_0702_yolo26n/weights/best.pt",
    "pin_results.csv",
) as detector:
    result = detector.detect("pin_01", crop)

print(result.detected, result.confidence, result.bbox_xyxy)
```

The returned immutable `DetectionResult` contains the caller's `pin_name`, a
detected flag, the highest confidence, and an `(x1, y1, x2, y2)` bounding box
in the 180x180 crop coordinate system. When no pin is detected, confidence and
all box coordinates are `nan`.

The CSV is opened in append mode and flushed after every inference:

```text
pin_name,detected,confidence,bbox_x1,bbox_y1,bbox_x2,bbox_y2
pin_01,True,0.91,10.5,20.5,30.5,40.5
pin_02,False,nan,nan,nan,nan,nan
```

Existing non-empty CSV files must have exactly this header. Use `close()` or a
`with` block to release the file handle.

## Benchmarking

`infer_pipeline.py` retains the repository-integrated raw-frame preprocessing
used by the benchmark command:

```bash
python3 scripts/inference/benchmark_pipeline.py pin_f --train-run yolo26n --device 0
```

Benchmark output is written to `runs/<project>/benchmark/`.
