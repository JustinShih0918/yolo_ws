# Inference Scripts

`deploy_detect.py` runs Ultralytics prediction. `benchmark_pipeline.py` measures preprocessing, model, and full-pipeline throughput. `infer_pipeline.py` contains shared crop-and-detect functions.

```bash
python3 scripts/inference/deploy_detect.py --weights model.pt --source image.jpg
python3 scripts/inference/benchmark_pipeline.py --weights model.pt --source data/raw/session --device 0
```
