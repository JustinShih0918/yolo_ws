# Inference Commands

`infer_pipeline.py` shares the exact crop/enhance implementation used to prepare training data.

```bash
python3 scripts/inference/benchmark_pipeline.py pin_f --train-run yolo26n --device 0
python3 scripts/inference/deploy_detect.py pin_f --train-run yolo26n --source image.jpg
```

Benchmark output is written to `runs/<project>/benchmark/`; deployment predictions use `runs/<project>/predict/`.
