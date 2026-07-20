# Training Scripts

Download checkpoints, train a standard detector, then evaluate it.

```bash
python3 scripts/training/download_weights.py
python3 scripts/training/train_yolo.py --dataset pin_f --model models/pretrained/yolo26n.pt --name pin_experiment
python3 scripts/training/validate_yolo.py --dataset pin_f --weights runs/train/pin_experiment/weights/best.pt
python3 scripts/training/test_yolo.py --dataset pin_f --weights runs/train/pin_experiment/weights/best.pt
```

All generated model and evaluation artifacts belong under `runs/`.
