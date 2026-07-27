# Training Commands

```bash
python3 scripts/training/download_weights.py
python3 scripts/training/train_yolo.py pin_f --model models/pretrained/yolo26n.pt --name yolo26n
python3 scripts/training/validate_yolo.py pin_f --train-run yolo26n
python3 scripts/training/test_yolo.py pin_f --train-run yolo26n
python3 scripts/training/test_yolo.py pin_f --train-run yolo26n --target-project pin_n --image-type crop_enhance
```

Models and results remain under their owning project: `runs/<project>/{train,eval,test}/`. Repeat `--target-project` to combine multiple compatible target projects in one cross-project test.
