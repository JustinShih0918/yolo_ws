# Dataset Scripts

Commands for YOLO-ready folders under `data/<project>/`.

```bash
python3 scripts/dataset/init_project.py pin_f --names pin
python3 scripts/dataset/prepare_dataset.py --dataset pin_f
python3 scripts/dataset/split_dataset.py --dataset pin_f --val-ratio 0.1 --test-ratio 0.1
```

Add `--execute` to destructive import/split commands only after reviewing their dry-run summary. `yolo_project.py` is a shared helper, not a command.
