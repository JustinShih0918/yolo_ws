# Preprocessing

`preprocess.py` is both the project batch command and the shared training/inference transform.

```bash
python3 scripts/init_project.py pin_f --names pin
python3 scripts/preprocess/preprocess.py pin_f
python3 scripts/preprocess/preprocess.py pin_f --method region_norm --bbox
python3 scripts/preprocess/preprocess.py pin_f --no-empty-holes
```

It reads `data/pin_f/raw/`, validates all filename metadata, and atomically regenerates `crop/` and `crop_enhance/`. Empty-hole detection is enabled by default: selected bright hole-sized regions are cropped to the same 180x180 geometry and written to both output folders with a name such as `_empty01_x123_y456.png`. Use `--no-empty-holes` to generate only the filename-directed crop.

The default `--empty-ratio 0.1` caps empty crops at `floor(raw image count * 0.1)`. For example, 401 normal raw-derived crops permit at most 40 empty crops. Candidates are selected deterministically with `--empty-seed 42`; change the seed for a different reproducible sample. Projects with fewer than 10 raw images produce no empty crop at the default ratio, so use a larger ratio when needed.

`--bbox` additionally regenerates full-frame previews in `bbox/`; the filename-directed crop is red and selected empty-hole crops are yellow. Detection can be tuned with `--empty-ratio`, `--empty-seed`, `--empty-threshold`, `--empty-min-size`, `--empty-max-size`, `--empty-morph-kernel`, and `--max-empty-per-image`.

Empty-hole crops are YOLO background examples and intentionally have no flat label file. When building a dataset that includes them, review them first and pass `--allow-missing-labels-as-background` to `split_dataset.py`. The option creates the required empty `.txt` files only inside the generated dataset.

The user-adjustable defaults - 180 crop, `(40, 50)` center offset, enhancement parameters, empty-hole ratio and detection parameters, and feature switches - are grouped near the top of the script. Inference imports the same `preprocess()` function so both paths use the same crop and enhancement transformation.
