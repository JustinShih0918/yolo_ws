# Dataset Commands

All commands take a project name and default to a read-only validation summary. Add `--execute` only after reviewing it.

```bash
python3 scripts/dataset/split_dataset.py pin_f --image-type crop
python3 scripts/dataset/split_dataset.py pin_f --image-type crop --execute

python3 scripts/dataset/mix_dataset.py pin_mix pin_f pin_n
python3 scripts/dataset/mix_dataset.py pin_mix pin_f pin_n --execute
python3 scripts/dataset/mix_dataset.py pin_mix pin_f pin_n --ratios 0.1 0.2 --seed 42 --execute

python3 scripts/dataset/partition_project.py pin_f 500
python3 scripts/dataset/partition_project.py pin_f 500 --execute

python3 scripts/dataset/change_data_type.py pin_f crop_enhance
python3 scripts/dataset/change_data_type.py pin_f crop_enhance --execute
```

Splitting uses a seeded shuffle, copies paired images/labels into `data/<project>/dataset/`, and records the exact assignment in `manifest.json`. Mixing requires an initialized empty destination and rejects class or filename conflicts. Use `--ratios` to provide one sampling fraction per source in the same order; sampling is deterministic with `--seed`, and omitting ratios copies every source file. Files sharing a stem are sampled together so raw images, crops, enhancements, and labels remain aligned.

Partitioning creates initialized `<project>_part1` through `<project>_partN` projects, placing at most the requested number of unique image stems in each part. Stems are collected across `raw/`, `crop/`, and `crop_enhance/`, so crop-only empty/background samples are included. Images are ordered by filename, matching raw/crop/enhancement/label files stay together, the source project is unchanged, and existing destination projects are never replaced. Image-type changes preserve split membership and labels while validating label geometry.
