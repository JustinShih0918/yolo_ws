# Script Categories

Run commands from `/workspace` inside the Docker container.

| Command/category | Purpose |
|---|---|
| `init_project.py` | Create one project's complete data and run layout. |
| [`preprocess/`](preprocess/README.md) | Produce normal and empty-hole crops, enhanced crops, and optional crop-window previews. |
| [`dataset/`](dataset/README.md) | Randomly split, mix, and switch project image types. |
| [`training/`](training/README.md) | Download weights, train, validate, and test detectors. |
| [`inference/`](inference/README.md) | Deploy and benchmark the shared preprocessing/detection pipeline. |

`workflow.py` is the shared internal path, metadata, atomic-install, and container-environment helper.
