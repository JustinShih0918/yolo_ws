"""Download pretrained Ultralytics checkpoints into the workspace cache."""

from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

_SCRIPTS_DIR = Path(__file__).resolve().parents[1]
if str(_SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPTS_DIR))

from runtime.container_runtime import configure_container_runtime  # noqa: E402


DEFAULT_MODELS = [
    "yolo26n.pt",
    "yolov8n.pt",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Download and cache Ultralytics pretrained weights before training.")
    parser.add_argument(
        "--models",
        nargs="+",
        default=DEFAULT_MODELS,
        help="One or more Ultralytics checkpoint names or paths, e.g. yolo26n.pt yolov8n.pt",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("models/pretrained"),
        help="Directory where resolved checkpoint files will be copied for this workspace.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    runtime = configure_container_runtime(Path(__file__).resolve().parents[2])

    from ultralytics import YOLO

    print(f"YOLO_CONFIG_DIR={runtime['YOLO_CONFIG_DIR']}")
    if runtime["CUSTOM_CA_COUNT"] != "0":
        print(
            f"Loaded {runtime['CUSTOM_CA_COUNT']} custom CA certificate(s); "
            f"bundle path: {runtime['SSL_CERT_FILE']}"
        )
    elif runtime["SSL_CERT_FILE"]:
        print(f"Using system CA bundle via {runtime['SSL_CERT_FILE']}")

    for model_name in args.models:
        print(f"Resolving weights for {model_name}...")
        try:
            model = YOLO(model_name)
        except Exception as exc:
            message = str(exc)
            if "CERTIFICATE_VERIFY_FAILED" in message or "Curl return value 60" in message:
                print(
                    "TLS verification failed while downloading model weights.\n"
                    "If your network uses a corporate/self-signed proxy CA, place the CA certificate as a\n"
                    "`.crt` file under `docker/certs/` in the workspace, then rerun this command."
                )
            raise

        checkpoint_path = getattr(model, "ckpt_path", None)
        if checkpoint_path:
            source_path = Path(checkpoint_path).resolve()
            target_path = output_dir / source_path.name
            if source_path.is_file():
                shutil.copy2(source_path, target_path)
                print(f"Saved {model_name} to {target_path}")
                continue

        print(
            f"Loaded {model_name}, but could not copy a local checkpoint file. "
            "Ultralytics may still have cached it in its default model directory."
        )


if __name__ == "__main__":
    main()
