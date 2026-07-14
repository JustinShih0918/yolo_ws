#!/bin/bash
set -e

if [ "$ULTRALYTICS" != "YES" ] && [ "$ULTRALYTICS" != "yes" ] && [ "$ULTRALYTICS" != "y" ] && [ "$ULTRALYTICS" != "Y" ]; then
    echo "Skipping Ultralytics installation (set ULTRALYTICS to YES/yes/y/Y to enable)"
    exit 0
fi

echo "Installing Python dependencies for Ultralytics and Roboflow"

sudo apt-get update && sudo apt-get install -y \
    libgl1 \
    libglib2.0-0 \
    libsm6 \
    libxext6 \
    libxrender1 \
    && sudo rm -rf /var/lib/apt/lists/*

python3 -m pip install --upgrade pip setuptools wheel

case "$PYTORCH_INDEX_URL" in
    "")
        python3 -m pip install torch torchvision torchaudio
        ;;
    YES|yes|Y|y)
        echo "Ignoring toggle-like PYTORCH_INDEX_URL value '$PYTORCH_INDEX_URL'; using the default package index"
        python3 -m pip install torch torchvision torchaudio
        ;;
    http://*|https://*)
        python3 -m pip install torch torchvision torchaudio --index-url "$PYTORCH_INDEX_URL"
        ;;
    *)
        echo "Invalid PYTORCH_INDEX_URL: '$PYTORCH_INDEX_URL'. Use an empty value or an http(s) URL." >&2
        exit 1
        ;;
esac

python3 -m pip install \
    tqdm \
    'numpy<2' \
    'ultralytics>=8.0.0' \
    roboflow \
    pillow

# Ensure OpenCV has GUI support if a user needs local previews inside the container.
# Some dependency chains pull in headless wheels.
python3 -m pip uninstall -y opencv-python-headless opencv-contrib-python-headless || true
python3 -m pip install --upgrade --force-reinstall opencv-python
python3 -m pip install --force-reinstall 'numpy<2'

echo "Ultralytics installation completed successfully!"
