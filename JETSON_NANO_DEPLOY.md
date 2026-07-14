# Jetson Nano Deployment

This guide is for running the trained YOLO model on a Jetson Nano with JetPack
4.6.x / L4T R32.x. Keep Nano deployment separate from the desktop training
container because Jetson Nano is tied to the older JetPack 4 software stack.

## Compatibility Summary

Jetson Nano is a legacy target. The GPU libraries come from the JetPack host and
are mounted into the container by the NVIDIA runtime, so the container base image
must stay aligned with L4T R32.x.

Use this Nano container for inference only:

- Host: Jetson Nano, JetPack 4.6.x / L4T R32.x
- Base image: `nvcr.io/nvidia/l4t-pytorch:r32.7.1-pth1.10-py3`
- Runtime: NVIDIA container runtime on Jetson
- Ultralytics install: disabled by default

Modern Ultralytics releases require a newer Python/PyTorch stack than JetPack 4
can comfortably provide. The Nano image therefore builds as a JetPack-aligned
runtime base by default. Export on the desktop and deploy an optimized format
such as ONNX or TensorRT.

## Build On The Jetson Nano

Run these commands on the Jetson Nano from the repository root:

```bash
docker-compose -f docker/compose.jetson-nano.yaml build
docker-compose -f docker/compose.jetson-nano.yaml up -d
docker exec -it yolo_nano /bin/bash
```

Check that CUDA is visible to PyTorch:

```bash
python3 - <<'PY'
import torch
print("torch:", torch.__version__)
print("cuda:", torch.cuda.is_available())
print("device:", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu")
PY
```

## Run Inference

Direct `.pt` inference with `scripts/deploy_detect.py` requires Ultralytics and
is not the recommended path on Jetson Nano / JetPack 4. Prefer exporting on the
desktop and running ONNX/TensorRT on Nano.

For reference, the desktop-side `.pt` command is:

```bash
python3 scripts/deploy_detect.py \
  --weights runs/detect/runs/train/mix_02_07/weights/best.pt \
  --source data/mix_02_07/test/images \
  --imgsz 192 \
  --device 0 \
  --project runs/deploy \
  --name nano_test
```

For a USB camera, uncomment `/dev/video0` in
`docker/compose.jetson-nano.yaml`, rebuild/restart the container, then run:

```bash
python3 scripts/deploy_detect.py \
  --weights runs/detect/runs/train/mix_02_07/weights/best.pt \
  --source 0 \
  --imgsz 192 \
  --device 0 \
  --project runs/deploy \
  --name nano_camera
```

## Practical Deployment Path

Recommended workflow:

1. Train on the Ryzen machine using the existing desktop container.
2. Copy or sync the repository to the Jetson Nano.
3. Build `docker/compose.jetson-nano.yaml` on the Nano.
4. Try `.pt` inference with `scripts/deploy_detect.py`.
5. If `.pt` inference fails because the model needs a newer Ultralytics stack,
   export from the desktop and move the optimized artifact to Nano.

For Jetson Nano, keep `imgsz` small. Your current `192` setting is a good fit.
Avoid using the Nano as the primary training machine.

## Common Issues

If `torch.cuda.is_available()` is `False`, first check whether Docker is using
the NVIDIA runtime by default:

```bash
docker info | grep -i "Default Runtime"
docker info | grep -i "Runtimes"
```

If the default runtime is not `nvidia`, `docker-compose` on older Jetson Nano
images may not support the `runtime:` service key. In that case build with
compose, then start the container manually:

```bash
docker-compose -f docker/compose.jetson-nano.yaml build
docker run --runtime nvidia -it --rm \
  --network host \
  --shm-size 1g \
  -e NVIDIA_VISIBLE_DEVICES=all \
  -e NVIDIA_DRIVER_CAPABILITIES=compute,utility \
  -e YOLO_CONFIG_DIR=/workspace/.config/Ultralytics \
  -e MPLCONFIGDIR=/workspace/.config/matplotlib \
  -v "$PWD":/workspace \
  -w /workspace \
  --name yolo_nano \
  yolo-ws:jetson-nano \
  /bin/bash
```

If you explicitly try to install Ultralytics and pip says `from versions: none`,
the container Python is too old for the requested Ultralytics release. Rebuild
with the default Nano-compatible setting:

```bash
INSTALL_ULTRALYTICS=NO docker-compose -f docker/compose.jetson-nano.yaml build
```

Then use the container as a JetPack-aligned base for ONNX/TensorRT deployment.

If the model fails to load with an Ultralytics version error, the checkpoint was
created by a newer YOLO release than Nano's JetPack 4 stack can run directly.
That is the point where ONNX/TensorRT export becomes the cleaner path.
