#!/bin/bash
# gpu_image.sh: eaglet-lut-gpu, the LUT tools image with a CUDA build of torch (same version), so that the LUT
# build's Sentinel-2 cloud masking (OmniCloudMask) runs on the GPU. Needs the NVIDIA driver and the NVIDIA container
# toolkit on this server (step 1 checks). About 3 GB to download, 6 to 8 GB on disk.
#     bash dist/gpu_image.sh
set -uo pipefail

echo "== 1 can Docker use the GPUs?"
nvidia-smi --query-gpu=index,name,memory.used,memory.total,driver_version --format=csv || { echo "no nvidia-smi"; exit 1; }
nvidia-smi | grep -o "CUDA Version: [0-9.]*"
docker run --rm --gpus all eaglet-lut-tools nvidia-smi -L \
    || { echo "Docker cannot reach the GPUs (NVIDIA container toolkit missing?): stay on the CPU"; exit 1; }

echo; echo "== 2 the image"
docker run --rm eaglet-lut-tools python -c "import torch; print('torch in eaglet-lut-tools:', torch.__version__)"
D=$(mktemp -d)
cat > "$D/Dockerfile" <<'DOCKER'
FROM eaglet-lut-tools
RUN V=$(python -c "import torch; print(torch.__version__.split('+')[0])") \
 && TV=$(python -c "import torchvision; print(torchvision.__version__.split('+')[0])" 2> /dev/null || true) \
 && ok=no \
 && pip uninstall -y torch torchvision \
 && for cu in cu130 cu129 cu128 cu126; do \
      if pip install --no-cache-dir --index-url "https://download.pytorch.org/whl/$cu" \
             "torch==$V+$cu" ${TV:+"torchvision==$TV+$cu"}; then ok=yes; break; fi; \
    done \
 && [ "$ok" = yes ] \
 && python -c "import torch; print('torch', torch.__version__, 'CUDA build', torch.version.cuda)"
DOCKER
docker build --no-cache --network host -t eaglet-lut-gpu "$D" || { rm -rf "$D"; echo "build failed"; exit 1; }
rm -rf "$D"

echo; echo "== 3 check"
docker run --rm --gpus all eaglet-lut-gpu python -c "
import torch
print('CUDA available:', torch.cuda.is_available(), '| GPUs:', torch.cuda.device_count(),
      '|', torch.cuda.get_device_name(0) if torch.cuda.is_available() else '', '| torch', torch.__version__)
from omnicloudmask import predict_from_array
print('OmniCloudMask imports')"
docker images eaglet-lut-gpu
