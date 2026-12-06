#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"

python -m pip install 'setuptools>=70,<81' wheel ninja packaging
python -m pip install torch==2.10.0 torchvision==0.25.0 torchaudio==2.10.0 \
  --index-url https://download.pytorch.org/whl/cu128
python -m pip install -e '.[vllm]' \
  accelerate==1.13.0 datasets==4.6.1 'ray[default]==2.54.0' \
  transformers==4.57.6 tensordict==0.6.2 torchdata==0.11.0 xformers==0.0.34
python -m pip install flash-attn==2.8.3 --no-build-isolation
python -m pip check
