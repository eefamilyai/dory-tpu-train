#!/bin/bash
# Dory 2.0 TorchTPU bootstrap for a fresh TPU VM (v6e, Ubuntu 22.04 TPU image). Idempotent.
# Run from a clone of this repo on the VM:
#   BUCKET=gs://<your-bucket> bash scripts/bootstrap_vm.sh
# BUCKET is optional: if it holds trainer_state.pt the run resumes from it.
# Draft 2026-12-30: reconstructed from the working VM (requirements-tpu.lock = its exact venv).
set -euo pipefail
REPO=$(cd "$(dirname "$0")/.." && pwd)
HF_BASE=${HF_BASE:-nvidia/NVIDIA-Nemotron-Labs-Dory2.0-4B-BF16}
VENV=${VENV:-$HOME/venv312}
W=${WORKSPACE:-/workspace}
BUCKET=${BUCKET:-}

sudo mkdir -p $W/code $W/out $W/base $W/merged
sudo chown -R "$(whoami)" $W

# Python 3.12 is required: tokamax's TorchTPU ops do not import on 3.11.
command -v uv >/dev/null || curl -LsSf https://astral.sh/uv/install.sh | sh
export PATH=$HOME/.local/bin:$PATH
[ -x $VENV/bin/python ] || uv venv --python 3.12 $VENV
# torch must stay 2.15.0+cpu: torch_tpu 0.3.0 otherwise pulls torch 2.16, whose import fails.
if ! $VENV/bin/python -c "import torch, torch_tpu, jax, tokamax" 2>/dev/null; then
  uv pip install -p $VENV/bin/python --index-url https://pypi.org/simple \
    --extra-index-url https://download.pytorch.org/whl/cpu --index-strategy unsafe-best-match \
    -r $REPO/requirements-tpu.lock
fi

cp $REPO/train/*.py $REPO/train/torchtpu_run.sh $W/code/
chmod +x $W/code/torchtpu_run.sh

if [ -n "$BUCKET" ] && [ ! -s $W/out/trainer_state.pt ]; then
  gcloud storage cp "$BUCKET/trainer_state.pt" $W/out/trainer_state.pt || echo "no trainer_state.pt in $BUCKET: fresh start"
fi

if [ ! -f $W/base/config.json ]; then
  $VENV/bin/python -c "from huggingface_hub import snapshot_download; snapshot_download('$HF_BASE', local_dir='$W/base')"
fi

# /workspace/merged = base model with the trained layers of trainer_state.pt written in
if [ ! -f $W/merged/model.safetensors ]; then
  $VENV/bin/python $REPO/scripts/merge_state.py --base $W/base --state $W/out/trainer_state.pt --out $W/merged
fi
echo BOOTSTRAP_DONE
