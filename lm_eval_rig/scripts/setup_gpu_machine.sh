#!/usr/bin/env bash
# One-time setup on a Linux GPU machine (RunPod PyTorch template, or a cluster node).
# Usage:  bash scripts/setup_gpu_machine.sh
set -euo pipefail
cd "$(dirname "$0")/.."

pip install -r requirements.txt

# Hugging Face login: needed for gated repos (Gemma, IN22). Set HF_TOKEN in the pod's environment
# variables, or this will prompt.
if [ -n "${HF_TOKEN:-}" ]; then
  python -c "from huggingface_hub import login; import os; login(token=os.environ['HF_TOKEN'])"
else
  python -c "from huggingface_hub import login; login()"
fi

# Keep downloaded models on the persistent volume if there is one (RunPod: /workspace).
if [ -d /workspace ]; then
  echo 'export HF_HOME=/workspace/hf_cache' >> ~/.bashrc
  echo "HF_HOME set to /workspace/hf_cache (open a new shell or: export HF_HOME=/workspace/hf_cache)"
fi

nvidia-smi --query-gpu=name,memory.total --format=csv
python -m pytest -q -W ignore::DeprecationWarning     # the rig's own tests: should all pass
echo "Setup done. Next: python -m rig.prepare_data ..., then python -m rig.run --dry-run"
