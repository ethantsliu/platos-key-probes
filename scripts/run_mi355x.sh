#!/usr/bin/env bash
# One-command launcher for an 8x AMD MI355X National Compute Public Research node.
# Uses National Compute's verified ROCm 7.2.4 + PyTorch 2.10 container.
#
# Usage (from the cloned repo on the MI355X node):
#   bash scripts/run_mi355x.sh
#
# Optional overrides:
#   MODELS="qwen3-8b,gemma4-12b,ministral3-8b,olmo3-7b,qwen35-9b" bash scripts/run_mi355x.sh
#   MAX_FACTS=400 bash scripts/run_mi355x.sh   # fast smoke test

set -euo pipefail

REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
IMAGE="${ROCM_IMAGE:-rocm/pytorch:rocm7.2.4_ubuntu24.04_py3.12_pytorch_release_2.10.0}"
MODELS="${MODELS:-qwen3-8b,gemma4-12b,ministral3-8b,olmo3-7b,qwen35-9b}"
BATCH_SIZE="${BATCH_SIZE:-64}"
EXTRA_ARGS=""
if [ -n "${MAX_FACTS:-}" ]; then
  EXTRA_ARGS="--max-facts ${MAX_FACTS}"
fi

DOCKER="docker"
docker info >/dev/null 2>&1 || DOCKER="sudo -n docker"

echo "================================================================"
echo " Plato's Key Probes — 8x AMD MI355X Runner"
echo " Image  : ${IMAGE}"
echo " Models : ${MODELS}"
echo " Repo   : ${REPO_DIR}"
echo " Start  : $(date -u '+%Y-%m-%d %H:%M:%S UTC')"
echo "================================================================"

mkdir -p "${HOME}/hf_cache"
$DOCKER pull "${IMAGE}"

$DOCKER run --rm \
  --name platos-key-probes \
  --device=/dev/kfd --device=/dev/dri \
  --group-add video \
  --security-opt seccomp=unconfined \
  --ipc=host \
  --network=host \
  -e PYTHONUNBUFFERED=1 \
  -e HF_HOME=/workspace/hf_cache \
  -e HF_HUB_ENABLE_HF_TRANSFER=1 \
  -v "${REPO_DIR}:/workspace/repo" \
  -v "${HOME}/hf_cache:/workspace/hf_cache" \
  -w /workspace/repo \
  "${IMAGE}" bash -c "
    set -euo pipefail
    pip install -q --upgrade 'transformers>=5.10' safetensors accelerate huggingface_hub hf_transfer sentencepiece protobuf pillow einops
    pip install -q --no-build-isolation --no-deps -e .
    python -c 'import torch, transformers; print(\"PyTorch:\", torch.__version__, \"GPUs:\", torch.cuda.device_count(), \"Transformers:\", transformers.__version__)'
    python scripts/run_all.py \
      --models '${MODELS}' \
      --cache-dir /workspace/repo/cache \
      --results-dir /workspace/repo/results \
      --batch-size '${BATCH_SIZE}' \
      ${EXTRA_ARGS}
  "

echo "================================================================"
echo " FINISHED at $(date -u '+%Y-%m-%d %H:%M:%S UTC')"
echo " Results saved in: ${REPO_DIR}/results/summary.json"
echo " IMPORTANT: Copy/push results NOW and release the node in Marshall!"
echo "================================================================"
