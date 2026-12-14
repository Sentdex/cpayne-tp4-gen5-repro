#!/usr/bin/env bash
# run_server.sh — Launch the zero-download, 10 GiB/GPU dummy DeepSeek-V4.1 TP4 reproducer.
# Runs on 4x RTX 5070 (12 GB, with nvidia-open PCIe P2P patch) as well as 4x RTX PRO 6000.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
MODEL_DIR="$SCRIPT_DIR/model"
IMAGE="${VLLM_IMAGE:-ghcr.io/local-inference-lab/vllm:jovian-judgement-beta}"
CONTAINER_NAME="${CONTAINER_NAME:-cpayne-tp4-repro}"

if [[ ! -f "$MODEL_DIR/config.json" || ! -f "$MODEL_DIR/tokenizer.json" ]]; then
  echo "ERROR: Missing $MODEL_DIR/config.json or tokenizer.json" >&2
  exit 1
fi

# 1. Sanity-check 4 GPUs and PCIe topology
GPU_COUNT=$(nvidia-smi --query-gpu=index --format=csv,noheader | wc -l)
if [[ "$GPU_COUNT" -lt 4 ]]; then
  echo "ERROR: Found only $GPU_COUNT GPU(s); this TP4 reproducer requires 4 GPUs." >&2
  exit 1
fi

echo "=== Detected GPUs ==="
nvidia-smi --query-gpu=index,name,pci.bus_id,memory.total,power.limit,pcie.link.gen.current,pcie.link.gen.max --format=csv,noheader

echo ""
echo "=== PCIe Topology (must show PIX/PXB between GPUs, NOT SYS/PHB) ==="
nvidia-smi topo -m | head -n 8

# 2. Pick --gpu-memory-utilization automatically so total VRAM stays ~10.0 GiB/GPU
TOTAL_MIB=$(nvidia-smi -i 0 --query-gpu=memory.total --format=csv,noheader,nounits | tr -d ' ')
if [[ "$TOTAL_MIB" -le 14000 ]]; then
  # 12 GB RTX 5070
  GPU_MEM_UTIL="${GPU_MEM_UTIL:-0.85}"
elif [[ "$TOTAL_MIB" -le 26000 ]]; then
  # 16-24 GB card
  GPU_MEM_UTIL="${GPU_MEM_UTIL:-0.55}"
elif [[ "$TOTAL_MIB" -le 40000 ]]; then
  # 32 GB RTX 5090
  GPU_MEM_UTIL="${GPU_MEM_UTIL:-0.35}"
else
  # 48-96 GB workstation card (e.g. RTX PRO 6000)
  GPU_MEM_UTIL="${GPU_MEM_UTIL:-0.11}"
fi

echo ""
echo "Launching $CONTAINER_NAME (GPU0 VRAM=${TOTAL_MIB} MiB -> --gpu-memory-utilization $GPU_MEM_UTIL)"
echo "Image: $IMAGE"
echo ""
echo "IMPORTANT FOR GEFORCE RTX 5070 / 5090:"
echo "  Stock NVIDIA Linux drivers disable GPU-to-GPU PCIe P2P on GeForce cards."
echo "  Without the open-gpu-kernel-modules P2P patch, NCCL falls back to CPU/SHM,"
echo "  which bypasses switch P2P (equivalent to NCCL_P2P_DISABLE=1) and will NOT wedge."
echo ""

docker rm -f "$CONTAINER_NAME" >/dev/null 2>&1 || true

docker run -d --name "$CONTAINER_NAME" \
  --gpus all --ipc=host \
  --security-opt seccomp=unconfined --security-opt label=disable \
  --ulimit memlock=-1:-1 \
  -p 8000:8000 \
  -v "$MODEL_DIR:/model:ro" \
  -e CUDA_DEVICE_ORDER=PCI_BUS_ID \
  -e NCCL_SOCKET_IFNAME=lo \
  -e NCCL_DEBUG=INFO \
  -e VLLM_ENABLE_PCIE_ALLREDUCE=0 \
  -e VLLM_PCIE_TWOSHOT_ALLREDUCE_MAX_SIZE=off \
  --entrypoint vllm \
  "$IMAGE" \
  serve /model \
  --served-model-name tiny-ds41-5070 \
  --load-format dummy \
  --tensor-parallel-size 4 \
  --max-model-len 4096 \
  --gpu-memory-utilization "$GPU_MEM_UTIL" \
  --max-num-seqs 16 \
  --disable-custom-all-reduce \
  --kernel-config '{"enable_b12x_autotune":false,"enable_flashinfer_autotune":false}' \
  --host 0.0.0.0 --port 8000

echo "Container started: $CONTAINER_NAME"
echo "  Watch logs:   docker logs -f $CONTAINER_NAME"
echo "  Run hammer:   python3 $SCRIPT_DIR/hammer.py"
echo "  Gen4 control: sudo $SCRIPT_DIR/set_pcie_gen.sh gen4   (then re-run hammer.py)"
echo "  Gen5 trigger: sudo $SCRIPT_DIR/set_pcie_gen.sh gen5   (then re-run hammer.py)"
