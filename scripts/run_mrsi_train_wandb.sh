#!/usr/bin/env bash
set -euo pipefail

GPU_ID="${GPU_ID:-0}"
WANDB_PROJECT="${WANDB_PROJECT:-mifnet}"
WANDB_MODE="${WANDB_MODE:-online}"

CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES="${GPU_ID}" conda run --no-capture-output -n mifnet python -u training/train.py \
  mrsi_xfeat_mifnet_wandb \
  --conf training/configs/xfeat_mrsi_manifest.yaml \
  --wandb \
  --wandb_project "${WANDB_PROJECT}" \
  --wandb_mode "${WANDB_MODE}"
