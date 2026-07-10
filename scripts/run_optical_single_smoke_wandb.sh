#!/usr/bin/env bash
set -euo pipefail

GPU_ID="${GPU_ID:-0}"
WANDB_PROJECT="${WANDB_PROJECT:-mifnet}"
WANDB_MODE="${WANDB_MODE:-offline}"

CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES="${GPU_ID}" conda run -n mifnet python training/train.py \
  optical_single_smoke_wandb \
  --conf training/configs/xfeat_optical_single_manifest.yaml \
  --wandb \
  --wandb_project "${WANDB_PROJECT}" \
  --wandb_mode "${WANDB_MODE}" \
  data.train_size=8 \
  data.val_size=4 \
  data_val.train_size=8 \
  data_val.val_size=4 \
  train.epochs=1 \
  train.log_every_iter=1 \
  train.eval_every_iter=1 \
  train.save_every_iter=4 \
  train.test_every_epoch=999
