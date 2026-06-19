#!/usr/bin/env bash

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$PROJECT_ROOT"

DATA_ROOT="${DATA_ROOT:-data/ADNI_convert_seq}"
IMG_PATH="${IMG_PATH:-$DATA_ROOT}"
TAB_PATH="${TAB_PATH:-$DATA_ROOT/combine_clip_addSeg.xlsx}"
CAPTION_PATH="${CAPTION_PATH:-data/textcaption_all.jsonl}"
CKPT="${CKPT:-ckpt/BGE_DPM_enc/checkpoint_best-eval.val.auc.ckpt}"

python -m models.BGE_DPM_enc \
  train=false \
  test=true \
  monitor_metric=eval.val.auc \
  save_last=false \
  save_weights_only=true \
  enable_text_encoder=false \
  loss_clip_weight=0.0 \
  loss_dpm_weight=0.0 \
  "checkpoint=${CKPT}" \
  "data_image_path=${IMG_PATH}" \
  "data_tabular_path=${TAB_PATH}" \
  "data_path_caption=${CAPTION_PATH}" \
  "$@"
