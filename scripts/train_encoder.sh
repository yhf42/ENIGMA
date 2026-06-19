#!/usr/bin/env bash

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$PROJECT_ROOT"

DATA_ROOT="${DATA_ROOT:-data/ADNI_convert_seq}"
IMG_PATH="${IMG_PATH:-$DATA_ROOT}"
TAB_PATH="${TAB_PATH:-$DATA_ROOT/combine_clip_addSeg.xlsx}"
CAPTION_PATH="${CAPTION_PATH:-data/textcaption_all.jsonl}"

python -m models.BGE_DPM_enc \
  train=true \
  test=true \
  checkpoint="" \
  monitor_metric=eval.val.auc \
  checkpoint_filename=checkpoint_best-eval.val.auc \
  save_last=false \
  save_weights_only=true \
  "data_image_path=${IMG_PATH}" \
  "data_tabular_path=${TAB_PATH}" \
  "data_path_caption=${CAPTION_PATH}" \
  "$@"
