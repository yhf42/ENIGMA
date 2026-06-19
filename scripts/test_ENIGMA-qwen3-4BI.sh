#!/usr/bin/env bash

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$PROJECT_ROOT"

DATA_ROOT="${DATA_ROOT:-data/ADNI_convert_seq}"
TAB_PATH="${TAB_PATH:-$DATA_ROOT/combine_clip_addSeg.xlsx}"
ENCODER_CKPT="${ENCODER_CKPT:-ckpt/BGE_DPM_enc/checkpoint_best-eval.val.auc.ckpt}"
ADAPTER_CKPT="${ADAPTER_CKPT:-ckpt/ENIGMA-qwen3-4BI/ckpt-best.val.auc}"
MODEL_NAME="${MODEL_NAME:-Qwen/Qwen3-4B-Instruct-2507}"

python -m mlm.test \
  --config-name mlm_qwen3_cls \
  "model.name_or_path=$MODEL_NAME" \
  "infer.adapters=$ADAPTER_CKPT" \
  "mm.encoder_ckpt=$ENCODER_CKPT" \
  "data.data_image_path=$DATA_ROOT" \
  "data.data_tabular_path=$TAB_PATH" \
  "data.qa_train=data/train_r1234.jsonl" \
  "data.qa_val=data/validation_r1234.jsonl" \
  "data.qa_test=data/test_r1234.jsonl" \
  "data.test_jsonl=data/test_r1234.jsonl" \
  "test.dataset_split=test" \
  "infer.result_path=outputs/ENIGMA-qwen3-4BI/infer_result.jsonl" \
  "test.metrics_output_path=outputs/ENIGMA-qwen3-4BI/test_metrics.csv" \
  "wandb.enable=false" \
  "$@"
