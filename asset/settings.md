# Experiment Settings

## Encoder Training Settings

The model is trained on longitudinal ADNI image-tabular sequences. Each sample contains observed brain MRI volumes, tabular clinical variables, static metadata, observation/query timestamps, and text captions from `data/textcaption_all.jsonl`. The pre-training dataset uses `TextTimeSeqImgTabDataset`, `seq_len=4`, `num_cls=3`, and the variable set `USE_PRETRAINED_VARIABLES_NO_MRI`; age is processed with `process_age=TS`.

Main training configuration:

```yaml
seed: 2025
precision: bf16-mixed
max_epochs: 100
batch_size: 16
num_workers: 16
grad_accum_steps: 1
val_check_interval: 0.5
check_val_every_n_epoch: 1
limit_train_batches: 1.0
limit_val_batches: 1.0
limit_test_batches: 1.0
```

Network configuration:

```yaml
model: vit-b
in_channels: 1
input_size: 128
drop_rate: 0.5
input_fn: patch_token
graph_cl_token: true
graph_in_dim: 512
graph_latent_dim: 256
graph_layers: 4
graph_num_heads: 4
graph_init_query_fn: learnable
graph_embd_dropout: 0.0
graph_edge_dropout: 0.3
```

DPM memory and routing configuration:

```yaml
pmn_d_proto: 512
pmn_memory_len: 64
pmn_text_dim: 768
pmn_tau_route: 1.5
pmn_conf_temperature: 0.1
pmn_entropy_thres: 0.9
pmn_use_time_encoding: true
pmn_w_swav: 1.0
pmn_w_txt: 1.0
pmn_m_ratio: 0.25
pmn_w_gate_budget: 0.01
pmn_w_gate_sharp: 0.01
pmn_use_text_memory: true
```

Training objectives:

```yaml
loss_dict: [loss_cls, loss_clip, loss_pmn]
loss_cls_weight: 1.0
loss_clip_weight: 2.0
loss_pmn_weight: 1.0
clip_text_fn: bioMedCLIP
clip_input_fn: cls
temperature: 0.07
lambda_0: 0.5
```

Optimization:

```yaml
optimizer: AdamW
lr: 3.0e-5
weight_decay: 1.0e-4
scheduler: LinearWarmupCosineAnnealingLR
warmup_epochs: 10
```

Validation and checkpointing:

```yaml
checkpoint_callback: ModelCheckpoint
monitor: eval.val.auc
mode: max
save_top_k: 1
save_last: false
```

The reported best encoder result is taken from the checkpoint with the best AUC performance on the validation dataset. Early stopping is applied with an `EarlyStopping` callback: validation AUC is monitored through `eval.val.auc` and training stops when metric fail to improve for the configured patience window.

```yaml
early_stopping_callback: EarlyStopping
monitor_auc: eval.val.auc
mode: max
patience_auc: 40
min_delta_auc: 1.0e-4
```

During training, text embeddings are passed to DPM memory construction. During validation and testing, `x_text` is not passed, so evaluation uses the learned memory stored in the checkpoint. The encoder is selected by the best validation AUC and then reused as the frozen/pre-trained encoder for downstream SFT for ENIGMA.

## MLM Training Settings

The default MLM model is ENIGMA-qwen3-4BI. It uses `Qwen/Qwen3-4B-Instruct-2507` as the language backbone, a frozen BGE-DPM encoder checkpoint, DPM population-memory tokens, LoRA tuning, and a task-specific classification head for 3 class disease forecasting.

Encoder checkpoint:
`ckpt/BGE_DPM_enc/checkpoint_best-eval.val.auc.ckpt`

Primary MLM checkpoint:
`ckpt/ENIGMA-qwen3-4BI/ckpt-best.val.auc`

Primary MLM config:
`configs/mlm_qwen3_cls.yaml`

Model configuration:

```yaml
model: Qwen/Qwen3-4B-Instruct-2507
model_type: mmgrats_qwen_pmn_cls
template: mmgrats_pmn_cls
train_type: lora
lora_rank: 64
lora_alpha: 128
lora_dropout: 0.05
target_modules: all-linear
```

Multimodal configuration:

```yaml
encoder_ckpt: ckpt/BGE_DPM_enc/checkpoint_best-eval.val.auc.ckpt
enc_output_fn: query
use_encoder_cls_token: false
projector_fn: mlp
task_type: cls
cls_num_layers: 2
cls_hidden_dim: 128
cls_num_classes: 3
cls_time_gap_enc: true
compute_cls_loss_fn: focal
lm_loss_weight: 1.0
cls_loss_weight: 0.5
pmn_use_text_memory: true
```

Data and prompt configuration:

```yaml
qa_train: data/train_r1234.jsonl
qa_val: data/validation_r1234.jsonl
qa_test: data/test_r1234.jsonl
data_image_path: ${ENIGMA_DATA_ROOT}
data_tabular_path: ${ENIGMA_DATA_ROOT}/combine_clip_addSeg.xlsx
instruction_pattern: [json_out, R2, R3, R4]
instruction_path: data/instruction_task.json
apply_prepare_fn: determine_add
use_variables_name: USE_PRETRAINED_VARIABLES_NO_MRI
```
The validation split must use `validation_r1234.jsonl`, and the test split must use `test_r1234.jsonl`.

Training configuration:

```yaml
seed: 2025
num_train_epochs: 6
per_device_train_batch_size: 4
per_device_eval_batch_size: 8
gradient_accumulation_steps: 1
learning_rate: 3.0e-5
weight_decay: 0.01
warmup_ratio: 0.05
lr_scheduler_type: cosine_with_min_lr
lr_scheduler_kwargs: '{"min_lr": 1e-6}'
torch_dtype: bfloat16
val_check_steps: 100
dataset_shuffle: true
val_dataset_shuffle: false
img_tab_aug: true
save_strategy: steps
save_steps: 500
save_total_limit: 1
create_checkpoint_symlink: false
```

Stage setting:

```yaml
stage1_steps: 200
stage1_trainable: [projector/lora]
stage2_trainable: [projector/lora/cls_head]
```

Validation and checkpointing:

```yaml
validation_dataset: data/validation_r1234.jsonl
test_dataset: data/test_r1234.jsonl
monitor: validation_auc
mode: max
checkpoint_name: ckpt-best.val.auc
save_metric_value_in_name: false
```

Inference and test configuration:

```yaml
environment: ms-swift
adapter: ckpt/ENIGMA-qwen3-4BI/ckpt-best.val.auc
dataset_split: test
two_stage_cls: true
torch_dtype: bfloat16
max_new_tokens: 768
max_batch_size: 8
compute_metrics: true
compute_nlg_metrics: true
result_path: output/mlm_infer_result.jsonl
metrics_output_path: output/mlm_test_metrics.csv
```

The saved checkpoint contains the LoRA adapter files, `mm_adapter.bin`, `llm_classifier.bin`, `llm_mmcls_projector.bin`, `time_gap_proj.bin`, `pmn_projector.bin`, `pmn_router.bin`, and template/config metadata.

The best validation AUC checkpoint is selected for downstream use. The training configuration uses `stage1_steps: 200`.

## Setting Summary

### Effect of memory length for ENIGMA's forecasting

This setting evaluates how the DPM memory size affects ENIGMA's downstream forecasting performance after encoder pre-training. As shown in Fig. 1(a), the ablation varies `pmn_memory_len` over `8, 16, 32, 64, 128, 256` while keeping the encoder architecture, DPM prototype dimension, training data, and downstream forecasting protocol fixed.

### Effect of router activate rate for ENIGMA's forecasting

This setting evaluates how the DPM router activation budget affects ENIGMA's forecasting performance. As shown in Fig. 1(b), the ablation changes the router activate rate over `12.5%`, `25%`, and `50%`, and compares its effect on both classification F1 and BLEU under the same downstream forecasting setup.

<div style="display:flex; gap:24px; align-items:flex-start; justify-content:center; border:none;">
  <div style="width:48%; text-align:center; border:none;">
    <img src="mem_len.png" alt="Effect of memory length" style="width:360px; height:360px; object-fit:contain; border:none;">
    <br>
    <strong>(a)</strong> Memory length
  </div>
  <div style="width:48%; text-align:center; border:none;">
    <img src="router_activate_rate.png" alt="Effect of router activate rate" style="width:360px; height:360px; object-fit:contain; border:none;">
    <br>
    <strong>(b)</strong> Router activate rate (%)
  </div>
</div>

Fig. 1. Hyperparameter sensitivity for ENIGMA forecasting: (a) effect of DPM memory length; (b) effect of DPM router activate rate.

### Effect of loss weight for BGE pre-training

This setting is evaluated during the encoder pre-training stage, before downstream ENIGMA forecasting. It is used to determine the final loss weights $\alpha_{cl}$ and $\alpha_{da}$. The ablation varies the CLIP alignment loss weight $\alpha_{cl}$ with fixed $\alpha_{da}=1.0$, and varies the CE loss weight $\alpha_{da}$ with fixed $\alpha_{cl}=2.0$.

![Effect of loss weight](loss_weight.png)
