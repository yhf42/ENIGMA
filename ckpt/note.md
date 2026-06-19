# Checkpoints

## BGE_DPM_enc

BGE-DPM encoder model, based on ViT-B image encoder + text CLIP alignment + Prototype Memory Network, used for extracting multimodal features. Single-file PyTorch Lightning checkpoint.

- **Size**: 539M

```
[4.0K]  BGE_DPM_enc/
└── [539M]  checkpoint_best-eval.val.auc.ckpt
```

## ENIGMA-qwen3-4BI

ENIGMA multimodal model with Qwen3 4B (Instruct) as the LLM backbone. The largest variant with the biggest adapter model.

- **Size**: 576M

```
[4.0K]  ENIGMA-qwen3-4BI/
└── [4.0K]  ckpt-best.val.auc
    ├── [1005]  adapter_config.json
    ├── [504M]  adapter_model.safetensors
    ├── [  67]  additional_config.json
    ├── [ 505]  args.json
    ├── [655K]  llm_classifier.bin
    ├── [5.0M]  llm_mmcls_projector.bin
    ├── [ 30M]  mm_adapter.bin
    ├── [ 35M]  pmn_projector.bin
    ├── [1.1M]  pmn_router.bin
    ├── [ 530]  TEMPLATE.md
    └── [5.5K]  time_gap_proj.bin
```

## ENIGMA-qwen3-0.6B

ENIGMA multimodal model with Qwen3 0.6B as the LLM backbone. The most lightweight LLM variant, with smaller adapter parameters.

- **Size**: 172M

```
[4.0K]  ENIGMA-qwen3-0.6B/
└── [4.0K]  ckpt-best.val.auc
    ├── [1005]  adapter_config.json
    ├── [154M]  adapter_model.safetensors
    ├── [  67]  additional_config.json
    ├── [ 540]  args.json
    ├── [265K]  llm_classifier.bin
    ├── [2.0M]  llm_mmcls_projector.bin
    ├── [6.0M]  mm_adapter.bin
    ├── [8.0M]  pmn_projector.bin
    ├── [1.1M]  pmn_router.bin
    ├── [ 612]  TEMPLATE.md
    └── [5.5K]  time_gap_proj.bin
```


## ENIGMA-llama3-1B

ENIGMA multimodal model with LLaMA-3 1B as the LLM backbone. Includes LoRA adapter, PMN projector/router, MM adapter (multimodal projection), LLM classification head, and time-interval projection layer.

- **Size**: 223M

```
[4.0K]  ENIGMA-llama3-1B/
└── [4.0K]  ckpt-best.val.auc
    ├── [1005]  adapter_config.json
    ├── [172M]  adapter_model.safetensors
    ├── [  67]  additional_config.json
    ├── [ 558]  args.json
    ├── [1.0M]  llm_classifier.bin
    ├── [4.0M]  llm_mmcls_projector.bin
    ├── [ 20M]  mm_adapter.bin
    ├── [ 24M]  pmn_projector.bin
    ├── [1.1M]  pmn_router.bin
    ├── [ 574]  TEMPLATE.md
    └── [5.5K]  time_gap_proj.bin
```

## ENIGMA-llama3-3B

ENIGMA multimodal model with LLaMA-3 3B as the LLM backbone. Same structure as the 1B version, with larger adapter parameters.

- **Size**: 470M

```
[4.0K]  ENIGMA-llama3-3B/
└── [4.0K]  ckpt-best.val.auc
    ├── [1005]  adapter_config.json
    ├── [371M]  adapter_model.safetensors
    ├── [  67]  additional_config.json
    ├── [ 558]  args.json
    ├── [1.5M]  llm_classifier.bin
    ├── [6.0M]  llm_mmcls_projector.bin
    ├── [ 42M]  mm_adapter.bin
    ├── [ 48M]  pmn_projector.bin
    ├── [1.1M]  pmn_router.bin
    ├── [ 686]  TEMPLATE.md
    └── [5.5K]  time_gap_proj.bin
```
