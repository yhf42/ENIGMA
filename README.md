# Interpretable Longitudinal Disease Forecasting with Graph-based Multimodal Encoding and Population-aware Language Generation
<div>
    <a href='https://scholar.google.com.hk/citations?user=Ogn7ufgAAAAJ' target='_blank'>Yuheng Fan</a><sup>1,&dagger;</sup> &nbsp;
    <a href='' target='_blank'>Hongyi Qin</a><sup>2,&dagger;</sup> &nbsp;
    <a href='https://scholar.google.com/citations?user=igrurhYAAAAJ' target='_blank'>Jianyang Xie</a><sup>1</sup> &nbsp;
    <a href='' target='_blank'>Zhengju Chen</a><sup>3</sup> &nbsp; 
    <a href='https://scholar.google.com/citations?user=InHF3ykAAAAJ' target='_blank'>Yimin Luo</a><sup>4</sup> &nbsp; 
    <a href='https://www.liverpool.ac.uk/people/uazman-alam' target='_blank'>Uazman Alam</a><sup>2</sup> &nbsp; 
    <a href='https://www.liverpool.ac.uk/people/gregory-lip' target='_blank'>Gregory Y.H. Lip</a><sup>2</sup> &nbsp;
    <a href='https://www.ece.ualberta.ca/~lcheng5/' target='_blank'>Li Cheng</a><sup>5</sup> &nbsp;
    <a href='https://pcwww.liv.ac.uk/~yzheng/' target='_blank'>Yalin Zheng</a><sup>1</sup> &nbsp;
    <a href='https://pcwww.liv.ac.uk/~hezhao/' target='_blank'>He Zhao</a><sup>1,*</sup> &nbsp;
</div>
<div>
    <sup>1</sup> Department of Eye and Vision Sciences, University of Liverpool, Liverpool, UK<br>
    <sup>2</sup> Department of Cardiovascular and Metabolic Medicine, University of Liverpool, Liverpool, UK<br>
    <sup>3</sup> Department of Radiology, Huaxi MR Research Center (HMRRC), West China Hospital of Sichuan University, Chengdu, China<br>
    <sup>4</sup> Department of Radiology, Weill Cornell Medicine, New York City, US<br>
    <sup>5</sup> Department of Electrical and Computer Engineering, University of Alberta, Edmonton, Canada
</div>
<div>
<sup>&dagger;</sup> Yuheng Fan and Hongyi Qin contributed equally to this work. &nbsp;
</div>
<div>
<sup>*</sup> Corresponding Author &nbsp; 
</div>

> (MICCAI 2026) Accepted by 29th International Conference on Medical Image Computing and Computer Assisted Intervention.

## Introduction

<p align="center">
  <img src="./asset/Fig1-Framework.png" alt="Framework outline" width="100%">
</p>

We propose ENIGMA, a novel [MLM](./mlm)-based framework for interpretable disease forecasting from multimodal longitudinal records. ENIGMA uses [BGE](./models/bipartite_graph/bipartite_graph_mm.py) and [DPM](./models/DPM/memory_attn.py) to better model incomplete data and disease evolution, while also providing hierarchical explanations.

* This is the first [MLM](./mlm)-based longitudinal forecasting framework with hierarchical explanations.
* We design [BGE](./models/bipartite_graph) to encode incomplete multimodal records into aligned representations for better MLM understanding.
* We propose [DPM](./models/DPM) to capture population-aware disease evolution and provide more clinically relevant explanations.

## Environment & Data Preparation

#### Step 1. Clone this Repository

```shell
git clone https://github.com/yhf42/ENIGMA.git
```

#### Step 2. Environment Setup

```shell
conda env create -f ./envs/environment.yaml
conda activate ENIGMA
```

We also provide `ENIGMA.sif` to reproduce our developing environment. You can download this image from Google Drive [link](https://drive.google.com/drive/folders/1J2iJSuHvnrdymwTXhbjndUN1KEZ4I4vq?usp=drive_link). See [envs/note.md](./envs/note.md) for more details.

#### Step 3. Data Preparation

Stage 1: image-tabular data preprocessing: [`preprocess/stage1-preprocessing-memo.md`](./preprocess/stage1-preprocessing-memo.md)

Stage 2: structural summary construction: [`preprocess/stage2-structural-summary-memo.md`](./preprocess/stage2-structural-summary-memo.md)


## Inference

#### Step 1. Preparing Checkpoint

We share the encoder checkpoint and four MLM model versions through Google Drive [link](https://drive.google.com/drive/folders/1v8uKbOsJEct5mhziuKmDiEYGBGhAYOU-?usp=drive_link). More details are in [ckpt/note.md](./ckpt/note.md). After downloading, place the checkpoint folders under `ckpt/`.

| Model | Size | File structure |
|---|---:|---|
| [`BGE_DPM_enc`](https://drive.google.com/drive/folders/1l93Dlwh64dXCiOkEW40O7h9vDrKq9BIc?usp=drive_link) | 539M | `ckpt/BGE_DPM_enc/checkpoint_best-eval.val.auc.ckpt` |
| [`ENIGMA-qwen3-4BI`](https://drive.google.com/drive/folders/18p1sKKFCEIs4raYcQ_G0-hTe1iqMbSOe?usp=drive_link) | 576M | `ckpt/ENIGMA-qwen3-4BI/ckpt-best.val.auc/` with adapter, projector, router, classifier, and config files |
| [`ENIGMA-qwen3-0.6B`](https://drive.google.com/drive/folders/1XvGUTQyksoxiBhgUQ67jjI8v3_ffdH7B?usp=drive_link) | 172M | `ckpt/ENIGMA-qwen3-0.6B/ckpt-best.val.auc/` with the same adapter-style layout |
| [`ENIGMA-llama3-1B`](https://drive.google.com/drive/folders/1PqEipHPcqpunrCkrJTt17GXoULMnHR4x?usp=drive_link) | 223M | `ckpt/ENIGMA-llama3-1B/ckpt-best.val.auc/` with the same adapter-style layout |
| [`ENIGMA-llama3-3B`](https://drive.google.com/drive/folders/1u5jgEL5UuahcqriF4EtAovF_8Vicp6r6?usp=drive_link) | 470M | `ckpt/ENIGMA-llama3-3B/ckpt-best.val.auc/` with the same adapter-style layout |

The top-level layout under `ckpt/` should look like:

```text
ckpt/
├── BGE_DPM_enc/
├── ENIGMA-qwen3-4BI/
├── ENIGMA-qwen3-0.6B/
├── ENIGMA-llama3-1B/
└── ENIGMA-llama3-3B/
```

#### Step 2. Run the Inference

For encoder inference:

```bash
bash scripts/test_encoder.sh
```

For MLM inference, using `ENIGMA-qwen3-4BI` as an example:

```bash
bash scripts/test_ENIGMA-qwen3-4BI.sh
```

## Training

The training process has two stages. The detailed settings are listed in [asset/settings.md](./asset/settings.md).

#### Step 1. Encoder Training

The encoder is trained first on the multimodal longitudinal ADNI data. Run:

```bash
bash scripts/train_encoder.sh
```

#### Step 2. MLM Finetuning

The MLM is then trained with the frozen encoder and the disease forecasting objective. Using `ENIGMA-qwen3-4BI` as an example:

```bash
bash scripts/train_ENIGMA-qwen3-4BI.sh
```

## Evaluation

We provide two implementation details related to evaluation.

* [LLM-as-judge pipeline](./evaluate/stage3-llm-as-judge):
It evaluates the narrative with [rubric](evaluate/stage3-llm-as-judge/quality6_judge_template.md) that covers consistency, historical fidelity, prognostic fidelity, structural specificity, helpfulness, and human-likeness.

* [Clinician evaluation example](evaluate/stage4-clinician-evaluation):
The [PDF](evaluate/stage4-clinician-evaluation/example.pdf) file provides a manual review form for expert raters to assess whether the forecasting results and GT quality.

## Citation
If you find our project helps your research, please cite us as:
```tex
# TODO: Add citation.
```

## Acknowledgements
We sincerely appreciate the folllow repos when building up this work:

[Qwen](https://github.com/QwenLM/Qwen), [SWIFT](https://github.com/modelscope/ms-swift), [GraFITi](https://github.com/yalavarthivk/GraFITi), [BioMedCLIP](https://huggingface.co/microsoft/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224), [SwAV](https://github.com/facebookresearch/swav), [$t$HPM-LDM](https://github.com/yhf42/tHPM-LDM)