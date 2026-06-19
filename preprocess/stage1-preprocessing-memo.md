# ADNI Preprocessing Memo

This memo describes the shareable preprocessing path for `ADNI_convert_seq` (the image tabular longitudinal dataset), narrowed to the actual downstream usage in `TextTimeSeqBrainTabularDataset.py` with `ADNIVar.USE_PRETRAINED_VARIABLES`.

## Data Access

ADNI data require approved access through the LONI Image and Data Archive (IDA):

- ADNI data access page: https://adni.loni.usc.edu/data-samples/adni-data/


`ADNIMERGE.csv` should be downloaded from the ADNI tabular data area in IDA after approval, using the Study Files or ARC builder interface. T1 MRI scans should be downloaded from the ADNI MRI image collections in IDA.

## Inputs and Outputs

Inputs are `ADNIMERGE.csv` and preprocessed T1 MRI volumes (`t1_1mm_mni.nii`). The local preprocessed T1 volumes stored as `t1_1mm_mni.nii` were generated with FreeSurfer-based MRI preprocessing, standardized to a `192 x 192 x 192` voxel grid, and registered to MNI152 space. During `ADNI_convert_seq` dataset construction, each volume is further downsampled to `(128, 128, 128)`.

The final image dataset contains compressed `.npz` files under `train`, `validation`, and `test`; each file has key `seq_imgs` with shape `(4, 128, 128, 128)` and dtype `float32`.

The enriched metadata table is `combine_clip_addSeg.xlsx`. Encoder pretraining use the no-MRI variable subset, while GPT-summary structural text generation and optional MRI-aware experiments require the FastSurfer-derived regional volumes in this enriched table.

## Processing Flow

```mermaid
flowchart TD
    A[ADNIMERGE.csv] --> B[01-build_patient_split.py<br/>participant-level split and MRI visit matching]
    T[Preprocessed T1 MRI<br/>t1_1mm_mni.nii] --> B
    B --> C[6-patient_Split_811.xlsx]
    C --> D[02-create_variables_table.py<br/>minimal visit-aligned ADNIMERGE variables]
    D --> E[patient_split_811_table.xlsx]
    E --> F[03-build_convert_clips.py<br/>extract clips after participant split]
    F --> G[combine_clips.xlsx]
    G --> H[04-make_data_ADNI_convert_seq.py<br/>convert 4 T1 volumes to seq_imgs npz]
    H --> I[ADNI_convert_seq<br/>train / validation / test npz files]
    J[05-make_ADNI_seq_convert.sh<br/>optional shell wrapper] -. calls .-> H
    G --> K[06-build_unique_scan_table.py<br/>deduplicate original T1 scans]
    O[Original T1 MRI] --> K
    K --> L[original_files.csv]
    L --> M[07-run_fastsurfer_batch.py<br/>run FastSurfer]
    M --> N[FastSurfer stats folders]
    N --> P[08-collect_stats_csv.py<br/>collect aseg+DKT stats]
    P --> Q[all_t1_aseg_DKT.csv]
    Q --> R[09-update_brain_volume.py<br/>add Seg variables and eTIV-seg]
    G --> R
    R --> S[combine_clip_addSeg.xlsx]
```

## Processing Steps

1. Build a participant-level split table from `ADNIMERGE.csv` after removing missing diagnoses and matching MRI visits within a 90-day window.
2. Assign train, validation, and test at the participant level before extracting clips. This avoids placing clips from the same participant into different splits.
3. Add the minimal visit-aligned longitudinal variables from `ADNIMERGE.csv` that are needed by the current datamodule.
4. Extract four-visit convert and constant clips within the already assigned participant split. Clip time is stored as years relative to the first selected visit, and age is adjusted to the first selected visit.
5. Convert each clip's four MRI volumes into normalized NumPy sequences.
6. Run FastSurfer on unique scans and combine regional volumes back into the clip table.

## Variables

The downstream code has two different variable-use paths, and they should not be conflated.

For encoder pretraining, MRI quantitative variables are not used. The intended tabular set is `ADNIVar.USE_PRETRAINED_VARIABLES_NO_MRI`, which contains demographics/APOE and six cognitive variables:

```text
APOE4, AGE, PTEDUCAT, PTETHCAT, PTGENDER, PTMARRY, PTRACCAT,
LDELTOTAL, TRABSCOR, FAQ, ADAS13, MMSE, CDRSB
```

In `TextTimeSeqBrainTabularDataset.py`, metadata variables are separated from the encoder-facing tabular tensor:

- Encoder tabular input (`tab`) for the no-MRI pretraining setup: `LDELTOTAL`, `TRABSCOR`, `FAQ`, `ADAS13`, `MMSE`, and `CDRSB`.
- Metadata output (`meta_data`): `PTETHCAT`, `PTGENDER`, `PTMARRY`, `PTRACCAT`, `APOE4`, `AGE`, and `PTEDUCAT`.

For GPT-summary structural text generation, structural MRI quantitative information is needed. This is why the preprocessing pipeline still builds `combine_clip_addSeg.xlsx` with FastSurfer-derived regional volumes:

```text
Entorhinal-Seg, Fusiform-Seg, MidTemp-Seg, Hippocampus-Seg, Ventricles-Seg,
WholeBrain-Seg, New-Amygdala-Seg, New-Parahippocampal-Seg, New-Precuneus-Seg,
New-Superior-Parietal, New-LateralVentricle-Seg, New-FrontalLobe-Seg,
New-TemporalLobe-Seg, New-ParietalLobe-Seg
```

`eTIV-seg` is also retained for structural MRI normalization and summary generation support, but it is not an encoder pretraining feature.

## Runtime Configuration Notes

The BGE configuration uses the processed dataset as follows:

- Dataset root: `data_image_path=<ADNI_convert_seq root>`, with `train`, `validation`, and `test` subfolders containing `{Name}.npz`.
- Metadata table: `data_tabular_path=<ADNI_convert_seq root>/combine_clip_addSeg.xlsx`.
- Text captions: `caption_path=data/textcaption_all.jsonl` for text-alignment or GPT-summary related experiments.
- No-MRI encoder pretraining config: `dataset=ADNI_brain_tip_pretrain_noMRI`, `use_variables_name=USE_PRETRAINED_VARIABLES_NO_MRI`
- Image/model shape config: `seq_len=4`, `input_size=128`, `in_channels=1`, and `model=vit-b_3d` in the current ViT-B based settings.

FastSurfer-based structural quantification has additional system requirements outside the Python preprocessing environment:

>  Official FastSurfer overview: https://deep-mi.org/research/fastsurfer/
>
>  Official FastSurfer documentation: https://deep-mi.org/FastSurfer/stable/overview/index.html

- Docker must be installed and runnable by the user executing the preprocessing script.
- GPU Docker runtime is required because `07-run_fastsurfer_batch.py` invokes Docker with `--gpus all`.
- The expected container image is `deepmi/fastsurfer:latest`.
- A valid FreeSurfer license file must be mounted into the container. In the packaged scripts, this path is intentionally left as `use your database path` and should be replaced locally before execution.
- FastSurfer writes per-scan subject folders containing `stats/*_aseg+DKT.stats`; these files are then aggregated by `08-collect_stats_csv.py`.

## Dataset Distribution

The current local final dataset contains 2,342 clips from 399 unique participants.

| Split | Clips | Unique PTID | npz files |
|---|---:|---:|---:|
| train | 1764 | 319 | 1764 |
| validation | 281 | 41 | 281 |
| test | 297 | 39 | 297 |
| total | 2342 | 399 | 2342 |

Overall convert status:

| Status | Clips |
|---|---:|
| convert | 1291 |
| constant | 1051 |

Convert status by split:

| Split | Constant | Convert | Total |
|---|---:|---:|---:|
| train | 853 | 911 | 1764 |
| validation | 100 | 181 | 281 |
| test | 98 | 199 | 297 |
| total | 1051 | 1291 | 2342 |
