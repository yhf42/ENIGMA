# Data Directory

This directory contains the datasets used for training, validation, and testing in the ENIGMA project.

## Dataset Overview

| Path | Size | Description |
|---|---:|---|
| `ADNI_convert_seq/` | 27 GB | Image-tabular sequence dataset built from ADNI longitudinal MRI and clinical data |
| `textcaption_all.jsonl` | 3.8 MB | Text captions used for encoder pre-training (text-alignment / GPT-summary experiments) |
| `instruction_task.json` | 4.0 KB | MLM instruction schema defining the four reasoning dimensions (R1–R4) |
| `train_r1234.jsonl` | 6.2 MB | Training split — structured text data for supervised fine-tuning |
| `validation_r1234.jsonl` | 1020 KB | Validation split — structured text data for model selection |
| `test_r1234.jsonl` | 1.1 MB | Test split — structured text data for final evaluation |


## ADNI_convert_seq — Directory Structure

Example `ADNI/ADNI_convert_seq` directory structure:

```text
ADNI/ADNI_convert_seq/
├── combine_clips.xlsx
├── combine_clip_addSeg.xlsx
├── train/
│   └── <DEIDENTIFIED_SUBJECT>_convert_0.npz
├── validation/
│   └── <DEIDENTIFIED_SUBJECT>_constant_0.npz
└── test/
    └── <DEIDENTIFIED_SUBJECT>_convert_0.npz
```

Each `.npz` file contains a key `seq_imgs` with shape `(4, 128, 128, 128)` and dtype `float32`, representing four downsampled T1 MRI volumes per clip.

### Split Statistics

| Split | Clips | Unique Participants | Convert | Constant |
|---|---:|---:|---:|---:|
| train | 1764 | 319 | 911 | 853 |
| validation | 281 | 41 | 181 | 100 |
| test | 297 | 39 | 199 | 98 |
| **Total** | **2342** | **399** | **1291** | **1051** |


## Data Access Restrictions

**ADNI data require approved access.** The ADNI_convert_seq dataset is derived from the Alzheimer's Disease Neuroimaging Initiative (ADNI). You must obtain data access approval through the LONI Image and Data Archive (IDA) before using these files:

- ADNI data access page: https://adni.loni.usc.edu/data-samples/adni-data/

The following files are not included in this repository because of the data usage policies. Each entry below shows a format example only:

- `textcaption_all.jsonl`
- `train_r1234.jsonl`
- `validation_r1234.jsonl`
- `test_r1234.jsonl`


## File Format Examples

### instruction_task.json
MLM instruction schema defining the four levels of reasoning (R1–R4)
```json
{
  "instruction": {
    "R1": "- a summary of the patient's current cognitive and neuroanatomical status at the current visit",
    "R2": "- a description of recent changes leading into the current visit, highlighting acceleration, stabilization, or heterogeneity across cognitive domains and neuroanatomical systems",
    "R3": "- a characterization of the longer-term trajectory across earlier visits, describing the overall pace and consistency of progression",
    "R4": "- a forward-looking prognostic risk assessment for the next follow-up visit, identifying which domains or systems are most likely to drive future change while acknowledging uncertainty"
  },
  "response": {
    "R1": "current_status_summary",
    "R2": "recent_longitudinal_change",
    "R3": "long_term_longitudinal_change",
    "R4": "risk_assessment_and_predicted_progression"
  }
}
```

### textcaption_all.jsonl

Each line is a JSON object keyed by clip name, containing four visit-indexed text summaries:

```json
{"<DEIDENTIFIED_SUBJECT>_constant_0": {"0": "This record represents a subject with intact executive function. ADAS13 shows a normal range score. MMSE shows a normal range score. CDRSB is in the normal range. FAQ is in the normal range. LDELTOTAL is in the normal range. Hippocampus volume is within the normal range. Entorhinal cortex volume is within the normal range. Ventricles volume is within the normal range. WholeBrain volume is within the normal range. CerebralCortex volume is within the normal range.", "1": "This record represents a subject with functionally independent. ADAS13 shows an abnormal range score. MMSE shows a normal range score. CDRSB is in the normal range. FAQ is in the normal range. Hippocampus volume is within the normal range. Fusiform gyrus volume is within the normal range. Precuneus volume is within the normal range. TemporalLobe volume is within the normal range. LateralVentricle volume is within the normal range.", "2": "This record represents a subject with no cognitive impairment. ADAS13 shows a normal range score. MMSE shows an abnormal range score. CDRSB is in the normal range. FAQ is in the normal range. LDELTOTAL is in the normal range. Hippocampus volume is within the normal range. Parahippocampal volume is within the normal range. MidTemp volume is within the normal range. WholeBrain volume is within the normal range. Ventricles volume is within the normal range.", "3": "This record represents a subject with intact executive function. ADAS13 shows a normal range score. MMSE shows a normal range score. CDRSB is in the normal range. FAQ is in the normal range. TRABSCOR is in the normal range. Hippocampus volume is within the normal range. Amygdala volume is within the normal range. Superior Parietal volume is within the normal range. FrontalLobe volume is within the normal range. CerebralCortex volume is within the normal range."}}
```

### *_r1234.jsonl

Each line is a JSON object with a `messages` array (user/assistant roles), a `name` field identifying the clip, and a `question` field. The assistant response is a JSON string with five fields: `current_status_summary` (R1), `recent_longitudinal_change` (R2), `long_term_longitudinal_change` (R3), `risk_assessment_and_predicted_progression` (R4), and `predicted_dx_visit_4`. All three splits share the same schema.

Example (`<DEIDENTIFIED_SUBJECT>_convert_0`, MCI → AD):

```json
{
  "messages": [
    {"role": "user", "content": "  Based on the available MRI images and longitudinal clinical data up to the current visit, predict the most likely diagnostic status and progression profile at the next follow-up occurring approximately 1 years later."},
    {"role": "assistant", "content": "{\"current_status_summary\": \"At Visit 3, the patient meets criteria for MCI with clear multidomain cognitive impairment and functional impact. Performance is substantially worse than expected on global cognition and dementia severity measures (ADAS13, MMSE, CDRSB) with prominent everyday functional difficulties (FAQ) and impaired episodic memory (low delayed recall), alongside abnormal executive/attention performance. Neuroanatomically, the most pronounced deviations are in medial temporal and limbic structures, including hippocampus, entorhinal cortex, and amygdala, with additional abnormality in parietal association regions (parietal lobe and superior parietal). Several other cortical volumes are closer to expected ranges, suggesting a pattern that is not yet uniformly diffuse across the cerebrum.\", \"recent_longitudinal_change\": \"Between Visit 2 and Visit 3 there is heterogeneity, with evidence of faster-than-expected worsening in clinical severity and cognition (ADAS13, CDRSB, and executive/attention measures) and signs of accelerated change in select posterior and temporal systems (mid-temporal and precuneus) as well as ongoing hippocampal loss and ventricular enlargement. In contrast, some measures appear relatively stable over this interval, including MMSE and multiple cortical lobar volumes, and several medial temporal/limbic regions show less clear recent acceleration despite remaining abnormal in level, consistent with mixed short-term trajectories across tests and regions.\", \"long_term_longitudinal_change\": \"From Visit 1 to Visit 3, the overall course is progressive with a generally faster-than-expected trajectory across multiple cognitive and functional measures, accompanied by a neurodegenerative pattern featuring medial temporal atrophy and progressive ventricular expansion. The cognitive course appears somewhat variable across visits rather than smoothly linear, but the longer-term direction is toward worsening clinical severity and increasing structural vulnerability in Alzheimer-relevant networks, with some regions showing slower or more stable change relative to others.\", \"risk_assessment_and_predicted_progression\": \"Over the next year, the most likely course is continued decline with increasing difficulty in instrumental activities of daily living and greater impairment in memory and global cognition, with executive inefficiency and slowed information processing contributing to day-to-day problems. Neuroanatomically, further atrophy is most likely to be expressed in medial temporal and connected temporoparietal association systems, with accompanying ventricular enlargement, while some frontal and other cortical regions may show comparatively slower change. The pace could be moderate to rapid, but short-term variability in test performance and measurement noise introduce uncertainty regarding the exact magnitude and which domains will show the clearest near-term drop.\", \"predicted_dx_visit_4\": \"AD\"}"}
  ],
  "name": "<DEIDENTIFIED_SUBJECT>_convert_0",
  "question": "  Based on the available MRI images and longitudinal clinical data up to the current visit, predict the most likely diagnostic status and progression profile at the next follow-up occurring approximately 1 years later."
}
```

## Config Usage

The BGE configuration references these files as follows:

- `data_image_path=<ADNI_convert_seq root>`
- `data_tabular_path=<ADNI_convert_seq root>/combine_clip_addSeg.xlsx`
- `caption_path=data/textcaption_all.jsonl`
- No-MRI encoder pretraining: `dataset=ADNI_brain_tip_pretrain_noMRI`, `use_variables_name=USE_PRETRAINED_VARIABLES_NO_MRI`
