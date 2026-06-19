import pandas as pd
import numpy as np
import ast
import json
import os

# =========================
# 0) Inputs
# =========================
raw_path  = "combine_clip_addSeg.csv"
dyn_path  = "combine_clip_addSeg__dynamic_zscores_13_23_34_clip.csv"
stat_path = "combine_clip_addSeg__static_visit3_wscore_labels.csv"

# og_vars = ['ADAS13', 'MMSE', 'CDRSB', 'FAQ', 'LDELTOTAL', 'TRABSCOR']
og_vars = ['ADAS13', 'MMSE', 'CDRSB', 'FAQ', 'LDELTOTAL', 'TRABSCOR']
mri_vars = ['Entorhinal-Seg','Fusiform-Seg','MidTemp-Seg', 'Hippocampus-Seg', 'Ventricles-Seg', 'WholeBrain-Seg']
mri_new_vars = ['New-Amygdala-Seg', 'New-Parahippocampal-Seg', 'New-Precuneus-Seg', 'New-Superior-Parietal',
                'New-LateralVentricle-Seg', 'New-FrontalLobe-Seg', 'New-TemporalLobe-Seg', 'New-ParietalLobe-Seg',
                'New-OccipitalLobe-Seg', 'New-CerebralCortex-Seg']

all_mri  = mri_vars + mri_new_vars
all_vars = og_vars + all_mri
demo_vars = ["AGE", "PTGENDER", "PTEDUCAT", "PTMARRY", "APOE4", "PTETHCAT"]

# Label map
label_map = {0: "NC", 1: "MCI", 2: "AD"}

# =========================
# 1) Utils
# =========================
def parse_list(x):
    """Parse list-like strings like "[1, 2, 'N/A', 4]" into python list."""
    if pd.isna(x):
        return []
    if isinstance(x, list):
        return x
    s = str(x)
    try:
        return ast.literal_eval(s)
    except Exception:
        s = s.strip("[]")
        return [t.strip().strip("'").strip('"') for t in s.split(",") if t.strip()]

def fmt_val(v):
    """Format scalars nicely for prompt."""
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return "N/A"
    if isinstance(v, str):
        vv = v.strip()
        if vv.upper() == "N/A" or vv == "":
            return "N/A"
        return vv
    if isinstance(v, (int, np.integer)):
        return str(int(v))
    if isinstance(v, (float, np.floating)):
        return f"{float(v):.3f}"
    return str(v)

def get_v3_to_v4_years(row):
    times = (parse_list(row.get("Time")) + [np.nan] * 4)[:4]
    try:
        t3 = float(times[2])
        t4 = float(times[3])
        if np.isnan(t3) or np.isnan(t4):
            return "N/A"
        return f"{(t4 - t3):.3f}"
    except Exception:
        return "N/A"

def fmt_grade(v):
    """Format grade-like categorical fields; treat NaN/'nan'/<NA>/empty as N/A."""
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return "N/A"
    s = v.strip() if isinstance(v, str) else str(v).strip()
    if s == "" or s.upper() == "N/A" or s.lower() in {"nan", "<na>"}:
        return "N/A"
    return s.capitalize()

def fmt_apoe(v):
    """Format APOE4 as integer-like string (0/1/2), fallback to N/A."""
    if v is None:
        return "N/A"
    try:
        if pd.isna(v):
            return "N/A"
    except Exception:
        pass
    try:
        f = float(v)
        if np.isnan(f):
            return "N/A"
        if float(f).is_integer():
            return str(int(f))
    except Exception:
        pass
    s = str(v).strip()
    return s if s else "N/A"

def _is_empty_like(v):
    if v is None:
        return True
    try:
        if pd.isna(v):
            return True
    except Exception:
        pass
    s = str(v).strip()
    return s == "" or s.lower() in {"nan", "<na>", "none", "na", "n/a"}

def _pick_demo_value(row, key):
    """Prefer merged key, then fallback to raw-suffixed key after merge collisions."""
    v = row.get(key)
    if _is_empty_like(v):
        v = row.get(f"{key}_raw")
    return v

def pretty_var_name(var: str) -> str:
    """Make variable names nicer for human-facing prompts (remove 'New-' prefix and '-Seg' suffix)."""
    s = str(var)
    if s.startswith("New-"):
        s = s[len("New-"):]
    s = s.replace("-Seg", "")
    s = s.replace("-", " ")
    s = " ".join(s.split())
    return s

def make_var_key_map(vars_list):
    """Create unique pretty keys for JSON schema; fall back to original name on collisions."""
    pretty = [pretty_var_name(v) for v in vars_list]
    counts = {}
    for p in pretty:
        counts[p] = counts.get(p, 0) + 1
    m = {}
    for v, p in zip(vars_list, pretty):
        m[v] = p if counts.get(p, 0) == 1 else v
    return m

def make_raw_table(row, vars_list, times_str, pretty=False, key_map=None):
    lines = []
    for var in vars_list:
        display = (key_map.get(var, var) if (pretty and key_map) else (pretty_var_name(var) if pretty else var))
        vals = parse_list(row.get(var))
        vals = (vals + ["N/A"] * 4)[:4]
        v1, v2, v3, v4 = [fmt_val(v) for v in vals]
        lines.append(f"| {display} | {times_str} | {v1} | {v2} | {v3} | {v4} |")
    return "\n".join(lines)

def make_static_table(stat_row, vars_list, pretty=False, key_map=None):
    """
    static 表里字段是:
      {X}_worsen  +  {X}_grade4  +  {X}_grade2_p90
    """
    lines = []
    for var in vars_list:
        display = (key_map.get(var, var) if (pretty and key_map) else (pretty_var_name(var) if pretty else var))
        w = stat_row.get(f"{var}_worsen", np.nan)
        # sev = fmt_grade(stat_row.get(f"{var}_grade4", np.nan))
        sev = fmt_grade(stat_row.get(f"{var}_grade2_p90", np.nan))
        lines.append(f"| {display} | {fmt_val(w)} | {sev} |")
    return "\n".join(lines)

def make_longitudinal_table(dyn_row, vars_list, pretty=False, key_map=None):
    """
    dynamic 表里字段是:
      {X}_z13 + {X}_grade3_13
      {X}_z23 + {X}_grade3_23
    """
    lines = []
    for var in vars_list:
        display = (key_map.get(var, var) if (pretty and key_map) else (pretty_var_name(var) if pretty else var))
        z13 = dyn_row.get(f"{var}_z13", np.nan)
        # g13 = fmt_grade(dyn_row.get(f"{var}_grade3_13", np.nan))
        g13 = fmt_grade(dyn_row.get(f"{var}_grade2p90_13", np.nan))
        z23 = dyn_row.get(f"{var}_z23", np.nan)
        # g23 = fmt_grade(dyn_row.get(f"{var}_grade3_23", np.nan))
        g23 = fmt_grade(dyn_row.get(f"{var}_grade2p90_23", np.nan))
        lines.append(f"| {display} | {fmt_val(z13)} | {g13} | {fmt_val(z23)} | {g23} |")
    return "\n".join(lines)

def make_future_table(dyn_row, vars_list, pretty=False, key_map=None):
    """
    hidden supervisory 表里字段是:
      {X}_z34 + {X}_grade3_34
    """
    lines = []
    for var in vars_list:
        display = (key_map.get(var, var) if (pretty and key_map) else (pretty_var_name(var) if pretty else var))
        z34 = dyn_row.get(f"{var}_z34", np.nan)
        # g34 = fmt_grade(dyn_row.get(f"{var}_grade3_34", np.nan))
        g34 = fmt_grade(dyn_row.get(f"{var}_grade2p90_34", np.nan))
        lines.append(f"| {display} | {fmt_val(z34)} | {g34} |")
    return "\n".join(lines)

def make_predicted_change_schema(vars_list, pretty=False, key_map=None):
    """Fill the JSON schema with variable names. If pretty=True, use mapped pretty keys."""
    def key_for(v):
        if pretty and key_map:
            return key_map.get(v, v)
        return v
    return ",\n      ".join(
        [f"\"{key_for(v)}\": \"Choose one of: Normal, Accelerated, Rapid\"" for v in vars_list]
    )

def _is_na_like(v):
    """Return True for NaN/None/'N/A'/empty-like values."""
    if v is None:
        return True
    try:
        if pd.isna(v):
            return True
    except Exception:
        pass
    s = str(v).strip()
    return s == "" or s.upper() == "N/A" or s.lower() in {"nan", "<na>"}

def _has_future_info(row, var):
    """True iff Visit 3→4 info exists for this variable."""
    z34 = row.get(f"{var}_z34", np.nan)
    # g34 = row.get(f"{var}_grade3_34", np.nan)
    g34 = row.get(f"{var}_grade2p90_34", np.nan)
    return (not _is_na_like(z34)) or (not _is_na_like(g34))

# =========================
# 2) Prompt Template
# =========================
TEMPLATE = """# Longitudinal Clinical Assessment and Prediction Task

You are a clinician reviewing a patient with longitudinal clinical and imaging assessments.
The patient has completed four clinical visits in total.
You are provided with the complete longitudinal dataset; however, all clinical reasoning, interpretation, and narrative justification MUST be based exclusively on information available up to and including Visit 3.

Your objectives are to:
- Formulate a clinically grounded assessment of the patient's status at Visit 3.
- Interpret longitudinal changes observed prior to Visit 3.
- Provide a reasoned prediction regarding likely progression by the subsequent visit (Visit 4).
- Form a single coherent hypothesis regarding disease stage and progression pace based on Visits 1–3, and ensure this hypothesis consistently informs both the narrative and structured predictions.

At no point should Visit 4 outcomes, measurements, or diagnoses be explicitly referenced or implied in the narrative sections.

---

## 1. Patient Demographics and Risk Factors

- Age at baseline: {AGE}
- Sex: {PTGENDER}
- Education (years): {PTEDUCAT}
- APOE ε4 status: {APOE4}
- Marital status: {PTMARRY}

---

## 2. Diagnostic Labels Available to the Clinician

The following diagnoses are known at the time of clinical assessment:

- Visit 1 diagnosis: {DX_V1}
- Visit 2 diagnosis: {DX_V2}
- Visit 3 diagnosis (current): {DX_V3}

No diagnostic information beyond Visit 3 should be assumed or referenced in clinical reasoning.

---

## 3. Raw Cognitive and MRI Measurements

Visit time is expressed in years since the first visit.

| Variable | Visit time | Visit 1 | Visit 2 | Visit 3 | Visit 4 |
|----------|------------|---------|---------|---------|---------|
| ---- Cognitive Scores ---- |
{RAW_COG_TABLE}
| ---- Structural MRI Measures (eTIV-normalized) ---- |
{RAW_MRI_TABLE}

---

## 4. Normative Severity at Visit 3 (Static Assessment)

Each variable has been compared against age-, sex-, and education-adjusted normative distributions derived from stable cognitively normal individuals.
All deviation scores are oriented such that higher values indicate worse-than-expected status.

Severity levels (percentile-based):
- Normal: <90
- Abnormal: >90

### Cognitive Measures

| Variable | w-score | Severity Level |
|----------|---------|----------------|
{STATIC_COG_SEVERITY_TABLE}

### MRI Measures

| Region | w-score | Severity Level |
|--------|---------|----------------|
{STATIC_MRI_SEVERITY_TABLE}

---

## 5. Normative Longitudinal Change Prior to Visit 3

Observed longitudinal change rates have been compared to expected trajectories from stable cognitively normal individuals.
Scores represent standardized deviation of the observed rate of change from normative expectations.
All scores are oriented such that higher values indicate faster-than-expected worsening.

Note: Visit 1→3 and Visit 2→3 represent different temporal intervals and should be interpreted accordingly.

Change levels (percentile-based):
- Normal: <90
- Accelerated: >90

| Variable | Visit 1→3 w-score | Change Level | Visit 2→3 w-score | Change Level |
|----------|-------------------|-------------|-------------------|-------------|
{LONGITUDINAL_CHANGE_TABLE}

---

## 6. Hidden Supervisory Information (DO NOT DISCLOSE)

The following information is provided solely to constrain and calibrate your internal reasoning.
It must not be revealed, referenced, or implied in any narrative text.

- Visit 4 diagnosis (ground truth for prediction): {DX_V4}

| Variable | Visit 3→4 w-score | Change Level |
|----------|-------------------|-------------|
{FUTURE_CHANGE_TABLE}

---

## 7. Clinical Narrative Report and Structured Prediction

How is the subject in {YEARS_TO_V4} years? Using only evidence available from Visits 1–3, generate a clinical assessment and prediction.

STRICT CONSTRAINTS:
- Do NOT reference Visit 4 data, outcomes, or diagnoses in any narrative field.
- Clinical uncertainty should be acknowledged only where the available evidence is internally discordant or limited. Avoid generic uncertainty statements that are not directly tied to specific observations.
- Respond STRICTLY in valid JSON.
- Do NOT use lists, bullet points, numbering, or line breaks within any text field.
- Each text field must be a single continuous paragraph.
- The combined length of all narrative text must not exceed 400 words.
- The clinical narrative must not explicitly reference predicted change levels or individual structured prediction labels.

CONSISTENCY REQUIREMENT
- Structured predictions must be logically consistent with the progression profile described in the clinical narrative, allowing minor measure-level heterogeneity.

### Required JSON Output Schema

Return a single JSON object with EXACTLY the following structure and keys:

{{
  "clinical_narrative": {{
    "recent_longitudinal_change": "Describe patterns of change observed between Visit 2 and Visit 3, focusing on recent acceleration, stabilization, or heterogeneity across cognitive domains and neuroanatomical systems. Emphasize which domains or systems show evidence of faster-than-expected recent change relative to normative trajectories, and which appear relatively stable.",
    "long_term_longitudinal_change": "Describe longer-term patterns of change observed from Visit 1 to Visit 3, characterizing the overall pace and consistency of progression across visits. Comment on whether long-term trajectories appear gradual, stepwise, or accelerating, and whether these trends are concordant across cognitive and imaging domains.",
    "risk_assessment_and_predicted_progression": "Provide a forward-looking prognostic assessment of the patient's likely course by the next visit. The assessment should characterize the anticipated pace and pattern of near-term change at the level of cognitive domains and neuroanatomical systems, indicating which systems are most likely to contribute to future decline and which may exhibit relative stability or heterogeneous evolution. The description should reflect a clinically plausible projection rather than a restatement of prior observations, and must explicitly acknowledge uncertainty. 
                                                 But do NOT explicitly reference, summarize, or allude to prior observations, visit-specific findings, or longitudinal evidence (e.g., phrases such as "given the observed abnormalities", "based on prior change", or "consistent with earlier findings"), do it in your head. The description should be formulated as a standalone prognostic judgment rather than an evidence-based recap."
  }},
  "structured_prediction": {{
    "predicted_dx_visit_4": "Choose one of: NC, MCI, AD"
  }}
}}
"""

# {{
#   "clinical_narrative": {{
#     "current_status_summary": "Summarize the patient's cognitive and neuroanatomical status at Visit 3, emphasizing domains or regions with the most pronounced deviations from normative expectations.",
#     "longitudinal_trajectory_analysis": "Describe long-term and recent patterns of change observed prior to Visit 3, and comment on concordance or divergence between cognitive and imaging trajectories.",
#     "risk_assessment_and_predicted_progression": "Based on current status and prior trajectories, assess the likelihood of further progression by the next visit by explicitly identifying which clinical domains or neuroanatomical systems are most likely to drive future change, and which domains may show relative stability or heterogeneity. The narrative should articulate a coherent progression profile at the domain level rather than enumerate individual variables, and must explicitly acknowledge uncertainty."
#   }},
#   "structured_prediction": {{
#     "predicted_dx_visit_4": "Choose one of: NC, MCI, AD",
#     "predicted_change_visit_3_to_4": {{
#       {PREDICTED_CHANGE_SCHEMA}
#     }}
#   }}
# }}

# =========================
# 3) Build prompt per row
# =========================
def build_prompt(r, pretty=False):
    # times
    times = (parse_list(r.get("Time")) + ["N/A"] * 4)[:4]
    times_str = "[" + ", ".join([fmt_val(t) for t in times]) + "]"

    # dx labels (always from original Label col in merged when present)
    labels = (parse_list(r.get("Label")) + ["N/A"] * 4)[:4]
    dx = []
    for l in labels:
        if str(l) == "N/A":
            dx.append("N/A")
        else:
            try:
                dx.append(label_map.get(int(l), str(l)))
            except Exception:
                dx.append(str(l))

    key_map = make_var_key_map(all_vars) if pretty else None

    # tables
    RAW_COG_TABLE = make_raw_table(r, og_vars, times_str, pretty=pretty, key_map=key_map)
    RAW_MRI_TABLE = make_raw_table(r, all_mri, times_str, pretty=pretty, key_map=key_map)

    STATIC_COG = make_static_table(r, og_vars, pretty=pretty, key_map=key_map)
    STATIC_MRI = make_static_table(r, all_mri, pretty=pretty, key_map=key_map)

    LONG_CHG = make_longitudinal_table(r, all_vars, pretty=pretty, key_map=key_map)
    FUT_CHG  = make_future_table(r, all_vars, pretty=pretty, key_map=key_map)
    YEARS_TO_V4 = get_v3_to_v4_years(r)

    # If Visit3→4 (dynamic_34) is missing for a variable, exclude it from required output keys
    vars_for_schema = [v for v in all_vars if _has_future_info(r, v)]
    schema = make_predicted_change_schema(vars_for_schema, pretty=pretty, key_map=key_map)

    return TEMPLATE.format(
        AGE=fmt_val(_pick_demo_value(r, "AGE")),
        PTGENDER=fmt_val(_pick_demo_value(r, "PTGENDER")),
        PTEDUCAT=fmt_val(_pick_demo_value(r, "PTEDUCAT")),
        APOE4=fmt_apoe(_pick_demo_value(r, "APOE4")),
        PTMARRY=fmt_val(_pick_demo_value(r, "PTMARRY")),
        DX_V1=dx[0], DX_V2=dx[1], DX_V3=dx[2], DX_V4=dx[3],
        RAW_COG_TABLE=RAW_COG_TABLE,
        RAW_MRI_TABLE=RAW_MRI_TABLE,
        STATIC_COG_SEVERITY_TABLE=STATIC_COG,
        STATIC_MRI_SEVERITY_TABLE=STATIC_MRI,
        LONGITUDINAL_CHANGE_TABLE=LONG_CHG,
        FUTURE_CHANGE_TABLE=FUT_CHG,
        YEARS_TO_V4=YEARS_TO_V4,
        PREDICTED_CHANGE_SCHEMA=schema
    )

# =========================
# 4) Load + merge + export
# =========================
# raw currently may contain malformed CSV rows; use tolerant parser.
# Use dynamic table as base to preserve clip-level ids and split labels.
raw  = pd.read_csv(raw_path, engine="python", on_bad_lines="skip")
stat = pd.read_csv(stat_path)
dyn  = pd.read_csv(dyn_path)

# merge keys (三张表都有 Name + PTID；以 dyn 为主确保 clip_id / Type / Time / Label 正常)
merge_how = "left"  # use "inner" if you prefer dropping samples missing static/dynamic rows
raw_keep = ["Name", "PTID"] + demo_vars + all_vars
raw_keep = [c for c in raw_keep if c in raw.columns]
raw_for_merge = raw[raw_keep].drop_duplicates(subset=["Name", "PTID"], keep="first")

merged = (
    dyn.merge(stat, on=["Name", "PTID"], how=merge_how, suffixes=("", "_stat"))
       .merge(raw_for_merge, on=["Name", "PTID"], how=merge_how, suffixes=("", "_raw"))
)

if len(raw) != len(dyn):
    print(f"WARNING: raw rows={len(raw)} differs from dynamic rows={len(dyn)} (likely malformed CSV row skipped).")

out_jsonl = "patient_prompts.jsonl"
with open(out_jsonl, "w", encoding="utf-8") as f:
    for _, r in merged.iterrows():
        # keep training/pipe prompt stable (original variable keys)
        rec = {"Name": r["Name"], "PTID": r["PTID"], "prompt": build_prompt(r, pretty=False)}
        f.write(json.dumps(rec, ensure_ascii=False) + "\n")

# also write a small sample txt for quick inspection (pretty names for readability)
sample_txt = "patient_prompts_sample_3.txt"
with open(sample_txt, "w", encoding="utf-8") as f:
    for i in range(min(3, len(merged))):
        r = merged.iloc[i]
        f.write(f"===== SAMPLE {i+1}: Name={r['Name']} PTID={r['PTID']} =====\n")
        f.write(build_prompt(r, pretty=True))
        f.write("\n\n")

print("Wrote:", out_jsonl, "size=", os.path.getsize(out_jsonl))
print("Wrote:", sample_txt, "size=", os.path.getsize(sample_txt))

# =========================
# 5) Export prompts in two ways:
#    A) by Label sequence folder (e.g. [0,0,0,0] -> 0000)
#    B) by Type split (train/validation/test)
#    Filenames are shortened: use clip_id only (e.g., 009_S_0842_convert_4.txt)
# =========================
from pathlib import Path
import re
import pandas as pd

def _safe(s):
    s = "NA" if s is None else str(s)
    s = s.strip()
    if s == "":
        s = "NA"
    # keep letters/numbers/underscore/dot/dash only
    s = re.sub(r"[^\w.\-]+", "_", s)
    return s[:120]

def _is_missing_id(v):
    if v is None:
        return True
    try:
        if pd.isna(v):
            return True
    except Exception:
        pass
    s = str(v).strip()
    return s == "" or s.lower() in {"nan", "<na>", "none", "na", "n/a"}

def _pick_base_id(row, idx, clip_col):
    # Prefer clip-level id, then Name/PTID. Only use row index as last fallback.
    candidates = []
    if clip_col:
        candidates.append(row.get(clip_col))
    candidates.extend([row.get("Name"), row.get("PTID")])
    for v in candidates:
        if not _is_missing_id(v):
            return _safe(v)
    return f"row{idx}"

def _pick_col(df, preferred, aliases=()):
    for c in [preferred, *aliases]:
        if c in df.columns:
            return c
    pl = str(preferred).strip().lower()
    aliases_l = {str(a).strip().lower() for a in aliases}
    for c in df.columns:
        lc = str(c).strip().lower()
        if lc == pl or lc in aliases_l:
            return c
    return None

def _pick_label_col(df):
    if "Label" in df.columns:
        return "Label"
    for c in ["Label_x", "Label_y", "Label_raw", "Label_dyn", "Label_stat"]:
        if c in df.columns:
            return c
    for c in df.columns:
        if str(c).lower().startswith("label"):
            return c
    return None

def _label_seq4(x):
    """Convert Label list-like to 4-char folder name like 0000. Missing -> N."""
    labels = parse_list(x)
    labels = (labels + ["N/A"] * 4)[:4]
    out = []
    for v in labels:
        if str(v) == "N/A" or str(v).lower() in {"nan", "<na>"}:
            out.append("N")
            continue
        try:
            out.append(str(int(v)))
        except Exception:
            s = str(v).strip()
            out.append(s if s != "" else "N")
    return "".join(out)

def _pick_type_col(df):
    # prefer exact match, then common aliases
    candidates = [
        "Type", "type", "SPLIT", "Split", "split", "DatasetSplit", "dataset_split",
        "Set", "set", "Partition", "partition", "Fold", "fold", "subset"
    ]
    for c in candidates:
        if c in df.columns:
            return c
    for c in df.columns:
        lc = str(c).strip().lower()
        if lc in {"type", "split", "dataset_split", "set", "partition", "subset"}:
            return c
    return None

def _normalize_split(v):
    if v is None or (isinstance(v, float) and pd.isna(v)) or pd.isna(v):
        return "unknown"
    s = str(v).strip().lower()
    if s in {"train", "tr", "training"}:
        return "train"
    if s in {"val", "valid", "validation", "dev", "devel", "development"}:
        return "validation"
    if s in {"test", "te", "testing"}:
        return "test"
    # common numeric encodings (best-effort)
    if s in {"0", "1", "2"}:
        return {"0": "train", "1": "validation", "2": "test"}[s]
    return "unknown"

# ---- pick columns ----
label_col = _pick_label_col(merged)
type_col = _pick_type_col(merged)
clip_col = _pick_col(merged, "clip_id", aliases=("clipid", "CLIP_ID", "ClipID", "clip"))

print("Using label column:", label_col)
print("Using Type/split column:", type_col)
print("Using clip id column:", clip_col)

# ---- output roots ----
export_by_label_root = Path("prompts_by_label_sequence")
export_by_split_root = Path("prompts_by_type_split")
export_by_label_root.mkdir(parents=True, exist_ok=True)
export_by_split_root.mkdir(parents=True, exist_ok=True)

# ---- export loops ----
dup_counter = {}
written_label = 0
written_split = 0
split_counts = {"train": 0, "validation": 0, "test": 0, "unknown": 0}

# optional diagnostics
if type_col:
    vc = merged[type_col].value_counts(dropna=False)
    print("Type value counts (raw):")
    print(vc)

for idx, r in merged.iterrows():
    prompt = build_prompt(r, pretty=True)

    # short filename: clip_id first, then Name/PTID
    base = _pick_base_id(r, idx, clip_col)

    # A) by Label sequence
    folder = _label_seq4(r.get(label_col)) if label_col else "NNNN"
    out_dir_label = export_by_label_root / folder
    out_dir_label.mkdir(parents=True, exist_ok=True)
    key_label = ("label", folder, base)
    n = dup_counter.get(key_label, 0)
    dup_counter[key_label] = n + 1
    filename = f"{base}.txt" if n == 0 else f"{base}__{n+1}.txt"
    (out_dir_label / filename).write_text(prompt, encoding="utf-8")
    written_label += 1

    # B) by Type split
    split = _normalize_split(r.get(type_col)) if type_col else "unknown"
    split_counts[split] = split_counts.get(split, 0) + 1
    out_dir_split = export_by_split_root / split
    out_dir_split.mkdir(parents=True, exist_ok=True)
    key_split = ("split", split, base)
    n = dup_counter.get(key_split, 0)
    dup_counter[key_split] = n + 1
    filename = f"{base}.txt" if n == 0 else f"{base}__{n+1}.txt"
    (out_dir_split / filename).write_text(prompt, encoding="utf-8")
    written_split += 1

print(f"Wrote {written_label} prompt txt files under: {export_by_label_root.resolve()}")
print(f"Wrote {written_split} prompt txt files under: {export_by_split_root.resolve()}")
print("Split counts (normalized):", split_counts)
if split_counts.get("unknown", 0) > 0:
    print("WARNING: Some rows have unknown Type/split; saved under prompts_by_type_split/unknown")
