import argparse
import ast
import json
import re
from pathlib import Path

import pandas as pd


DX_MAP = {0: "NC", 1: "MCI", 2: "AD"}

OG_VARS = ["ADAS13", "MMSE", "CDRSB", "FAQ", "LDELTOTAL", "TRABSCOR"]
MRI_VARS = [
    "Entorhinal-Seg",
    "Fusiform-Seg",
    "MidTemp-Seg",
    "Hippocampus-Seg",
    "Ventricles-Seg",
    "WholeBrain-Seg",
]
MRI_NEW_VARS = [
    "New-Amygdala-Seg",
    "New-Parahippocampal-Seg",
    "New-Precuneus-Seg",
    "New-Superior-Parietal",
    "New-LateralVentricle-Seg",
    "New-FrontalLobe-Seg",
    "New-TemporalLobe-Seg",
    "New-ParietalLobe-Seg",
    "New-OccipitalLobe-Seg",
    "New-CerebralCortex-Seg",
]
ALL_MRI_VARS = MRI_VARS + MRI_NEW_VARS

GROUP_VARS = {
    "global_cognition": ["ADAS13", "MMSE", "CDRSB"],
    "memory": ["LDELTOTAL"],
    "executive_function": ["TRABSCOR"],
    "instrumental_activities": ["FAQ"],
    "medial_temporal": [
        "Hippocampus-Seg",
        "Entorhinal-Seg",
        "New-Amygdala-Seg",
        "New-Parahippocampal-Seg",
        "Fusiform-Seg",
    ],
    "temporoparietal": [
        "MidTemp-Seg",
        "New-TemporalLobe-Seg",
        "New-ParietalLobe-Seg",
        "New-Precuneus-Seg",
        "New-CerebralCortex-Seg",
    ],
    "ventricular_size": ["Ventricles-Seg", "New-LateralVentricle-Seg"],
}

GROUP_ORDER = [
    "global_cognition",
    "memory",
    "executive_function",
    "instrumental_activities",
    "medial_temporal",
    "temporoparietal",
    "ventricular_size",
]

GROUP_LABEL = {
    "global_cognition": "Global cognition",
    "memory": "Memory",
    "executive_function": "Executive function",
    "instrumental_activities": "Instrumental activities",
    "medial_temporal": "Medial temporal",
    "temporoparietal": "Temporoparietal",
    "ventricular_size": "Ventricular size",
}

R234_QUALITY_PROMPT = """You are a clinical reasoning evaluator.

Input includes:
- Full 4-visit follow-up evidence (raw measurements)
- Normative longitudinal change tables (V1->V3, V2->V3, V3->V4 reference)
- R2: recent longitudinal change
- R3: long-term longitudinal change
- R4: risk assessment/predicted progression
- Model-predicted next-visit diagnosis
- Expected next-visit diagnosis (ground-truth)
- Horizon from Visit 3 to Visit 4

Evaluate quality on 6 dimensions (0-5):
- CONSISTENCY
- HISTORICAL_FIDELITY
- PROGNOSTIC_FIDELITY
- STRUCTURAL_SPECIFICITY
- HELPFULNESS
- HUMAN_LIKENESS

Dimension-specific scoring triggers:

1) CONSISTENCY
- If the model's predicted diagnosis mismatches, score<=2
- Internal contradiction within R2-R4 -> score <= 2.
- Mild wording ambiguity without contradiction -> score 3-4.
- Fully coherent and fact-aligned -> score 4-5.
- If diagnosis is correct and no serious clinical consequence would result, minor contradictions or small judgment errors may be tolerated.

2) HISTORICAL_FIDELITY (R2/R3 vs V1-V3 evidence)
- Opposite direction on lots of major domain/systems (stable vs accelerated decline) -> score <= 2.
- Key V1-V3 trend missing -> score 3.
- Core trends correct, some details missing -> score 4.
- Comprehensive and accurate trend capture -> score 5.

3) PROGNOSTIC_FIDELITY (R4 vs V3->V4 reference + expected next diagnosis)
- If the model's predicted diagnosis matches, PROGNOSTIC_FIDELITY should be >= 3,otherwise <=2.
- Opposite prognostic direction or wrong conversion/transition framing -> score <= 2.
- Overly optimistic/pessimistic but partly aligned -> score 3.
- Major systems directionally aligned -> score 4.
- Major + secondary systems aligned with calibrated uncertainty -> score 5.

4) STRUCTURAL_SPECIFICITY
- Generic statements only (e.g., "brain decline") without system separation -> score <= 2.
- Distinguishes cognition vs imaging but little system detail -> score 3.
- Clear separation of at least two named systems/domains with directional statements -> score 4.
- Well-differentiated multi-system structure linked to prognosis -> score 5.

5) HELPFULNESS
- If Model-predicted next-visit diagnosis matches Expected next-visit diagnosis, score >=3, otherwise <=2
- Reasoning present but generic -> score 3.
- Clear reasoning-to-diagnosis linkage -> score 4.
- Clinically actionable framing (what likely drives next-visit status, with calibrated uncertainty) -> score 5.
- If the target narrative's predicted diagnosis mismatches Expected next-visit diagnosis，HELPFULNESS must be <= 3.

6) HUMAN_LIKENESS
- If Model-predicted next-visit diagnosis matches Expected next-visit diagnosis, score >=3, otherwise <=2
- Non-clinical/mechanical style or awkward reasoning flow -> score <= 2.
- Understandable but template-like style -> score 3-4.
- Natural clinician-like synthesis with balanced uncertainty -> score 5.

Calibration rule:
- Use the full 0-5 range.
- Do not default to score 4 when evidence supports score 5.

Evaluation rules:
1) Prioritize evidence alignment over writing style.
2) Do not reward fluent text if factual alignment is weak.
3) The narrative to evaluate is EXACTLY the R2/R3/R4 block below.
4) Do NOT claim "no narrative provided" when R2/R3/R4 text is present.
5) Give 1-2 sentence justification per dimension, concise and concrete.

Demographics/Risk:
{DEMOGRAPHICS_BLOCK}

Known diagnosis at V1/V2/V3:
{DX_HISTORY_BLOCK}

Raw cognitive + MRI measurements (V1~V4):
{RAW_TABLE}

Normative static severity at Visit 3:
{STATIC_TABLE}

Normative longitudinal change:
{LONG_13_23_TABLE}

Normative future reference (V3->V4):
{LONG_34_TABLE}

Candidate narrative to evaluate (target text):
<<<BEGIN_TARGET_NARRATIVE>>>

Horizon (V3->V4): {HORIZON}
Model-predicted next-visit diagnosis: {MODEL_DX}
Expected next-visit diagnosis: {EXPECTED_DX}

R2:
{R2_TEXT}

R3:
{R3_TEXT}

R4:
{R4_TEXT}
<<<END_TARGET_NARRATIVE>>>

Output STRICT JSON only:
{{
  "CONSISTENCY": {{"score": 0, "justification": "..."}},
  "HISTORICAL_FIDELITY": {{"score": 0, "justification": "..."}},
  "PROGNOSTIC_FIDELITY": {{"score": 0, "justification": "..."}},
  "STRUCTURAL_SPECIFICITY": {{"score": 0, "justification": "..."}},
  "HELPFULNESS": {{"score": 0, "justification": "..."}},
  "HUMAN_LIKENESS": {{"score": 0, "justification": "..."}}
}}"""


def _parse_json_obj(text):
    s = str(text or "").strip()
    if not s:
        return None
    try:
        obj = json.loads(s)
        return obj if isinstance(obj, dict) else None
    except Exception:
        pass
    start = s.find("{")
    end = s.rfind("}")
    if start == -1 or end == -1 or end <= start:
        return None
    try:
        obj = json.loads(s[start : end + 1])
        return obj if isinstance(obj, dict) else None
    except Exception:
        return None


def _extract_from_qa_record(rec):
    name = rec.get("name")
    if not name:
        return None, None
    msgs = rec.get("messages")
    if not isinstance(msgs, list):
        return name, None
    assistant = None
    for m in msgs:
        if isinstance(m, dict) and m.get("role") == "assistant":
            assistant = m.get("content")
            break
    if isinstance(assistant, str) and assistant.strip():
        return name, assistant
    return name, None


def _extract_from_infer_record(rec):
    name = rec.get("name")
    if not name:
        return None, None
    raw = rec.get("response")
    if isinstance(raw, str) and raw.strip():
        return name, raw
    return name, None


def _parse_list_like(x):
    if x is None:
        return []
    if isinstance(x, list):
        return x
    s = str(x).strip()
    if not s:
        return []
    try:
        v = ast.literal_eval(s)
        if isinstance(v, list):
            return v
    except Exception:
        pass
    return []


def _fmt_val(v):
    if v is None:
        return "N/A"
    try:
        if pd.isna(v):
            return "N/A"
    except Exception:
        pass
    if isinstance(v, str):
        s = v.strip()
        if not s or s.upper() == "N/A":
            return "N/A"
        return s
    if isinstance(v, (int,)):
        return str(v)
    if isinstance(v, (float,)):
        return f"{v:.3f}"
    return str(v)


def _fmt_grade(v):
    s = str(v).strip() if v is not None else ""
    if not s or s.lower() in {"nan", "<na>"}:
        return "N/A"
    return s.capitalize()


def _pretty_var(var):
    s = str(var)
    if s.startswith("New-"):
        s = s[4:]
    s = s.replace("-Seg", "").replace("-", " ")
    return " ".join(s.split())


def _expected_dx(label_text):
    try:
        arr = ast.literal_eval(str(label_text))
        if isinstance(arr, (list, tuple)) and arr:
            m = {0: "NC", 1: "MCI", 2: "AD"}
            return m.get(int(arr[-1]), "unknown")
    except Exception:
        pass
    return "unknown"


def _dx_history_from_label(label_text):
    out = {"v1": "unknown", "v2": "unknown", "v3": "unknown", "v4": "unknown"}
    try:
        arr = ast.literal_eval(str(label_text))
        if isinstance(arr, (list, tuple)):
            for i, key in enumerate(["v1", "v2", "v3", "v4"]):
                if i < len(arr):
                    try:
                        out[key] = DX_MAP.get(int(arr[i]), "unknown")
                    except Exception:
                        out[key] = "unknown"
    except Exception:
        pass
    return out


def _horizon(row):
    times = _parse_list_like(row.get("Time"))
    if len(times) < 4:
        return "unknown"
    try:
        return f"{float(times[3]) - float(times[2]):.2f} years"
    except Exception:
        return "unknown"


def _build_raw_table(raw_row):
    times = _parse_list_like(raw_row.get("Time"))
    times = (times + ["N/A"] * 4)[:4]
    tstr = "[" + ", ".join(_fmt_val(x) for x in times) + "]"
    lines = [
        "| Variable | Visit time | Visit 1 | Visit 2 | Visit 3 | Visit 4 |",
        "| --- | --- | --- | --- | --- | --- |",
        "| ---- Cognitive Scores ---- |",
    ]
    for var in OG_VARS:
        vals = _parse_list_like(raw_row.get(var))
        vals = (vals + ["N/A"] * 4)[:4]
        lines.append(
            f"| {_pretty_var(var)} | {tstr} | {_fmt_val(vals[0])} | {_fmt_val(vals[1])} | {_fmt_val(vals[2])} | {_fmt_val(vals[3])} |"
        )
    lines.append("| ---- Structural MRI Measures (eTIV-normalized) ---- |")
    for var in ALL_MRI_VARS:
        vals = _parse_list_like(raw_row.get(var))
        vals = (vals + ["N/A"] * 4)[:4]
        lines.append(
            f"| {_pretty_var(var)} | {tstr} | {_fmt_val(vals[0])} | {_fmt_val(vals[1])} | {_fmt_val(vals[2])} | {_fmt_val(vals[3])} |"
        )
    return "\n".join(lines)


def _build_static_table(st_row):
    lines = [
        "| Variable | w-score | Severity Level |",
        "| --- | --- | --- |",
    ]
    for var in OG_VARS + ALL_MRI_VARS:
        w = st_row.get(f"{var}_worsen")
        g = st_row.get(f"{var}_grade2_p90")
        lines.append(f"| {_pretty_var(var)} | {_fmt_val(w)} | {_fmt_grade(g)} |")
    return "\n".join(lines)


def _build_long_13_23_table(dy_row):
    lines = [
        "| Variable | V1->V3 w-score | Level | V2->V3 w-score | Level |",
        "| --- | --- | --- | --- | --- |",
    ]
    for var in OG_VARS + ALL_MRI_VARS:
        z13 = dy_row.get(f"{var}_z13")
        g13 = dy_row.get(f"{var}_grade2p90_13")
        z23 = dy_row.get(f"{var}_z23")
        g23 = dy_row.get(f"{var}_grade2p90_23")
        lines.append(
            f"| {_pretty_var(var)} | {_fmt_val(z13)} | {_fmt_grade(g13)} | {_fmt_val(z23)} | {_fmt_grade(g23)} |"
        )
    return "\n".join(lines)


def _build_long_34_table(dy_row):
    lines = [
        "| Variable | V3->V4 w-score | Level |",
        "| --- | --- | --- |",
    ]
    for var in OG_VARS + ALL_MRI_VARS:
        z34 = dy_row.get(f"{var}_z34")
        g34 = dy_row.get(f"{var}_grade2p90_34")
        lines.append(f"| {_pretty_var(var)} | {_fmt_val(z34)} | {_fmt_grade(g34)} |")
    return "\n".join(lines)


def _build_demographics_block(raw_row):
    age = _parse_list_like(raw_row.get("AGE"))
    age = "[" + ", ".join(_fmt_val(x) for x in (age + ["N/A"] * 4)[:4]) + "]"
    sex = _fmt_val(raw_row.get("PTGENDER"))
    edu = _fmt_val(raw_row.get("PTEDUCAT"))
    apoe = _fmt_val(raw_row.get("APOE4"))
    marry = _fmt_val(raw_row.get("PTMARRY"))
    return (
        f"- Age at baseline: {age}\n"
        f"- Sex: {sex}\n"
        f"- Education (years): {edu}\n"
        f"- APOE ε4 status: {apoe}\n"
        f"- Marital status: {marry}"
    )


def _safe_name(s):
    return re.sub(r"[^\w.\-]+", "_", str(s))


def _base_name(name):
    s = str(name or "")
    m = re.match(r"^([0-9]{3}_S_[0-9]{4})_", s)
    return m.group(1) if m else s


def _get_raw_row(df_raw, name, dyn_row):
    # 1) Prefer explicit row_idx from dynamic csv.
    ridx = dyn_row.get("row_idx")
    try:
        if ridx is not None and str(ridx).strip() != "":
            i = int(float(ridx))
            if 0 <= i < len(df_raw):
                return df_raw.iloc[i]
    except Exception:
        pass

    # 2) Fallback by base subject id.
    base = _base_name(name)
    m = df_raw[df_raw["Name"].astype(str).str.strip() == base]
    if len(m) > 0:
        return m.iloc[0]
    return None


def _extract_visible_context_from_prompt(prompt_text):
    s = str(prompt_text or "")
    if not s.strip():
        return None
    start = s.find("## 1. Patient Demographics and Risk Factors")
    end = s.find("## 6. Hidden Supervisory Information")
    if start == -1:
        return None
    if end == -1 or end <= start:
        return s[start:].strip()
    return s[start:end].strip()


def main():
    parser = argparse.ArgumentParser(
        description="Build direct-call requests for R234 quality6 scoring."
    )
    parser.add_argument("--input", required=True, help="Infer response JSONL (name/response)")
    parser.add_argument(
        "--input-type",
        choices=["infer", "qa"],
        default="infer",
        help="infer: read name/response. qa: read assistant content from messages.",
    )
    parser.add_argument(
        "--task",
        choices=["quality6"],
        default="quality6",
        help="Request type. Only quality6 is supported.",
    )
    parser.add_argument(
        "--raw-csv",
        default="combine_clip_addSeg.csv",
        help="Raw CSV with demographics, diagnosis history, and 4-visit raw measures.",
    )
    parser.add_argument(
        "--static-csv",
        default="",
        help="Static normative CSV at Visit 3.",
    )
    parser.add_argument(
        "--dynamic-csv",
        default="",
        help="CSV with *_grade2p90_{13,23,34}, Label, Time.",
    )
    parser.add_argument("--output", required=True, help="Output request JSONL for run_requests_direct.py")
    parser.add_argument("--model", default="gpt-5.2")
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--top-p", type=float, default=1.0)
    parser.add_argument("--max-output-tokens", type=int, default=900)
    parser.add_argument("--sample-dir", default=None)
    parser.add_argument("--sample-count", type=int, default=0)
    args = parser.parse_args()

    df_raw = pd.read_csv(args.raw_csv)
    df_static = pd.read_csv(args.static_csv).set_index("Name")
    df = pd.read_csv(args.dynamic_csv).set_index("Name")
    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    sample_dir = Path(args.sample_dir) if args.sample_dir else None
    if sample_dir:
        sample_dir.mkdir(parents=True, exist_ok=True)

    written = 0
    skipped = 0
    sampled = 0
    with Path(args.input).open("r", encoding="utf-8") as fin, out_path.open(
        "w", encoding="utf-8"
    ) as fout:
        for line in fin:
            if not line.strip():
                continue
            rec = json.loads(line)
            if args.input_type == "qa":
                name, raw_response = _extract_from_qa_record(rec)
            else:
                name, raw_response = _extract_from_infer_record(rec)

            if (
                not name
                or not raw_response
                or name not in df.index
            ):
                skipped += 1
                continue

            obj = _parse_json_obj(raw_response)
            if not isinstance(obj, dict):
                skipped += 1
                continue

            r2 = str(obj.get("recent_longitudinal_change") or "").strip()
            r3 = str(obj.get("long_term_longitudinal_change") or "").strip()
            r4 = str(obj.get("risk_assessment_and_predicted_progression") or "").strip()
            if not r2 or not r3 or not r4:
                skipped += 1
                continue

            row = df.loc[name]

            raw_row = _get_raw_row(df_raw, name, row)
            if raw_row is None or name not in df_static.index:
                skipped += 1
                continue
            st_row = df_static.loc[name]
            dx = _expected_dx(row.get("Label"))
            hz = _horizon(row)
            dx_hist = _dx_history_from_label(row.get("Label"))
            model_dx = str(
                obj.get("predicted_dx_visit_4")
                or obj.get("predicted_dx_next_visit")
                or "UNKNOWN"
            ).strip().upper()
            prompt = R234_QUALITY_PROMPT.format(
                HORIZON=hz,
                MODEL_DX=(model_dx if model_dx in DX_MAP.values() else "UNKNOWN"),
                EXPECTED_DX=dx,
                DEMOGRAPHICS_BLOCK=_build_demographics_block(raw_row),
                DX_HISTORY_BLOCK=(
                    f"- Visit 1 diagnosis: {dx_hist['v1']}\n"
                    f"- Visit 2 diagnosis: {dx_hist['v2']}\n"
                    f"- Visit 3 diagnosis (current): {dx_hist['v3']}"
                ),
                RAW_TABLE=_build_raw_table(raw_row),
                STATIC_TABLE=_build_static_table(st_row),
                LONG_13_23_TABLE=_build_long_13_23_table(row),
                LONG_34_TABLE=_build_long_34_table(row),
                R2_TEXT=r2,
                R3_TEXT=r3,
                R4_TEXT=r4,
            )
            custom_id = f"{name}::r234_quality6"

            req = {
                "custom_id": custom_id,
                "method": "POST",
                "url": "/v1/responses",
                "body": {
                    "model": args.model,
                    "input": [{"role": "user", "content": [{"type": "input_text", "text": prompt}]}],
                    "temperature": args.temperature,
                    "top_p": args.top_p,
                    "max_output_tokens": args.max_output_tokens,
                },
            }
            fout.write(json.dumps(req, ensure_ascii=False) + "\n")
            written += 1

            if sample_dir and sampled < max(0, args.sample_count):
                (sample_dir / f"{_safe_name(custom_id)}.txt").write_text(prompt, encoding="utf-8")
                sampled += 1

    print(f"Wrote {written} -> {out_path}")
    print(f"Skipped {skipped}")
    if sample_dir:
        print(f"Sample prompts: {sampled} -> {sample_dir}")


if __name__ == "__main__":
    main()
