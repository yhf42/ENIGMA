#!/usr/bin/env python3
"""
Build the clip-level ADNI metadata table used by ADNI_convert_seq.

Input
-----
The longitudinal patient table produced from ADNIMERGE and the patient split.

Outputs
-------
`combine_clips.xlsx`, where each row is one four-visit clip.  The table
contains split Type, clip Name, relative Time list, Label list, IMGPath list,
SEGPath list, PTID, selected static variables, selected temporal variables, and
ConvertStatus (`convert` or `constant`).  This table is the direct input for
`04-make_data_ADNI_convert_seq.py` and is later augmented with FastSurfer
brain-volume columns by `09-update_brain_volume.py`.

Current training use
--------------------
The downstream `TextTimeSeqBrainTabularDataset.py` uses only
`ADNIVar.USE_PRETRAINED_VARIABLES` plus `Label`, `Time`, `Name`, `Type`, and
image files.  This archived script therefore uses a minimal fixed variable list
instead of the historical variable-selection workbook.
"""

from __future__ import annotations

import argparse
import ast
from itertools import combinations
from pathlib import Path
from typing import Any, Iterable, List

import pandas as pd

BASE_COLUMNS = [
    "RID", "PTID", "VISCODE", "EXAMDATE", "DX", "IMGPath", "SEGPath",
    "ActualScanningTime", "VisitLength", "Type", "M",
]

PRE_FASTSURFER_VARIABLES = [
    "APOE4", "AGE", "PTEDUCAT", "PTETHCAT", "PTGENDER", "PTMARRY", "PTRACCAT",
    "LDELTOTAL", "TRABSCOR", "FAQ", "ADAS13", "MMSE", "CDRSB",
]

DEFAULT_SHOW_COLUMNS = [
    "Type", "Name", "Time", "Label", "IMGPath", "SEGPath", "PTID",
    *PRE_FASTSURFER_VARIABLES,
]


def parse_list(value: Any) -> Any:
    """Parse stringified Python lists while leaving scalar values unchanged."""
    if isinstance(value, str):
        stripped = value.strip()
        if stripped.startswith("[") and stripped.endswith("]"):
            try:
                return ast.literal_eval(stripped)
            except (ValueError, SyntaxError):
                return value
    return value


def truncate_before_first_ad(dx_seq: List[int]) -> List[int]:
    """Keep visits through the first AD/Dementia label (DX=2), inclusive."""
    for idx, value in enumerate(dx_seq):
        if value == 2:
            return dx_seq[: idx + 1]
    return dx_seq


def find_change_points(dx_seq: List[int]) -> List[int]:
    """Return indices t where dx[t] differs from dx[t-1]."""
    return [idx for idx in range(1, len(dx_seq)) if dx_seq[idx] != dx_seq[idx - 1]]


def get_convert_clip_indices(dx_seq: List[int], clip_window: int = 4) -> List[List[int]]:
    """Build all four-visit clips that end at a change point."""
    clips = []
    for t in find_change_points(dx_seq):
        if t < clip_window - 1:
            continue
        previous_idx = t - 1
        for prefix in combinations(range(previous_idx), clip_window - 2):
            clips.append(list(prefix) + [previous_idx, t])
    return clips


def get_constant_clip_indices(dx_seq: List[int], clip_window: int = 4) -> List[List[int]]:
    """Build consecutive stable CN or stable MCI clips."""
    clips = []
    for start in range(len(dx_seq) - clip_window + 1):
        window = dx_seq[start:start + clip_window]
        if all(x == 0 for x in window) or all(x == 1 for x in window):
            clips.append(list(range(start, start + clip_window)))
    return clips


def process_patient_rows(df: pd.DataFrame, clip_window: int = 4) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return raw convert and constant clip metadata before list-column extraction."""
    convert_rows = []
    constant_rows = []

    for _, row in df.iterrows():
        parsed = {col: parse_list(row[col]) for col in df.columns}
        dx_seq = parsed.get("DX")
        if not isinstance(dx_seq, list) or len(dx_seq) < clip_window:
            continue

        for idx, indices in enumerate(get_constant_clip_indices(dx_seq, clip_window)):
            out = parsed.copy()
            out["ClipIndices"] = indices
            out["ClipDX"] = [dx_seq[i] for i in indices]
            out["Name"] = f"{row['PTID']}_constant_{idx}"
            out["ConvertStatus"] = "constant"
            constant_rows.append(out)

        truncated_dx = truncate_before_first_ad(dx_seq.copy())
        if len(truncated_dx) < clip_window:
            continue
        for idx, indices in enumerate(get_convert_clip_indices(truncated_dx, clip_window)):
            out = parsed.copy()
            out["ClipIndices"] = indices
            out["ClipDX"] = [truncated_dx[i] for i in indices]
            out["Name"] = f"{row['PTID']}_convert_{idx}"
            out["ConvertStatus"] = "convert"
            convert_rows.append(out)

    return pd.DataFrame(convert_rows), pd.DataFrame(constant_rows)


def safe_extract(value: Any, indices: Iterable[int]) -> Any:
    """Extract selected timepoints from list-like values; keep scalars unchanged."""
    if not isinstance(value, list):
        return value
    return [value[i] for i in indices if 0 <= i < len(value)]


def compute_relative_time_from_month(month_list: List[float]) -> List[float]:
    """Convert ADNI month values into years relative to the first clip visit."""
    base = month_list[0]
    return [round((x - base) / 12, 2) for x in month_list]


def extract_clip_columns(df: pd.DataFrame, list_columns: List[str]) -> pd.DataFrame:
    """Apply clip indices to all list-like columns and produce final clip fields."""
    out = df.copy()
    for col in list_columns:
        out[col] = out.apply(lambda row: safe_extract(row[col], row["ClipIndices"]), axis=1)
    out["Time"] = out["M"].apply(compute_relative_time_from_month)
    out["AGE"] = out.apply(lambda row: round(row["AGE"] + row["M"][0] / 12, 2), axis=1)
    out = out.rename(columns={"ClipDX": "Label"})
    return out


def load_selected_patient_table(patient_table: str) -> pd.DataFrame:
    """Load the patient table and keep only fields needed for current training."""
    patient_df = pd.read_excel(patient_table)
    selected = BASE_COLUMNS + [c for c in PRE_FASTSURFER_VARIABLES if c in patient_df.columns and c not in BASE_COLUMNS]
    missing = [c for c in BASE_COLUMNS if c not in patient_df.columns]
    if missing:
        raise ValueError(f"Patient table is missing required columns: {missing}")
    return patient_df[selected]


def build_clip_table(patient_table: str, output: str, clip_window: int = 4) -> pd.DataFrame:
    """Build and save the combined convert/constant clip table."""
    patient_df = load_selected_patient_table(patient_table)
    df_convert, df_constant = process_patient_rows(patient_df, clip_window=clip_window)

    instance_columns = [
        "RID", "PTID", "VisitLength", "Type", "APOE4", "AGE", "PTEDUCAT",
        "PTETHCAT", "PTGENDER", "PTMARRY", "PTRACCAT", "ClipIndices", "ClipDX", "Name",
        "ConvertStatus",
    ]
    list_columns = [c for c in df_convert.columns if c not in instance_columns]

    convert_clips = extract_clip_columns(df_convert, list_columns)
    constant_clips = extract_clip_columns(df_constant, list_columns)
    all_clips = pd.concat([convert_clips, constant_clips], ignore_index=True)

    existing_show_columns = [c for c in DEFAULT_SHOW_COLUMNS if c in all_clips.columns]
    final_df = all_clips[existing_show_columns + ["ConvertStatus"]]
    Path(output).parent.mkdir(parents=True, exist_ok=True)
    final_df.to_excel(output, index=False)
    return final_df


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build ADNI convert/constant clip table.")
    parser.add_argument("--patient-table", default="ADNI/ADNI_Longi_table/patient_split_811_table.xlsx")
    parser.add_argument("--output", default="ADNI/ADNI_convert_seq/combine_clips.xlsx")
    parser.add_argument("--clip-window", type=int, default=4)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    df = build_clip_table(args.patient_table, args.output, args.clip_window)
    print(f"Saved {len(df)} clips to {args.output}")


if __name__ == "__main__":
    main()
