#!/usr/bin/env python3
"""
Create the minimal patient-level longitudinal table needed before clip building.

This step enriches the patient split workbook with visit-aligned variables from
ADNIMERGE.csv.  The retained variables are narrowed to the real downstream use
of `ADNIVar.USE_PRETRAINED_VARIABLES` in TextTimeSeqBrainTabularDataset.py.

Output
------
`patient_split_811_table.xlsx`, one row per retained patient.  Visit-varying
columns are stored as ordered Python lists aligned to the matched VISCODE list.
Static columns remain scalar when all visits have the same value for a patient.

The FastSurfer-derived `*-Seg` variables and `eTIV-seg` are not available at
this stage.  They are added later by `09-update_brain_volume.py`.
"""

from __future__ import annotations

import argparse
import ast
from pathlib import Path
from typing import Any, Dict, Iterable, List

import pandas as pd
from tqdm import tqdm


MISSING_VALUE = "N/A"

# Variables required before FastSurfer augmentation for the current
# USE_PRETRAINED_VARIABLES training path.  The `M` column is required to compute
# relative clip times and age at the first clip visit.
ADNIMERGE_VARIABLES = [
    "APOE4",
    "AGE",
    "PTEDUCAT",
    "PTETHCAT",
    "PTGENDER",
    "PTMARRY",
    "PTRACCAT",
    "LDELTOTAL",
    "TRABSCOR",
    "FAQ",
    "ADAS13",
    "MMSE",
    "CDRSB",
    "M",
]


def parse_viscode_list(value: Any) -> List[str]:
    """Parse VISCODE values from the patient split table."""
    if isinstance(value, list):
        return [str(v) for v in value]
    if pd.isna(value):
        return []
    if isinstance(value, str):
        stripped = value.strip()
        if stripped.startswith("[") and stripped.endswith("]"):
            try:
                parsed = ast.literal_eval(stripped)
                if isinstance(parsed, list):
                    return [str(v) for v in parsed]
            except (ValueError, SyntaxError):
                pass
    return [str(value)]


def clean_value(value: Any) -> Any:
    """Use the archived missing-value marker for empty ADNIMERGE cells."""
    if pd.isna(value) or value == "":
        return MISSING_VALUE
    if isinstance(value, str) and value.strip() == "":
        return MISSING_VALUE
    return value


def collect_for_patient(
    ptid: str,
    viscodes: Iterable[str],
    adnimerge_df: pd.DataFrame,
    variables: Iterable[str],
) -> Dict[str, List[Any]]:
    """Collect ordered variable values for one patient and one VISCODE list."""
    patient_rows = adnimerge_df[adnimerge_df["PTID"] == ptid]
    output = {var: [] for var in variables}

    for viscode in viscodes:
        matched = patient_rows[patient_rows["VISCODE"] == viscode]
        if matched.empty:
            for var in variables:
                output[var].append(MISSING_VALUE)
            continue

        row = matched.iloc[0]
        for var in variables:
            output[var].append(clean_value(row[var]) if var in row.index else MISSING_VALUE)

    return output


def collapse_if_static(values: List[Any]) -> Any:
    """Keep patient-static variables as scalars and visit-varying variables as lists."""
    if not values:
        return []
    first = values[0]
    if all(v == first for v in values):
        return first
    return values


def create_longitudinal_table(input_excel: str, adnimerge_csv: str, output_path: str) -> pd.DataFrame:
    """Create and save the minimal longitudinal patient table."""
    patient_df = pd.read_excel(input_excel)
    adnimerge_df = pd.read_csv(adnimerge_csv)

    missing_columns = [c for c in ["PTID", "VISCODE"] if c not in patient_df.columns]
    if missing_columns:
        raise ValueError(f"Patient table is missing columns: {missing_columns}")

    for var in ADNIMERGE_VARIABLES:
        if var not in adnimerge_df.columns:
            raise ValueError(f"ADNIMERGE.csv is missing required column: {var}")
        patient_df[var] = None

    for idx, row in tqdm(patient_df.iterrows(), total=len(patient_df), desc="Collecting ADNIMERGE variables"):
        viscodes = parse_viscode_list(row["VISCODE"])
        collected = collect_for_patient(row["PTID"], viscodes, adnimerge_df, ADNIMERGE_VARIABLES)
        for var, values in collected.items():
            patient_df.at[idx, var] = collapse_if_static(values)

    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    patient_df.to_excel(output, index=False)
    return patient_df


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Create minimal ADNI longitudinal variable table.")
    parser.add_argument("--input", default="ADNI/ADNI_split_table/6-patient_Split_811.xlsx")
    parser.add_argument("--adnimerge", default="ADNI/source_data/ADNIMERGE.csv")
    parser.add_argument("--output", default="ADNI/ADNI_Longi_table/patient_split_811_table.xlsx")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    df = create_longitudinal_table(args.input, args.adnimerge, args.output)
    print(f"Saved {len(df)} patient rows to {args.output}")


if __name__ == "__main__":
    main()
