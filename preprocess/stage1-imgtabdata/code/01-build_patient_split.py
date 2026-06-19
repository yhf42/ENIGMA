#!/usr/bin/env python3
"""
Build the patient-level ADNI split table used before clip construction.

Inputs
------
1. ADNIMERGE.csv.
2. A preprocessed MRI root organized as: (Run preprocess/code/07-run_fastsurfer_batch.py will produce same results)
   <image-root>/<PTID>/<scan-date>/t1_1mm_mni.nii. # Freesurfer Preprocessed MRI T1
   <image-root>/<PTID>/<scan-date>/t1_1mm_synthseg_mni.nii. # Corresponding Segmentation Files 

Outputs
-------
The main output is an Excel file equivalent to
`ADNI_split_table/6-patient_Split_811.xlsx`.  Each row is one patient with:
RID, PTID, VISCODE list, EXAMDATE list, integer DX list, IMGPath list,
SEGPath list, ActualScanningTime list, VisitLength, and Type
(train/validation/test).  The split is patient-level, random, and uses a fixed
seed by default.
"""

from __future__ import annotations

import argparse
import glob
import os
from collections import Counter
from datetime import datetime
from pathlib import Path
from typing import Iterable, List, Tuple

import numpy as np
import pandas as pd
from tqdm import tqdm

LABEL_MAPPING = {"CN": 0, "MCI": 1, "Dementia": 2}


def _parse_date(value: str) -> datetime | None:
    for fmt in ("%Y-%m-%d", "%m/%d/%Y"):
        try:
            return datetime.strptime(str(value), fmt)
        except ValueError:
            continue
    return None


def load_patient_sequences(adnimerge_csv: str) -> pd.DataFrame:
    """Load ADNIMERGE and aggregate non-missing diagnosis records by patient."""
    df = pd.read_csv(adnimerge_csv)
    df = df[["RID", "PTID", "VISCODE", "EXAMDATE", "DX"]].dropna(subset=["DX"])
    df["EXAMDATE_dt"] = pd.to_datetime(df["EXAMDATE"])
    df = df.sort_values(["PTID", "EXAMDATE_dt"])

    seq_df = df.groupby("PTID").agg({
        "RID": "first",
        "VISCODE": list,
        "EXAMDATE": list,
        "DX": list,
    }).reset_index()
    seq_df = seq_df[["RID", "PTID", "VISCODE", "EXAMDATE", "DX"]]
    seq_df["DX"] = seq_df["DX"].apply(lambda values: [LABEL_MAPPING[x] for x in values])
    return seq_df


def get_sorted_scan_candidates(image_root: str, ptid: str) -> List[Tuple[str, datetime, str, str]]:
    """Return sorted scan candidates with both image and segmentation files."""
    pattern = os.path.join(image_root, ptid, "*", "t1_1mm_mni.nii")
    rows = []
    for img_file in glob.glob(pattern):
        scan_date = os.path.basename(os.path.dirname(img_file))
        scan_dt = _parse_date(scan_date)
        if scan_dt is None:
            continue
        seg_file = os.path.join(os.path.dirname(img_file), "t1_1mm_synthseg_mni.nii")
        if not os.path.exists(seg_file):
            continue
        img_rel = os.path.join(ptid, scan_date, "t1_1mm_mni.nii")
        seg_rel = os.path.join(ptid, scan_date, "t1_1mm_synthseg_mni.nii")
        rows.append((scan_date, scan_dt, img_rel, seg_rel))
    rows.sort(key=lambda x: x[1])
    return rows


def match_scans_to_visits(
    scan_candidates: List[Tuple[str, datetime, str, str]],
    examdates: Iterable[str],
    viscodes: Iterable[str],
    dx_labels: Iterable[int],
    date_range_days: int,
):
    """Match the i-th sorted scan to the i-th sorted clinical visit within a date window."""
    img_list, seg_list, scan_dates = [], [], []
    kept_examdates, kept_viscodes, kept_dx = [], [], []

    examdates = list(examdates)
    viscodes = list(viscodes)
    dx_labels = list(dx_labels)
    n = min(len(scan_candidates), len(examdates), len(viscodes), len(dx_labels))

    for i in range(n):
        scan_date, scan_dt, img_rel, seg_rel = scan_candidates[i]
        exam_dt = _parse_date(examdates[i])
        if exam_dt is None:
            continue
        if abs((scan_dt - exam_dt).days) <= date_range_days:
            img_list.append(img_rel)
            seg_list.append(seg_rel)
            scan_dates.append(scan_date)
            kept_examdates.append(examdates[i])
            kept_viscodes.append(viscodes[i])
            kept_dx.append(dx_labels[i])

    return img_list, seg_list, scan_dates, kept_examdates, kept_viscodes, kept_dx


def attach_image_paths(seq_df: pd.DataFrame, image_root: str, date_range_days: int) -> pd.DataFrame:
    """Attach matched image paths and remove unmatched visits from each patient row."""
    result = seq_df.copy()
    for col in ["IMGPath", "SEGPath", "ActualScanningTime"]:
        result[col] = None

    for idx, row in tqdm(result.iterrows(), total=len(result), desc="Matching scans"):
        scans = get_sorted_scan_candidates(image_root, row["PTID"])
        matched = match_scans_to_visits(
            scans,
            row["EXAMDATE"],
            row["VISCODE"],
            row["DX"],
            date_range_days,
        )
        img_list, seg_list, scan_dates, examdates, viscodes, dx = matched
        result.at[idx, "IMGPath"] = img_list
        result.at[idx, "SEGPath"] = seg_list
        result.at[idx, "ActualScanningTime"] = scan_dates
        result.at[idx, "EXAMDATE"] = examdates
        result.at[idx, "VISCODE"] = viscodes
        result.at[idx, "DX"] = dx
    result["VisitLength"] = result["IMGPath"].apply(len)
    return result


def assign_patient_split(valid_df: pd.DataFrame, seed: int = 42) -> pd.DataFrame:
    """Assign train/validation/test labels at patient level using an 8:1:1 ratio."""
    rng = np.random.default_rng(seed)
    n = len(valid_df)
    n_val = int(n * 0.1)
    n_test = int(n * 0.1)
    n_train = n - n_val - n_test
    labels = np.array(["train"] * n_train + ["validation"] * n_val + ["test"] * n_test)
    rng.shuffle(labels)
    out = valid_df.copy()
    out["Type"] = labels
    return out


def split_summary(df: pd.DataFrame) -> pd.DataFrame:
    """Create a compact split summary for auditing."""
    rows = []
    for split, sub in df.groupby("Type"):
        last_dx = sub["DX"].apply(lambda x: x[-1] if x else np.nan)
        invariant = sub["DX"].apply(lambda x: len(set(x)) == 1 if x else False)
        rows.append({
            "Split": split,
            "Patients": len(sub),
            "Visits": int(sub["VisitLength"].sum()),
            "LastDX0": int((last_dx == 0).sum()),
            "LastDX1": int((last_dx == 1).sum()),
            "LastDX2": int((last_dx == 2).sum()),
            "Invariant": int(invariant.sum()),
            "Variant": int((~invariant).sum()),
        })
    return pd.DataFrame(rows)


def save_split_excel(df: pd.DataFrame, output_excel: str) -> None:
    """Save the patient table and distribution summary to an Excel workbook."""
    Path(output_excel).parent.mkdir(parents=True, exist_ok=True)
    with pd.ExcelWriter(output_excel, engine="openpyxl") as writer:
        df.to_excel(writer, sheet_name="PatientData", index=False)
        split_summary(df).to_excel(writer, sheet_name="Distribution", index=False)
        pd.DataFrame([
            ["Description", "Patients with at least four matched visits, split at patient level."],
            ["DX mapping", "CN=0, MCI=1, Dementia=2"],
        ]).to_excel(writer, sheet_name="README", index=False, header=False)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build ADNI patient split table.")
    parser.add_argument("--adnimerge", default="ADNI/source_data/ADNIMERGE.csv")
    parser.add_argument("--image-root", default="use your database path")
    parser.add_argument("--output", default="ADNI/ADNI_split_table/6-patient_Split_811.xlsx")
    parser.add_argument("--min-visits", type=int, default=4)
    parser.add_argument("--date-range-days", type=int, default=90)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    seq_df = load_patient_sequences(args.adnimerge)
    matched_df = attach_image_paths(seq_df, args.image_root, args.date_range_days)
    valid_df = matched_df[matched_df["VisitLength"] >= args.min_visits].reset_index(drop=True)
    split_df = assign_patient_split(valid_df, seed=args.seed)
    save_split_excel(split_df, args.output)
    print(f"Saved patient split table to {args.output}")


if __name__ == "__main__":
    main()
