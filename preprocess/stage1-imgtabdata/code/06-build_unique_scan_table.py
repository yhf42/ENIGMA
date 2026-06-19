#!/usr/bin/env python3
"""
Create the unique-scan table required before FastSurfer processing.

Input
-----
`combine_clips.xlsx`, specifically the `IMGPath` column containing four
relative image paths per clip.

Output
------
A CSV with one row per unique scan and columns:
Name, Time, Path

`Path` points to the original T1 NIfTI file used by FastSurfer.  This table is
fed to `07-run_fastsurfer_batch.py --eval-csv`.
"""

from __future__ import annotations

import argparse
import ast
from pathlib import Path
from typing import Iterable, List

import pandas as pd


def parse_img_paths(value) -> List[str]:
    """Parse a stringified IMGPath list."""
    if isinstance(value, list):
        return value
    if isinstance(value, str):
        parsed = ast.literal_eval(value)
        if isinstance(parsed, list):
            return parsed
    return []


def time_variants(raw_time: str) -> List[str]:
    """Return padded and unpadded date directory variants."""
    normalized = str(raw_time).replace("/", "-")
    variants = [normalized]
    try:
        dt = pd.to_datetime(normalized)
        for candidate in (dt.strftime("%Y-%m-%d"), f"{dt.year}-{dt.month}-{dt.day}"):
            if candidate not in variants:
                variants.append(candidate)
    except Exception:
        pass
    return variants


def build_unique_scan_table(combine_clips: str, original_t1_root: str, output_csv: str) -> pd.DataFrame:
    """Flatten all clip image paths and map each unique scan to an original T1 path."""
    df = pd.read_excel(combine_clips, usecols=["IMGPath"])
    all_paths = []
    for value in df["IMGPath"].dropna():
        all_paths.extend(parse_img_paths(value))

    rows = []
    root = Path(original_t1_root)
    for rel_path in sorted(set(all_paths)):
        parts = str(rel_path).split("/")
        if len(parts) < 2:
            continue
        name, scan_time = parts[0], parts[1]
        found = ""
        for candidate_time in time_variants(scan_time):
            candidate = root / name / candidate_time / "t1.nii"
            if candidate.is_file():
                found = str(candidate)
                break
        rows.append({"Name": name, "Time": scan_time, "Path": found})

    out_df = pd.DataFrame(rows)
    Path(output_csv).parent.mkdir(parents=True, exist_ok=True)
    out_df.to_csv(output_csv, index=False)
    return out_df


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build unique ADNI scan table for FastSurfer.")
    parser.add_argument("--combine-clips", default="ADNI/ADNI_convert_seq/combine_clips.xlsx")
    parser.add_argument("--original-t1-root", default="use your database path")
    parser.add_argument("--output", default="ADNI/BrainSeg/data/original_files.csv")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    df = build_unique_scan_table(args.combine_clips, args.original_t1_root, args.output)
    missing = int((df["Path"] == "").sum()) if "Path" in df.columns else 0
    print(f"Saved {len(df)} unique scans to {args.output}; missing original T1 paths: {missing}")


if __name__ == "__main__":
    main()
