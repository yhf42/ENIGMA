#!/usr/bin/env python3
"""
Populate additional brain volume columns based on all_t1_aseg_DKT.csv.

For each row in data/combine_clips.xlsx:
1. Parse IMGPath (stringified list) to get the ordered Time values
   (second path segment of each entry).
2. For each (PTID, Time), look up the matching row in all_t1_aseg_DKT.csv.
3. Compute derived volumes and collect them as a list per row, keeping the
   same order as IMGPath.
4. Save the updated dataframe to combine_clip_addSeg.xlsx (or a custom path
   via --output).
"""

from __future__ import annotations

import argparse
import ast
from typing import Dict, Iterable, List, Optional

import pandas as pd


def normalize_time(value: str) -> Optional[str]:
    """Convert date-like strings to a zero-padded YYYY-MM-DD format."""
    s = str(value).strip()
    if not s:
        return None

    ts = pd.to_datetime(s, errors="coerce")
    if pd.isna(ts):
        return None
    return ts.strftime("%Y-%m-%d")


def parse_img_paths(img_path_str: str) -> List[str]:
    """Return ordered Time strings extracted from IMGPath."""
    try:
        paths = ast.literal_eval(img_path_str)
    except Exception:
        return []
    if not isinstance(paths, list):
        return []

    times: List[str] = []
    for p in paths:
        parts = str(p).split("/")
        if len(parts) >= 2:
            t = normalize_time(parts[1])
            if t:
                times.append(t)
    return times


def build_lookup(df: pd.DataFrame) -> Dict[tuple, pd.Series]:
    """Map (PatientID, Time) -> row for quick access."""
    lookup: Dict[tuple, pd.Series] = {}
    for _, row in df.iterrows():
        t = normalize_time(row["Time"])
        if t:
            lookup[(row["PatientID"], t)] = row
    return lookup


def compute_metrics(
    record: Optional[pd.Series],
    ctx_columns: Iterable[str],
) -> Dict[str, Optional[float]]:
    """
    Compute all derived metrics for a single timepoint.

    Calculation rules (matching dataset column names):
    - Entorhinal-Seg: ctx-entorhinal
    - Fusiform-Seg: ctx-fusiform
    - MidTemp-Seg: ctx-middletemporal
    - Hippocampus-Seg: Hippocampus
    - Ventricles-Seg: Lateral-Ventricle + Inf-Lat-Vent + 3rd-Ventricle + 4th-Ventricle
    - WholeBrain-Seg: BrainSegVol
    - MaskVol-Seg: MaskVol
    - New-Amygdala-Seg: Amygdala
    - New-Parahippocampal-Seg: ctx-parahippocampal
    - New-Precuneus-Seg: ctx-precuneus
    - New-Superior-Parietal: ctx-superiorparietal
    - New-LateralVentricle-Seg: Lateral-Ventricle
    - New-FrontalLobe-Seg: ctx-superiorfrontal + ctx-rostralmiddlefrontal + ctx-caudalmiddlefrontal
                               + ctx-lateralorbitofrontal + ctx-medialorbitofrontal
                               + ctx-parsopercularis + ctx-parsorbitalis + ctx-parstriangularis
                               + ctx-precentral
    - New-TemporalLobe-Seg: ctx-entorhinal + ctx-parahippocampal + ctx-fusiform + ctx-superiortemporal
                             + ctx-middletemporal + ctx-inferiortemporal + ctx-transversetemporal
    - New-ParietalLobe-Seg: ctx-superiorparietal + ctx-inferiorparietal + ctx-supramarginal
                             + ctx-postcentral + ctx-precuneus
    - New-OccipitalLobe-Seg: ctx-lateraloccipital + ctx-cuneus + ctx-pericalcarine + ctx-lingual
    - New-CerebralCortex-Seg: sum of all ctx-* cortical regions
    """
    if record is None:
        return {key: None for key in TARGET_COLUMNS}

    def g(col: str) -> float:
        return float(record[col])

    # Cortex lists for grouped sums.
    frontal_cols = [
        "ctx-superiorfrontal",
        "ctx-rostralmiddlefrontal",
        "ctx-caudalmiddlefrontal",
        "ctx-lateralorbitofrontal",
        "ctx-medialorbitofrontal",
        "ctx-parsopercularis",
        "ctx-parsorbitalis",
        "ctx-parstriangularis",
        "ctx-precentral",
    ]
    temporal_cols = [
        "ctx-entorhinal",
        "ctx-parahippocampal",
        "ctx-fusiform",
        "ctx-superiortemporal",
        "ctx-middletemporal",
        "ctx-inferiortemporal",
        "ctx-transversetemporal",
    ]
    parietal_cols = [
        "ctx-superiorparietal",
        "ctx-inferiorparietal",
        "ctx-supramarginal",
        "ctx-postcentral",
        "ctx-precuneus",
    ]
    occipital_cols = [
        "ctx-lateraloccipital",
        "ctx-cuneus",
        "ctx-pericalcarine",
        "ctx-lingual",
    ]

    metrics = {
        "Entorhinal-Seg": g("ctx-entorhinal"),
        "Fusiform-Seg": g("ctx-fusiform"),
        "MidTemp-Seg": g("ctx-middletemporal"),
        "Hippocampus-Seg": g("Hippocampus"),
        "Ventricles-Seg": g("Lateral-Ventricle") + g("Inf-Lat-Vent") + g("3rd-Ventricle") + g("4th-Ventricle"),
        "WholeBrain-Seg": g("BrainSegVol"),
        "MaskVol-Seg": g("MaskVol"),
        "eTIV-seg": g('eTIV'),
        "New-Amygdala-Seg": g("Amygdala"),
        "New-Parahippocampal-Seg": g("ctx-parahippocampal"),
        "New-Precuneus-Seg": g("ctx-precuneus"),
        "New-Superior-Parietal": g("ctx-superiorparietal"),
        "New-LateralVentricle-Seg": g("Lateral-Ventricle"),
        "New-FrontalLobe-Seg": sum(g(col) for col in frontal_cols),
        "New-TemporalLobe-Seg": sum(g(col) for col in temporal_cols),
        "New-ParietalLobe-Seg": sum(g(col) for col in parietal_cols),
        "New-OccipitalLobe-Seg": sum(g(col) for col in occipital_cols),
        "New-CerebralCortex-Seg": sum(g(col) for col in ctx_columns),
    }
    return metrics


TARGET_COLUMNS = [
    "Entorhinal-Seg",
    "Fusiform-Seg",
    "MidTemp-Seg",
    "Hippocampus-Seg",
    "Ventricles-Seg",
    "WholeBrain-Seg",
    "MaskVol-Seg",
    "eTIV-seg",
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


def main() -> None:
    parser = argparse.ArgumentParser(description="Update brain volumes for combine_clips.xlsx")
    parser.add_argument(
        "--combine-clips",
        required=True,
        help="Input combine_clips.xlsx path.",
    )
    parser.add_argument(
        "--aseg-csv",
        required=True,
        help="Input all_t1_aseg_DKT.csv path produced by 08-collect_stats_csv.py.",
    )
    parser.add_argument(
        "--output",
        required=True,
        help="Output combine_clip_addSeg.xlsx path.",
    )
    args = parser.parse_args()

    combine_df = pd.read_excel(args.combine_clips)
    aseg_df = pd.read_csv(args.aseg_csv)

    ctx_columns = [c for c in aseg_df.columns if c.startswith("ctx-")]
    lookup = build_lookup(aseg_df)

    # Prepare containers for new columns.
    new_cols: Dict[str, List[List[Optional[float]]]] = {col: [] for col in TARGET_COLUMNS}

    for _, row in combine_df.iterrows():
        ptid = row["PTID"]
        times = parse_img_paths(str(row["IMGPath"]))
        metrics_per_time = []

        for t in times:
            metrics_per_time.append(
                compute_metrics(lookup.get((ptid, t)), ctx_columns)
            )

        # Attach ordered lists for each target column.
        for col in TARGET_COLUMNS:
            new_cols[col].append([m[col] for m in metrics_per_time])

        if len(times) == 0:
            print(f"[warn] No times parsed for PTID={ptid} IMGPath={row['IMGPath']}")

    # Merge new columns into the dataframe.
    for col, values in new_cols.items():
        combine_df[col] = values

    combine_df.to_excel(args.output, index=False)
    print(f"Saved updated dataframe with added volumes to {args.output}")


if __name__ == "__main__":
    main()
