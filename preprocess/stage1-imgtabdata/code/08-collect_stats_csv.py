#!/usr/bin/env python3
"""
Aggregate FastSurfer `*_aseg+DKT.stats` files into one CSV table.

Input
-----
A FastSurfer output root organized by `07-run_fastsurfer_batch.py` as:
<root>/<PatientID>/<Time>/<FastSurfer subject>/stats/*_aseg+DKT.stats

Output
------
`all_t1_aseg_DKT.csv`, containing PatientID, Time, BrainSegVol, MaskVol, eTIV,
and merged regional volumes.  Left/right hemisphere structures are summed into
one bilateral region name.  This table is consumed by
`09-update_brain_volume.py`.
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path
from typing import Dict, List, Optional, Tuple


def extract_patient_time(stats_path: Path, root: Path) -> Optional[Tuple[str, str]]:
    """Extract PatientID and Time from a stats-file path relative to the output root."""
    try:
        rel_parts = stats_path.relative_to(root).parts
    except ValueError:
        return None
    if len(rel_parts) < 5:
        return None
    return rel_parts[0], rel_parts[1]


def normalize_struct_name(name: str) -> str:
    """Merge left/right hemisphere labels into a bilateral structure name."""
    for prefix, replacement in [
        ("Left-", ""),
        ("Right-", ""),
        ("ctx-lh-", "ctx-"),
        ("ctx-rh-", "ctx-"),
    ]:
        if name.startswith(prefix):
            return name.replace(prefix, replacement, 1)
    return name


def stats_to_structs(stats_path: Path) -> Tuple[Optional[float], Optional[float], Optional[float], Dict[str, float]]:
    """Parse one FastSurfer stats file and return global and regional volumes."""
    brain_seg_vol: Optional[float] = None
    mask_vol: Optional[float] = None
    etiv: Optional[float] = None
    volumes: Dict[str, float] = {}

    try:
        with open(stats_path, "r") as handle:
            for line in handle:
                stripped = line.strip()
                if not stripped:
                    continue
                if stripped.startswith("# Measure Mask, MaskVol, Mask Volume,"):
                    parts = [p.strip() for p in stripped.split(",")]
                    if len(parts) >= 4:
                        mask_vol = float(parts[3])
                    continue
                if stripped.startswith("# Measure BrainSeg, BrainSegVol, Brain Segmentation Volume,"):
                    parts = [p.strip() for p in stripped.split(",")]
                    if len(parts) >= 4:
                        brain_seg_vol = float(parts[3])
                    continue
                if stripped.startswith("# Measure EstimatedTotalIntraCranialVol, eTIV, Estimated Total Intracranial Volume,"):
                    parts = [p.strip() for p in stripped.split(",")]
                    if len(parts) >= 4:
                        etiv = float(parts[3])
                    continue
                if stripped.startswith("#"):
                    continue

                parts = stripped.split()
                if len(parts) < 5:
                    continue
                try:
                    volume = float(parts[3])
                except ValueError:
                    continue
                struct_name = normalize_struct_name(parts[4])
                volumes[struct_name] = volumes.get(struct_name, 0.0) + volume
    except Exception as exc:  # pylint: disable=broad-except
        print(f"Warning: failed to parse {stats_path}: {exc}")
        return None, None, None, {}

    if not volumes:
        print(f"Warning: no regional rows found in {stats_path}")
    return brain_seg_vol, mask_vol, etiv, volumes


def gather_stats(root: Path):
    """Collect all FastSurfer stats under root."""
    rows: List[Dict[str, str]] = []
    struct_order: List[str] = []
    struct_seen = set()

    for stats_path in sorted(root.rglob("*_aseg+DKT.stats")):
        patient_time = extract_patient_time(stats_path, root)
        if not patient_time:
            continue
        patient, time = patient_time
        brain_seg_vol, mask_vol, etiv, structures = stats_to_structs(stats_path)
        if not structures:
            continue

        for struct_name in structures:
            if struct_name not in struct_seen:
                struct_seen.add(struct_name)
                struct_order.append(struct_name)

        row: Dict[str, str] = {
            "PatientID": patient,
            "Time": time,
            "BrainSegVol": str(brain_seg_vol) if brain_seg_vol is not None else "",
            "MaskVol": str(mask_vol) if mask_vol is not None else "",
            "eTIV": str(etiv) if etiv is not None else "",
        }
        row.update({k: str(v) for k, v in structures.items()})
        rows.append(row)
    return rows, struct_order


def write_aggregated_csv(rows: List[Dict[str, str]], struct_order: List[str], output_path: Path) -> None:
    """Write aggregated stats to CSV."""
    headers = ["PatientID", "Time", "BrainSegVol", "MaskVol", "eTIV"] + struct_order
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=headers)
        writer.writeheader()
        for row in rows:
            writer.writerow({h: row.get(h, "") for h in headers})


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Collect FastSurfer stats into one CSV.")
    parser.add_argument("--root", default="use your database path")
    parser.add_argument("--output", default="all_t1_aseg_DKT.csv")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    root = Path(args.root).expanduser().resolve()
    if not root.exists():
        raise FileNotFoundError(f"Stats root does not exist: {root}")
    rows, struct_order = gather_stats(root)
    if not rows:
        raise RuntimeError("No valid *_aseg+DKT.stats files were found")
    output_path = Path(args.output).expanduser().resolve()
    write_aggregated_csv(rows, struct_order, output_path)
    print(f"Saved aggregated stats to {output_path}")


if __name__ == "__main__":
    main()
