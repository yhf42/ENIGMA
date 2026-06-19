#!/usr/bin/env python3
"""
Run FastSurfer segmentation for the unique ADNI scans.

Input
-----
A CSV produced by `06-build_unique_scan_table.py` with columns:
Name, Time, Path

Output
------
FastSurfer output folders under:
<output-root>/<Name>/<Time>/

The downstream `08-collect_stats_csv.py` expects each scan folder to contain a
non-empty `stats/*_aseg+DKT.stats` file.  Those stats files are aggregated and
then merged back into `combine_clips.xlsx` by `09-update_brain_volume.py`.
"""

from __future__ import annotations

import argparse
import csv
import os
import subprocess
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Dict, List


def build_jobs(eval_csv: str, output_root: str) -> List[Dict[str, str]]:
    """Read the scan table and prepare FastSurfer jobs."""
    jobs = []
    with open(eval_csv, newline="") as handle:
        reader = csv.DictReader(handle)
        missing_cols = {"Name", "Time", "Path"} - set(reader.fieldnames or [])
        if missing_cols:
            raise ValueError(f"Missing required columns: {', '.join(sorted(missing_cols))}")
        for row in reader:
            scan_path = Path(row["Path"]).expanduser().resolve()
            if not scan_path.is_file():
                continue
            name = str(row["Name"]).strip()
            time_label = str(row["Time"]).strip().replace("/", "-")
            sid = f"{name}_{time_label}"
            out_dir = Path(output_root).expanduser().resolve() / name / time_label
            jobs.append({"scan": str(scan_path), "sid": sid, "out_dir": str(out_dir)})
    return jobs


def run_one(job: Dict[str, str], fs_license: str, threads: int, skip_existing: bool) -> Dict[str, str]:
    """Run one FastSurfer segmentation job through Docker."""
    scan = Path(job["scan"])
    out_dir = Path(job["out_dir"])
    sid = job["sid"]
    stats_glob = out_dir / sid / "stats"
    if skip_existing and stats_glob.exists() and any(stats_glob.glob("*.stats")):
        return {"sid": sid, "status": "skipped", "message": "stats already exist"}

    out_dir.mkdir(parents=True, exist_ok=True)
    fs_license_path = Path(fs_license).expanduser().resolve()
    fs_license_dir = fs_license_path.parent if fs_license_path.is_file() else fs_license_path

    cmd = [
        "docker", "run", "--gpus", "all",
        "-v", f"{scan.parent}:/data",
        "-v", f"{out_dir}:/output",
        "-v", f"{fs_license_dir}:/fs_license",
        "--rm", "--user", f"{os.getuid()}:{os.getgid()}",
        "deepmi/fastsurfer:latest",
        "--fs_license", "/fs_license/license.txt",
        "--t1", f"/data/{scan.name}",
        "--sid", sid,
        "--sd", "/output",
        "--threads", str(threads),
        "--tal_reg",
        "--seg_only",
    ]
    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode == 0:
        return {"sid": sid, "status": "success", "message": ""}
    return {"sid": sid, "status": "failed", "message": result.stderr.strip()}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run FastSurfer for ADNI scans.")
    parser.add_argument("--eval-csv", default="ADNI/BrainSeg/data/original_files.csv")
    parser.add_argument("--out-dir", default="ADNI/BrainSeg/segmentation")
    parser.add_argument("--fs-license", default="use your database path")
    parser.add_argument("--threads", type=int, default=6)
    parser.add_argument("--parallel", type=int, default=3)
    parser.add_argument("--skip-existing", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    jobs = build_jobs(args.eval_csv, args.out_dir)
    print(f"Prepared {len(jobs)} FastSurfer jobs")
    failures = []
    with ProcessPoolExecutor(max_workers=args.parallel) as executor:
        futures = [executor.submit(run_one, job, args.fs_license, args.threads, args.skip_existing) for job in jobs]
        for future in as_completed(futures):
            result = future.result()
            print(f"[{result['status']}] {result['sid']} {result['message']}")
            if result["status"] == "failed":
                failures.append(result)
    if failures:
        print(f"Failed jobs: {len(failures)}")


if __name__ == "__main__":
    main()
