"""
===============================================================================
Merge CICIoT2023 Dataset

Author : Dhanush Rajkumar

Purpose
-------
Merge the 63 official MergedXX.csv files into a single reference CSV.

NOTE:
This merged CSV is ONLY for reference/demo purposes.
The ML pipeline always trains using the prepared parquet datasets.

Output
------
Dataset_ORG/
    merged_reference/
        ├── CICIoT2023_Merged.csv
        └── merge_summary.json
===============================================================================
"""

from pathlib import Path
import json
import time

import pandas as pd

from configs.config import RAW_DATA_DIR


OUTPUT_DIR = RAW_DATA_DIR.parent / "merged_reference"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

OUTPUT_FILE = OUTPUT_DIR / "CICIoT2023_Merged.csv"
SUMMARY_FILE = OUTPUT_DIR / "merge_summary.json"


def main():

    start = time.time()

    csv_files = sorted(RAW_DATA_DIR.glob("Merged*.csv"))

    if not csv_files:
        raise FileNotFoundError("No Merged*.csv files found.")

    print("=" * 70)
    print("Merging CICIoT2023 Dataset")
    print("=" * 70)
    print(f"Files Found : {len(csv_files)}")
    print()

    total_rows = 0
    total_columns = None

    # Remove existing merged file if present
    if OUTPUT_FILE.exists():
        OUTPUT_FILE.unlink()

    for idx, csv_file in enumerate(csv_files, start=1):

        print(f"[{idx:02d}/{len(csv_files)}] {csv_file.name}")

        df = pd.read_csv(csv_file)

        total_rows += len(df)

        if total_columns is None:
            total_columns = len(df.columns)

        df.to_csv(
            OUTPUT_FILE,
            mode="a",
            index=False,
            header=(idx == 1)
        )

        del df

    elapsed = round(time.time() - start, 2)

    summary = {
        "files_merged": len(csv_files),
        "rows": total_rows,
        "columns": total_columns,
        "output_file": str(OUTPUT_FILE),
        "time_seconds": elapsed
    }

    with open(SUMMARY_FILE, "w") as f:
        json.dump(summary, f, indent=4)

    print()
    print("=" * 70)
    print("Merge Completed")
    print("=" * 70)
    print(json.dumps(summary, indent=4))


if __name__ == "__main__":
    main()