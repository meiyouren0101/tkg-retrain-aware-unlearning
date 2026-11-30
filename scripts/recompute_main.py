"""Recompute the twelve RAU gaps from the public per-fact Release attachment."""
from __future__ import annotations

import csv
import io
import sys
import zipfile
from pathlib import Path

import numpy as np


def main(archive: Path, expected_csv: Path) -> None:
    expected = {
        (row["dataset"], row["request"]): float(row["rau_gap"])
        for row in csv.DictReader(expected_csv.open(encoding="utf-8-sig", newline=""))
    }
    verified = 0
    with zipfile.ZipFile(archive) as zf:
        for name in sorted(n for n in zf.namelist() if n.startswith("cells/") and n.endswith(".npz")):
            dataset, request = Path(name).stem.split("__", 1)
            with np.load(io.BytesIO(zf.read(name)), allow_pickle=False) as data:
                reference = np.log(data["R"].astype(float)).mean(axis=0)
                values = [np.abs(np.log(data[f"RAU_{seed}"].astype(float)) - reference).mean() for seed in range(3)]
            observed = float(np.mean(values))
            wanted = expected[dataset, request]
            if round(observed, 3) != round(wanted, 3):
                raise SystemExit(f"FAIL {dataset}/{request}: {observed} != {wanted}")
            print(f"OK {dataset:10s} {request:12s} {observed:.12f}")
            verified += 1
    if verified != 12 or len(expected) != 12:
        raise SystemExit(f"Expected 12 cells, verified {verified}")
    print("Verified 12/12 main-table RAU gaps to three decimals")


if __name__ == "__main__":
    if len(sys.argv) != 3:
        raise SystemExit("usage: recompute_main.py rau-main-per-fact-v1.zip table4_row.csv")
    main(Path(sys.argv[1]), Path(sys.argv[2]))
