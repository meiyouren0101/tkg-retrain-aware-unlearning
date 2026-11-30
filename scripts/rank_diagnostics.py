"""Compute rank-calibration diagnostics from the public per-fact archive.

The script deliberately depends only on NumPy and the released NPZ cells.  It
never reads model checkpoints, private paths, or machine-specific metadata.
"""
from __future__ import annotations

import csv
import io
import sys
import zipfile
from pathlib import Path

import numpy as np


EXCLUDE = {"D", "R"}


def randomized_pit(values: np.ndarray, refs: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Randomized rank PIT for discrete ranks, with ties handled uniformly."""
    less = (refs < values[None, :]).sum(axis=0)
    equal = (refs == values[None, :]).sum(axis=0)
    tie = np.asarray([rng.integers(0, int(n) + 1) for n in equal])
    return (less + tie + rng.random(len(values))) / (refs.shape[0] + 1)


def main(archive: Path, output: Path) -> None:
    output.mkdir(parents=True, exist_ok=True)
    pit_rows, coverage_rows = [], []
    with zipfile.ZipFile(archive) as zf:
        names = sorted(n for n in zf.namelist() if n.startswith("cells/") and n.endswith(".npz"))
        for name in names:
            dataset, request = Path(name).stem.split("__", 1)
            with np.load(io.BytesIO(zf.read(name)), allow_pickle=False) as data:
                refs = data["R"].astype(float)
                keys = sorted(k for k in data.files if k not in EXCLUDE)
                methods = sorted({key.rsplit("_", 1)[0] for key in keys})
                for method in methods:
                    values = np.concatenate([data[f"{method}_{seed}"].astype(float) for seed in range(3)])
                    tiled_refs = np.tile(refs, 3)
                    summaries = []
                    for draw in range(20):
                        pit = randomized_pit(values, tiled_refs, np.random.default_rng(draw))
                        hist = np.histogram(pit, bins=np.linspace(0, 1, 11))[0] / len(pit)
                        summaries.append((0.5 * np.abs(hist - 0.1).sum(), *(hist[[0, 4, 9]])))
                    mean = np.mean(summaries, axis=0)
                    pit_rows.append({
                        "dataset": dataset, "request": request, "method": method,
                        "pit_tv": mean[0], "pit_low": mean[1], "pit_mid": mean[2], "pit_high": mean[3],
                        "draws": 20,
                    })
                    inside = []
                    for seed in range(3):
                        other = np.delete(refs, seed, axis=0)
                        u = data[f"{method}_{seed}"].astype(float)
                        inside.append(np.mean((u >= other.min(axis=0)) & (u <= other.max(axis=0))))
                    ref_inside = []
                    for held_out in range(refs.shape[0]):
                        other = np.delete(refs, held_out, axis=0)
                        r = refs[held_out]
                        ref_inside.append(np.mean((r >= other.min(axis=0)) & (r <= other.max(axis=0))))
                    observed, reference = float(np.mean(inside)), float(np.mean(ref_inside))
                    coverage_rows.append({
                        "dataset": dataset, "request": request, "method": method,
                        "coverage": observed, "reference_loo_coverage": reference,
                        "coverage_ratio": observed / reference if reference else "",
                    })
    for filename, rows in (("pit_baselines_all6.csv", pit_rows), ("range_coverage_all6.csv", coverage_rows)):
        with (output / filename).open("w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader(); writer.writerows(rows)
    print(f"Wrote {len(pit_rows)} PIT rows and {len(coverage_rows)} coverage rows")


if __name__ == "__main__":
    if len(sys.argv) != 3:
        raise SystemExit("usage: rank_diagnostics.py rau-main-per-fact-v1.zip output_directory")
    main(Path(sys.argv[1]), Path(sys.argv[2]))
