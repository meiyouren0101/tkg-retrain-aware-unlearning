# Retrain-Aware Unlearning for Temporal Knowledge Graphs

Official research artifact for **Not All Facts Should Be Forgotten Alike: Retrain-Aware Unlearning for Temporal Knowledge Graphs**. The method is called **RAU**.

Authors: Shibo Li and Shuang Xu, School of Information and Communication Engineering, Dalian Minzu University.

This repository contains the method implementation, model adapters, baseline integrations, sealed protocols and predictions, table and figure data, and scripts for recomputing the reported per-fact gap. Model checkpoints and third-party model implementations are distributed separately by their original authors.

## Repository layout

- `rau/` contains the final training-split RAU pipeline. The calibration labels, development selection and unlearning update use filters built from the original training split. Final scoring uses the standard full filtered evaluation.
- `models/` contains adapters for TNTComplEx, TComplEx, TeAST and RE-GCN. Third-party model source is excluded.
- `baselines/` contains the integrations used for the ten comparison methods, IGPU and the frozen selected configurations.
- `jobs/` contains byte-identical sealed protocols, predictions and audit files. Each directory has a generated `SEALS.txt` with SHA-256 values.
- `results/summary/` contains the final cross-run tables and prediction decisions.
- `results/fx/` contains the final training-split main-run report.
- `figures/` contains the six figure scripts and their data.
- `scripts/` contains portable rank-calibration analysis, a small RAU smoke test and the main-table recomputation script.

The complete table and figure provenance is in [`results/TABLE_FIGURE_MAP.md`](results/TABLE_FIGURE_MAP.md).

## Environment

The final jobs used Python 3.10, PyTorch 2.1 with CUDA 12.1, NumPy 1.24 or 1.26, SciPy 1.10.1 and scikit-learn 1.3.2. The small verification scripts require only NumPy, SciPy, pandas and PyTorch. See `environment.txt`.

Third-party model environments should follow their upstream repositories. RE-GCN additionally requires DGL 1.1.3 built for CUDA 12.1.

## Release attachments

`rau-main-per-fact-v1.zip` contains all twelve main cells. Each cell stores the deletion facts, reference-retraining ranks, RAU ranks, ten baseline ranks and IGPU ranks for all three original-model seeds. Its schema is documented in `results/DATA_FORMAT.md`.

`rau-summary-results-v1.zip` contains all final summary tables and figure sources. Every attachment has a SHA-256 entry in the release `SHA256SUMS`.

Model weights are excluded because of size and third-party licensing. They can be provided for research verification upon reasonable request.

## Quick verification

Run the self-contained toy update.

```bash
python scripts/minimal_smoke.py
```

Recompute the twelve RAU gaps from the per-fact Release attachment and compare them with the final main-table CSV.

```bash
python scripts/recompute_main.py /path/to/rau-main-per-fact-v1.zip results/summary/table4_row.csv
```

The command exits non-zero if any cell differs after rounding to three decimals.

Recompute randomized PIT and leave-one-out range coverage from the same public attachment.

```bash
python scripts/rank_diagnostics.py /path/to/rau-main-per-fact-v1.zip /path/to/output
```

## Full experiment reproduction

1. Install the upstream completion model and dataset code described in `THIRD_PARTY.md`.
2. Place model checkpoints and deletion-request files outside this repository.
3. Use the sealed configuration in `jobs/FX/` for the final main pipeline.
4. Run calibration-label recomputation, predictor fitting, validation selection and formal evaluation through the modules in `rau/`.
5. Use the scripts in `scripts/` and released per-fact arrays to reproduce tables and figures.

The historical job launchers contained machine-specific scheduling and transfer logic. They are represented by their sealed protocols and hashes rather than published as portable entry points.

## Integrity and privacy

The published tree contains no hostnames, account identifiers, connection ports, credentials or access tokens. `SHA256SUMS` covers every repository file. Sealed files under `jobs/` are copied without modification and are independently listed in each job's `SEALS.txt`. A sealed file containing operational connection identifiers is not altered or published; its original digest and timestamp remain recorded in `SEALS.txt`, with a local withholding notice.

## License

Original RAU code in this repository is released under the MIT License. Third-party projects retain their own licenses. In particular, the archived TKBC source is CC BY-NC 4.0 and is therefore not bundled here. See `THIRD_PARTY.md`.

## Citation

Use the metadata in `CITATION.cff`. The final bibliographic record will be updated after publication.
