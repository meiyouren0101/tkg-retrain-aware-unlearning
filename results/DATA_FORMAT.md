# Per-fact Release format

The archive contains `cells/<dataset>__<request>.npz` for six completion settings and two request types.

Each NumPy archive has these arrays.

- `D` has shape `(number_of_deleted_facts, 4)` and stores integer `(subject, relation, object, timestamp)` identifiers.
- `R` has shape `(K, 2 * number_of_deleted_facts)` and stores the ranks from the `K` reference retrainings.
- `<method>_<seed>` has shape `(2 * number_of_deleted_facts,)` and stores the unlearned ranks for one original-model seed.

The directed-query order is fixed. For every row of `D`, the right-hand-side query comes first and the left-hand-side query comes second. All ranks are positive integers.

The methods are `RAU`, `FT`, `GA`, `NegGrad+`, `RandomLabeling`, `SSD`, `SCRUB`, `SalUn`, `GradientTransformation`, `ZeroFisher`, `GraphDPO` and `IGPU`. Seeds are 0, 1 and 2.

The per-seed gap is

```text
mean(abs(log(unlearned_rank) - mean_k(log(reference_rank_k))))
```

The cell value reported in the main table is the mean over the three original-model seeds. The file `manifest.json` records dimensions and SHA-256 values.
