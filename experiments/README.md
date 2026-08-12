# Experiment registry

`registry.csv` is the append-only index of attempted experiments. Detailed
artifacts live under `artifacts/runs/<run_id>/`; the registry is the compact map
that survives between agents.

## One row per terminal run

Append a row when a run completes, fails, times out, or is rejected. Do not
remove failed runs or reuse a `run_id`. Commas/newlines in text fields must be
CSV-quoted by the writer; do not edit the file manually while another run is
active.

| Column | Meaning |
|---|---|
| `run_id` | Globally unique, immutable run identifier |
| `git_sha` | Code revision; use `dirty:<sha>` only with an explicit warning |
| `data_hash` | Raw-data manifest hash, not a filename |
| `split_id` | Frozen validation assignment identifier |
| `seed` | Master random seed |
| `features` | Feature-set/config identifier |
| `model` | Estimator and formulation identifier |
| `oof_rmse` | Pooled primary out-of-fold RMSE |
| `spatial_rmse` | Frozen spatial stress RMSE |
| `extreme_rmse` | Predeclared extreme-event RMSE |
| `runtime_seconds` | Measured wall-clock duration |
| `model_size_mb` | Serialized total or declared measurement basis |
| `status` | `completed`, `failed`, `rejected`, or `verified` |
| `notes` | Short result, blocker, artifact link, and verifier identity |

Blank metrics mean “not measured,” never zero. Full metadata must include start
and completion timestamps, environment, fold metrics, resource method, resolved
config, OOF/test predictions, and verification record in the run directory.

Only an independent verifier may move a serious candidate from `completed` to
`verified` after leakage and reproduction checks.

