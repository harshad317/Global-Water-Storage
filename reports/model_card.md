# Model card

- Status: **template**
- Model/run ID: `[TODO]`
- Version/date: `[TODO]`
- Owners/reviewers: `[TODO]`

## Model summary

- Purpose: one-step-ahead global TWS forecasting.
- Reference forecast: `TWS(t+1) = TWS_t`.
- Selected formulation/estimator: `[TODO]`
- License/dependencies: `[TODO]`
- Artifact hash and size: `[TODO]`

## Intended use

Describe supported decision context, target users, spatial/temporal scope, input
freshness, expected human review, and how predictions should be combined with
other evidence. `[TODO]`

## Out-of-scope and prohibited use

List high-stakes autonomous decisions, unsupported regions/resolutions/horizons,
causal claims, and any use with stale or unavailable inputs. `[TODO]`

## Training and evaluation data

Link the verified data contract and list date/geographic coverage, source
versions/hashes, target definition, missingness policy, and approved external
sources. Do not reproduce private rows. `[TODO]`

## Inputs and prediction-time availability

| Feature group | Source/time meaning | Processing | Availability proof | Main risk |
|---|---|---|---|---|
| `[TODO]` | `[TODO]` | `[TODO]` | `[TODO]` | `[TODO]` |

## Model behavior and transparency

Explain the residual/direct formulation, estimator behavior, important features,
diagnostic method and its limits, and representative correct/error cases.
`[TODO]`

## Performance

| Evaluation | Rows | RMSE | Signed bias | Persistence RMSE |
|---|---:|---:|---:|---:|
| Primary pooled OOF | `[TODO]` | `[TODO]` | `[TODO]` | `[TODO]` |
| Spatial stress | `[TODO]` | `[TODO]` | `[TODO]` | `[TODO]` |
| Extreme events | `[TODO]` | `[TODO]` | `[TODO]` | `[TODO]` |

Add fold, month/season, latitude, spatial-block, missingness, and worst supported
slice evidence. Include counts and uncertainty/stability context. `[TODO]`

## Bias, fairness, and geographic limitations

State which populations/geographies are represented indirectly by environmental
data, where errors or bias are larger, plausible causes, mitigation attempted,
and remaining risk. Environmental coverage does not guarantee equitable social
impact. `[TODO]`

## Robustness and failure modes

Document distribution shift, missing/stale covariates, extreme drought/storage,
new locations, sensor revisions, recursive drift, and safe fallback behavior.
`[TODO]`

## Efficiency and environmental cost

Training/inference hardware, wall time, peak memory, model size, thread count,
retraining cadence, and comparison with simpler baselines. `[TODO]`

## Reproducibility and governance

- Config/split/data/Git identifiers: `[TODO]`
- Determinism tolerance: `[TODO]`
- Independent verifier and date: `[TODO]`
- Monitoring and retraining triggers: `[TODO]`
- Approval owner: `[TODO]`

## Ethical and operational caveats

Predictions are uncertain indicators, not direct evidence of local water access
or a mandate for resource allocation. Describe required human/domain review,
appeal/correction path, and communication of uncertainty. `[TODO]`
