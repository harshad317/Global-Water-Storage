# Final solution report

Status: **template — replace every `[TODO]` with measured evidence or an
explicit limitation.**

- Selected run/config: `[TODO]`
- Submission SHA-256: `[TODO]`
- Code revision: `[TODO]`
- Data manifest: `[TODO]`

## Executive summary

Explain the operational problem, one-step-ahead objective, selected approach,
primary result versus persistence, strongest robustness evidence, compute cost,
and one important limitation in plain language. `[TODO]`

## 1. Problem and intended use

- Forecast target and horizon: `[TODO]`
- Intended users/decision support: `[TODO]`
- Appropriate use: `[TODO]`
- Uses the model must not support: `[TODO]`
- Human oversight at deployment: `[TODO]`

## 2. Data and provenance

Summarize official files, hashes, time/geographic scope, missingness, target
mapping, and licenses. Link the verified `docs/data_contract.md`.

External sources: `[None / approved source IDs with rationale and latency]`

## 3. Prediction-time and leakage defense

State the forecast cutoff, feature availability, lag behavior, fold-local
preprocessing, recursive inference behavior, and independent verification.
Reference `docs/leakage_policy.md` and test evidence. `[TODO]`

## 4. Validation design

Describe measured test geometry, primary and spatial stress splits, frozen IDs,
why random K-fold is inappropriate, metric aggregation, slice definitions, and
selection thresholds. `[TODO]`

## 5. Methods

### Persistence reference

`prediction = TWS_t`. Explain why it is operationally meaningful. `[TODO]`

### Selected model

Describe residual/direct target, features, preprocessing, estimator,
hyperparameters, seeds, and final fit. Keep the explanation reproducible.
`[TODO]`

### Innovation and ablations

| Run | Single changed factor | Primary RMSE | Spatial RMSE | Extreme RMSE | Runtime | Decision |
|---|---|---:|---:|---:|---:|---|
| Persistence | Reference | `[TODO]` | `[TODO]` | `[TODO]` | `[TODO]` | Reference |
| `[TODO]` | `[TODO]` | `[TODO]` | `[TODO]` | `[TODO]` | `[TODO]` | `[TODO]` |

## 6. Predictive results (50%)

Report pooled OOF RMSE, paired improvement over persistence, fold stability, and
public score only if a human submitted it. Never present training RMSE as
forecast performance. `[TODO]`

## 7. AI trustworthiness (30%)

### Transparency and explainability

Model behavior, feature influence, representative examples, and limits of the
explanation method. `[TODO]`

### Bias and geographic/temporal performance

| Slice | Rows | RMSE | Signed bias | Persistence RMSE | Limitation/action |
|---|---:|---:|---:|---:|---|
| Global | `[TODO]` | `[TODO]` | `[TODO]` | `[TODO]` | `[TODO]` |
| Worst supported slice | `[TODO]` | `[TODO]` | `[TODO]` | `[TODO]` | `[TODO]` |

Include maps/plots only with counts, units, and reproducible generation paths.

### Reliability, governance, and human oversight

Document leakage audit, reproducibility result, monitoring/drift checks, failure
handling, and human review boundary. `[TODO]`

## 8. Innovation and practicality (20%)

Explain what is genuinely new relative to persistence, the ablation proving its
value, data availability in an operational setting, retraining/inference flow,
adaptability, robustness, and deployment constraints. `[TODO]`

## 9. Sustainability and efficiency

| Measurement | Value | Conditions/method |
|---|---:|---|
| Training wall time | `[TODO]` | `[hardware, threads, folds]` |
| Peak memory | `[TODO]` | `[measurement method]` |
| Serialized model size | `[TODO]` | `[scope]` |
| Inference throughput | `[TODO]` | `[batch and hardware]` |

Compare cost with measured accuracy gain and identify the smallest practical
variant. `[TODO]`

## 10. Limitations and risks

Name weak regions/times, uncertainty, missing covariates, distribution shift,
satellite latency, non-causal interpretation, and unsafe decisions. Do not hide
negative results. `[TODO]`

## 11. Reproduction

Link `reports/reproducibility.md`; give the one clean command and expected
artifacts/checksums. `[TODO]`

## 12. Evidence index

Map every material claim to `docs/rubric_evidence.md`, run reports, figures,
tests, and registry rows. `[TODO]`
