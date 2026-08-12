# Validation strategy

Status: **provisional until the real data contract is verified**.

## Goal

Estimate one-step-ahead performance under the hidden test geometry while
separately measuring geographic robustness. Validation is an experiment design,
not a convenience function.

## Geometry decision gate

After data inspection, choose and record one of these:

| Measured test relationship | Primary validation proxy |
|---|---|
| Test dates later; locations mostly seen | Expanding-window or rolling-origin time split |
| Dates overlap; locations substantially unseen | Blocked spatial/group split |
| Later dates and unseen locations | Spatiotemporal blocking with both restrictions |

The provisional primary config is `configs/split_primary.yaml` (expanding time).
The separate geographic stress config is
`configs/split_spatial_stress.yaml` (coarse spatial groups). Update the decision
log before changing either strategy.

## Primary expanding-window contract

For each fold:

1. sort unique time steps in ascending order;
2. use only earlier steps for training;
3. use the next held-out block of steps for validation;
4. apply an explicit gap if inspection reveals release lag or overlapping
   feature windows;
5. fit every learned transform on the fold's training rows only; and
6. predict every eligible OOF row once and save its `ID`, fold, time, target,
   persistence prediction, and model prediction.

The latest training time must be strictly earlier than the earliest validation
time unless a human-approved operational simulation proves otherwise.

## Spatial stress contract

Assign each location to a deterministic coarse latitude/longitude block. Group
folds must keep an entire block on one side. Save the block definition and fold
assignment so every model sees identical stress rows. This split diagnoses
generalization; it does not automatically replace the primary leaderboard proxy.

Block size is provisional. Select it from actual grid resolution before serious
modeling, without using targets to choose a favorable value.

## Frozen artifacts

Every accepted split needs:

- a unique split ID and immutable YAML;
- `ID -> fold` assignments under `artifacts/splits/`;
- data hashes and generation Git revision;
- row counts and time/spatial ranges by fold;
- overlap/chronology assertions; and
- a dated decision-log entry.

Changing the split creates a new split ID. Never overwrite the old assignments
or compare scores from different splits as though they were paired.

## Metrics

Primary selection metric:

```text
pooled_oof_rmse = sqrt(sum((y - prediction)^2) / number_of_oof_rows)
```

Report fold RMSE as stability evidence, but do not average fold RMSE in place of
the pooled metric unless folds have equal size and the choice is documented.

Every serious run also reports:

- persistence RMSE and absolute/relative improvement on identical IDs;
- spatial stress RMSE;
- RMSE and signed bias by validation fold;
- month/season;
- latitude band and coarse spatial block;
- target and persistence-residual extremes;
- missingness/coverage group where applicable;
- worst sufficiently large slice;
- runtime, peak memory, and model size.

Always show slice counts. Suppress or clearly flag unstable slices below a
predeclared minimum count rather than presenting them as reliable.

## Extreme-event definition

Freeze thresholds from training-fold data only. A default diagnostic is the
lower and upper 5% of the training-fold target or persistence residual. Apply
those thresholds to validation; never compute quantiles on all targets first.
Record the final definition in the resolved run config.

## Candidate acceptance

A challenger is accepted only if:

1. pooled OOF RMSE improves on the relevant baseline on identical IDs;
2. improvement is consistent enough across time folds to be credible;
3. spatial and extreme-event results have no unexplained material regression;
4. leakage and reproducibility reviews pass;
5. runtime/resource cost is proportionate to the gain; and
6. the hypothesis, result, and failure modes are recorded.

Before extensive tuning, define a minimum useful improvement and repeatability
tolerance based on deterministic reruns or seed sensitivity. Tiny gains within
noise are not progress.

## What is not allowed for selection

- Random row K-fold as the primary score.
- Selecting a split after seeing which one favors a model.
- Comparing models on different OOF rows without paired reporting.
- Computing global target statistics before splitting.
- Learning blend weights from public leaderboard scores.
- Repeated public submissions as hyperparameter optimization.

Random K-fold may appear as an explicitly labeled diagnostic only and requires a
written reason.

## Public/private leaderboard policy

The public board is approximately 30% of test and the private board about 70%.
Log public scores in `submissions/registry.csv`, but keep frozen local validation
as the selection system. Choose two private candidates that balance accuracy,
robustness, and diversity. Selection and upload are human-only decisions.

