# Validation strategy

Status: **VAL-001 frozen (2026-08-13); artifact migrated to the canonical v2
format (2026-08-19) and locally re-verified.** The primary expanding-window
split below is no longer provisional -- it is frozen against the real,
official `data/raw/Train.csv` as split ID `expanding_time_18origins_3fold_v1`
(the logical split identity -- geometry, fold boundaries, mask rule -- is
unchanged), with an independently verifiable artifact now under
`artifacts/splits/expanding_time_18origins_3fold_v2/` (manifest.yaml + compact
validation-only assignments in the canonical fold-first column order). This
is `configs/split_primary.yaml`'s currently CONFIGURED `frozen_dir` --
verified clean both via `scripts/freeze_split.py verify` and the production
`enforce_frozen_split` preflight, most recently re-confirmed 2026-08-19.
`_v1` (the original 2026-08-13 freeze, written by a legacy `split_freeze.py`
in a non-canonical `manifest.json`/ID-first-column format) is no longer the
configured artifact but remains present, byte-for-byte untouched, under
`artifacts/splits/expanding_time_18origins_3fold_v1/`; `_v1` and `_v2` were
confirmed semantically identical (same 842,834 IDs, same fold/validation_time/
simulated_tws_t_masked values, same assignment hash `894c14f4...`) before the
switch, so this was a pure artifact-format migration, not a re-freeze with
different geometry. See DECISIONS.md D-021 (original freeze) and D-029 (the
v1->v2 migration itself), `configs/split_primary.yaml`'s own dated migration
comment, and TASKS.md's VAL-001 row for the full evidence trail.

## Goal

Estimate one-step-ahead performance under the hidden test geometry while
separately measuring geographic robustness. Validation is an experiment design,
not a convenience function.

`StarterNotebook.ipynb` (one of the five official files) confirms the target
is `TWS` one step ahead of each row's own `TWS_t` (`t+1`) and that
`TWS_t_masked` is intentional leakage-prevention metadata excluded from model
features -- see `docs/leakage_policy.md`'s "Confirmed official semantics"
section. This does not by itself satisfy the human verification gate in
`STATE.md`.

## Geometry decision gate

Decided (2026-08-13), independently re-measured against the real official
files: Train covers 2002-05-01..2015-08-01 (138 observed monthly
timestamps); Test covers 2015-09-01..2018-12-01 (only 18 observed monthly
timestamps across that 40-calendar-month span -- 18 actual forecast
origins). Train and Test share the identical set of 15,715 spatial cells --
locations are fully seen, only dates are later. That is row one of the table
below, so the primary proxy is an expanding-window time split; the
spatiotemporal/blocked-spatial rows do not apply to the primary split (a
blocked spatial split remains valuable as a separate stress test -- see
below -- since "locations are seen in training" does not by itself prove a
model generalizes geographically).

| Measured test relationship | Primary validation proxy |
|---|---|
| Test dates later; locations mostly seen | Expanding-window or rolling-origin time split -- **selected** |
| Dates overlap; locations substantially unseen | Blocked spatial/group split |
| Later dates and unseen locations | Spatiotemporal blocking with both restrictions |

The frozen primary config is `configs/split_primary.yaml` (expanding time,
split ID `expanding_time_18origins_3fold_v1`, status `frozen`; `frozen_dir`
now configured at the migrated `_v2` artifact directory -- see the Status
note above). The separate
geographic stress config is `configs/split_spatial_stress.yaml` (coarse
spatial groups); it does not go through the frozen-split gate described
below -- it remains a diagnostic, not the primary selection split. Update
the decision log before changing either strategy.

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

**Frozen fold geometry (`expanding_time_18origins_3fold_v1`):** 3 folds,
`validation_steps: 18`, `minimum_train_steps: 84`, `gap_steps: 0`
(84 + 18*3 = 138 = Train's exact observed-timestamp count, so the three
folds partition every Train month with none left over). Fold 0 trains
through 2009-09 (1,311,187 rows) and validates 2009-10..2011-05 (280,836
rows); fold 1 trains through 2011-05 (1,592,023 rows) and validates
2011-08..2013-07 (280,936 rows); fold 2 trains through 2013-07 (1,872,959
rows) and validates 2013-11..2015-08 (281,062 rows) -- 842,834 validation
assignments in total. `gap_steps: 0` is deliberate, not an oversight: the
real Train/Test boundary itself has zero gap (Train's last month, 2015-08,
is exactly one calendar month before Test's first forecast origin,
2015-09), and every one of the 15,552 first-origin Test rows has a visible
(unmasked) `TWS_t` -- a zero-step gap in the frozen split faithfully mirrors
that real boundary instead of adding an artificial buffer the real
deployment does not have.

**Simulated test-time `TWS_t` availability:** the real Test set withholds
`TWS_t` for 186,913 of its 280,961 rows (`TWS_t_masked`). The rule is
target-independent and fully mechanical: a row's `TWS_t` is withheld exactly
when the SAME held-out population contains another row for the identical
`(latitude, longitude)` cell one calendar month earlier -- because that
earlier row's one-step-ahead label IS this row's `TWS_t`, so revealing it
would hand over the earlier row's answer. This is independently confirmed
(`tests/test_availability.py`) to reproduce the official `TWS_t_masked`
column exactly against the real `Test.csv`: 186,913 masked, zero mismatches.
`drought_forecast.split_freeze` applies this rule separately per fold, using
only that fold's own validation rows as the reference population -- never
Train, never another fold -- and records the result as a `simulated_tws_t_masked`
column in the frozen artifact (700,620 of the 842,834 frozen validation rows
are masked; 142,214 are visible).

## Spatial stress contract

Assign each location to a deterministic coarse latitude/longitude block. Group
folds must keep an entire block on one side. Save the block definition and fold
assignment so every model sees identical stress rows. This split diagnoses
generalization; it does not automatically replace the primary leaderboard proxy.

Block size is provisional. Select it from actual grid resolution before serious
modeling, without using targets to choose a favorable value.

## Frozen artifacts

Implemented in `drought_forecast.split_freeze` (`scripts/freeze_split.py
freeze|verify`), not just documented policy. Every accepted split needs, and
the frozen `expanding_time_18origins_3fold_v1` artifact -- currently
configured and locally verified under
`artifacts/splits/expanding_time_18origins_3fold_v2/` (see the Status note
above for the `_v1`-to-`_v2` artifact-format migration) -- has:

- a unique split ID and immutable YAML (`manifest.yaml`, `status: frozen`);
- a compact `ID -> fold` (plus `validation_time`, `simulated_tws_t_masked`)
  table under `artifacts/splits/<split_id>/validation_assignments.csv` --
  validation rows only; expanding-window training membership is fully
  determined by "every row strictly before that fold's validation window"
  and is re-derived fresh from the current Train file on every official run
  rather than separately persisted;
- the Train file's hash, the assignments table's own hash, and code/config
  provenance (source hashes of the split-freezing modules, the split
  config's own hash, generation time, Git revision);
- row counts and time ranges by fold (`manifest.yaml`'s `folds` list);
- chronology assertions (`assert_chronological_splits`, run during freezing)
  and a duplicate/every-ID-once assertion; and
- a dated decision-log entry (DECISIONS.md D-021).

`drought_forecast.experiment.enforce_frozen_split` requires every OFFICIAL
run whose split config declares `split.frozen_dir` (as
`configs/split_primary.yaml` now does) to independently re-verify this
artifact before doing anything else -- before a run directory exists, an
artifact is written, a CSV is loaded, or anything is fit -- and rejects a
**missing**, **provisional** (any `status` other than `frozen`), **stale**
(Train.csv changed since freezing), **tampered** (the assignments file no
longer matches its own manifest hash), or **semantically different** (the
manifest's split parameters do not match the configured split) artifact, as
well as one whose ID/fold/mask mapping cannot be reproduced live from the
current Train file and current split code even when its hash matches.

Changing the split creates a new split ID and a fresh freeze into a new
`artifacts/splits/<split_id>/` directory (`freeze_primary_split` refuses to
silently overwrite an existing frozen directory without an explicit
`force`). Never overwrite the old assignments or compare scores from
different splits as though they were paired.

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

