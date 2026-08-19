# Leakage policy

This policy is a hard eligibility boundary. A better RMSE cannot justify a
feature or validation design that uses unavailable information.

## Prediction-time rule

For an observation whose latest available GRACE value is `TWS_t`, a feature is
eligible only if all of its source values would have been available when making
the forecast for `TWS_(t+1)` and its computation uses no information from the
validation/test target or the future.

For fold `k`, every learned transform must be a function of training rows in
fold `k` only. Validation covariates may be transformed by that fitted object,
but must never influence its parameters.

## Confirmed official semantics (StarterNotebook.ipynb)

`StarterNotebook.ipynb` is one of the five official downloads and is the
authoritative source for the following facts, confirmed by a real-data audit
(2026-08-12; see `docs/data_contract.md`'s Notes/Role columns for the
generated, per-run evidence):

- The target is `TWS` one step ahead of each row's own `TWS_t` (`t+1`),
  consistent with the frozen objective in `STATE.md`.
- `TWS_t_masked` is intentional leakage-prevention metadata, not a modelling
  feature: the notebook explicitly excludes it from the model inputs it
  builds. It is `True` exactly where `TWS_t` is missing at test time. That
  exact boolean/missingness match is re-checked on every inspection run
  (`drought_forecast.data._masking_flag_reports`) rather than assumed once.
- `TWS_t_masked`, and any future test-only column declared in
  `configs/data.yaml`'s `schema.expected_test_only_columns`, is excluded from
  `DatasetSchema.feature_columns` for every frame by
  `drought_forecast.schema.infer_schema`. Declaring a column there is a
  human decision recorded in version control, not a silent code guess, and
  any other undeclared extra-in-test column still blocks the strict loader.

This section documents the *notebook's* stated semantics; it does not by
itself satisfy `STATE.md`'s human sign-off gate for the real downloaded
files -- `data/verification.yaml` still governs whether modelling may begin.

## Allowed by default after schema verification

- The row's coordinates and forecast index/date.
- The provided `TWS_t` value.
- Provided SPEI and soil-moisture fields whose suffix and release semantics are
  verified as being available at `t`.
- Deterministic calendar or spherical transforms of allowed fields.
- Fixed geographic definitions that do not contain targets.
- Training-fold-fitted transforms applied to validation/test rows.

“Provided” does not remove the need to verify what a timestamp means.

## Forbidden

- `Target`, `TWS_(t+1)`, or later TWS values as inputs.
- Negative shifts, centered rolling windows, or aggregates whose window reaches
  beyond the simulated prediction cutoff.
- Target statistics, residuals, encodings, feature selection, imputation,
  scaling, calibration, or hyperparameters learned using validation/test rows.
- Neighbor, region, month, or cell targets from a validation period when
  forecasting that period.
- Fitting preprocessing once on all data before cross-validation.
- Random row folds that place near-identical future/month/location observations
  on both sides of a forecasting evaluation.
- Test targets, private information, manually inferred hidden labels, or public
  leaderboard feedback converted into training labels/features.
- Ensemble weights, feature choices, clipping bounds, or calibration selected
  by repeated public leaderboard trials.
- Undocumented external data, even if it improves validation.
- Future revisions/reanalyses released after the forecast cutoff unless the
  operational product and allowed availability are explicitly established.

## Lag and rolling features

Every lag or rolling feature must specify:

1. source variable;
2. entity/group key;
3. source timestamp and forecast timestamp;
4. lag/window definition;
5. release delay;
6. behavior for missing history; and
7. a test proving that perturbing future rows cannot change past features.

Sort by explicit entity and time keys. Shift before rolling. Do not use current
or future targets to fill missing history. If the test set represents a future
sequence whose previous predictions would be needed recursively, simulate that
same recursive process in validation; never feed hidden truth.

## Spatial features

Coordinates, fixed regions, and target-free static maps are safe after provenance
review. Learned spatial aggregates or neighbor features must be built using
training-fold information only. A validation location's target must never enter
its own feature or another validation row's feature.

Using the unlabeled global test feature distribution (transductive learning) is
disallowed by default. It requires a written competition-rule review, an
operational justification, an isolated ablation, and human approval.

## Fold-local preprocessing

The following must be fitted independently within each training fold:

- missing-value imputation;
- scaling and normalization;
- categorical encoding;
- target/residual transformation learned from data;
- climatologies and anomaly baselines;
- learned spatial or temporal aggregates;
- feature selection and dimensionality reduction;
- calibration, clipping learned from outcomes, and blend weights.

Pipeline tests must demonstrate that changing validation targets cannot change
features, fitted models, or predictions for other rows.

## External-data admission gate

No external source may enter a run until a human changes its entry in
`data/external_sources.yaml` to `approved`. The entry must contain:

- public provider and stable URL;
- exact variables, spatial/temporal resolution, and version;
- open license and access requirements;
- acquisition/release timestamp semantics and documented latency;
- proof it is freely and operationally available under the competition rule;
- deterministic retrieval/preprocessing commands and hashes;
- join keys/cardinality and missing-coverage behavior;
- direct and indirect GRACE/TWS leakage analysis; and
- owner, reviewer, approval date, and linked ablation.

If release latency cannot be reconstructed for each simulated cutoff, the
source is rejected.

## Leaderboard firewall

Public leaderboard scores may be logged only after a human submission. They may
be used as a coarse external diagnostic, not as labels for parameter search.
Local OOF evidence selects features, hyperparameters, blend weights, clipping,
and final candidates. Keep a private submission candidate chosen for robustness,
not merely the best public score.

## Required automated checks

- No target-named column reaches the feature matrix.
- Training and validation IDs are disjoint.
- Primary training times precede validation times.
- Spatial stress groups do not cross folds.
- All learned transformers see training indices only.
- Prediction/target joins are one-to-one and ID-based.
- Future-row perturbation does not alter earlier engineered features.
- Split assignments and data hashes are saved with the run.

## Independent review checklist

The verifier records yes/no plus evidence for:

- [ ] Every feature has a prediction-time availability argument.
- [ ] Temporal shifts and release delays are correct.
- [ ] Preprocessing and model selection are fold-local.
- [ ] Spatial/temporal dependence is represented in validation.
- [ ] No target or leaderboard feedback enters training decisions improperly.
- [ ] External inputs, if any, are approved and reproducible.
- [ ] ID joins and recursive behavior match inference.
- [ ] A clean rerun reproduces metrics within the declared tolerance.

Any `no` blocks acceptance. Resolve it or document model rejection in the
experiment registry and `STATE.md`.

