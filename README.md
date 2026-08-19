# Zindi Global Water Storage Forecasting

Reproducible competition code for **A Step Ahead of Drought: Forecasting
Global Water Storage**. The project predicts Total Water Storage (TWS) one
step after the latest available GRACE observation while treating leakage,
spatiotemporal validation, trustworthiness, and operational practicality as
first-class requirements.

The live competition has two evaluation phases:

- leaderboard RMSE: 50% of the final score;
- AI trustworthiness: 30%;
- innovation and practicality: 20%.

This repository therefore produces predictions **and** the evidence required
to explain, reproduce, and audit them.

## Design principles

1. Raw competition files are immutable and never committed.
2. Every feature must be available at the simulated prediction time.
3. Every serious model is compared with the persistence forecast
   `TWS(t+1) = TWS_t`.
4. Validation splits are frozen, time-aware, and supplemented by a spatial
   stress test.
5. Every experiment is configuration-driven and leaves a provenance trail.
6. Predictions are always aligned by `ID`, never by implicit row order.
7. A human approves all Zindi submissions.
8. Reports are built during experimentation, not after the leaderboard closes.

## Repository map

```text
.
├── MISSION.md                 # Definition of success and non-goals
├── AGENTS.md                  # Rules for coding agents and experiment loops
├── STATE.md                   # Durable project memory
├── TASKS.md                   # Prioritized experiment hypotheses
├── DECISIONS.md               # Dated engineering and modelling decisions
├── configs/                   # Data, split, model, and ensemble definitions
├── data/                      # Raw/interim/processed data and provenance
├── docs/                      # Competition, schema, leakage, validation, rubric
├── notebooks/                 # EDA, error analysis, final reproduction
├── src/drought_forecast/      # Reusable Python package
├── scripts/                   # Thin command-line entry points
├── tests/                     # Leakage, schema, split, metric, submission tests
├── experiments/registry.csv   # One row per completed experiment
├── submissions/registry.csv   # Human-controlled submission history
├── artifacts/                 # Generated models/predictions/metrics (ignored)
└── reports/                   # Final report, model card, figures
```

## Official files required

Join the competition and place these unchanged files in `data/raw/`:

```text
data/raw/Train.csv
data/raw/Test.csv
data/raw/SampleSubmission.csv
data/raw/StarterNotebook.ipynb
data/raw/Trustworthiness_Evaluation.pdf
```

The public data page is internally ambiguous about the exact SPEI columns and
whether labels are embedded in `Train.csv`. The inspection gate resolves this
from the downloaded files; modelling must not begin by guessing the schema.

## Environment

Python 3.11 or newer is recommended.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pip install -e .
```

`LightGBM`, `XGBoost`, and `CatBoost` are optional model backends. The test
suite and persistence/Ridge baselines require only NumPy, pandas,
scikit-learn, PyYAML, and joblib.

## Mandatory first gate: inspect the data

```bash
python scripts/inspect_data.py \
  --config configs/data.yaml \
  --output docs/data_contract.md
```

The inspection command records:

- file sizes and SHA-256 hashes;
- exact headers and dtypes;
- row counts, missingness, and duplicate IDs;
- target and sample-submission contracts;
- inferred date/latitude/longitude fields;
- train/test temporal and spatial coverage;
- warnings requiring human resolution.

Review the generated contract and update `docs/leakage_policy.md` before
accepting any experiment.

Official configs also enforce a human gate in `data/verification.yaml`. After
reviewing the generated contract, record a reviewer, review date, `verified`
status, and the exact SHA-256 of `docs/data_contract.md`. Training remains
blocked if approval is absent or if the contract later changes. The inspector
never grants approval automatically.

```bash
python -c "from drought_forecast.data import sha256_file; print(sha256_file('docs/data_contract.md'))"
```

Only the human reviewer should place that value in `data/verification.yaml`.

## Run baselines

Persistence:

```bash
python scripts/run_experiment.py --config configs/000_persistence.yaml
```

Residual Ridge:

```bash
python scripts/run_experiment.py --config configs/010_ridge_residual.yaml
```

Residual LightGBM (optional dependency):

```bash
python scripts/run_experiment.py --config configs/020_lgbm_residual.yaml
```

Each run writes an isolated directory under `artifacts/runs/<run-id>/`
containing:

- resolved configuration;
- data hashes and Git revision;
- frozen fold assignments;
- OOF and test predictions;
- fold/global/slice metrics;
- serialized fold models;
- feature names and feature importance when available;
- runtime, memory, seed, and environment metadata;
- a generated Markdown run report.

The run is also appended to `experiments/registry.csv`.

Independently verify any completed candidate before promoting it:

```bash
python scripts/verify_run.py --run-dir artifacts/runs/<run-id> --project-root .
# or: make verify RUN=artifacts/runs/<run-id>
```

`--project-root` is required (GATE-001 correction round 3) and must point at
a trusted checkout whose `configs/data.yaml` is the canonical, trusted
policy -- normally this repository's own root (`.`), and never the run
directory being audited or any other location a run's own artifacts could
influence. `make verify` wires this from its own `PROJECT_ROOT` variable
(defaults to `.`; override only to audit against a different trusted
checkout).

The verifier recomputes OOF RMSE from saved predictions, checks ID and fold
integrity, re-hashes available raw sources, confirms target exclusion, and
writes `verification.json` plus `verification.md`. A failed verdict blocks
promotion regardless of leaderboard promise.

## Validation contract

The primary configuration uses expanding-window validation over unique time
steps. No validation observation may be earlier than or equal to the latest
training observation for its fold. A separate spatial configuration withholds
coarse latitude/longitude blocks to measure geographic robustness.

The exact leaderboard proxy must be chosen only after inspecting the actual
test geometry:

- later test dates: expanding-window or rolling-origin validation;
- unseen cells: blocked spatial validation;
- mixed test geometry: spatiotemporal blocks.

Random K-fold is available only as a diagnostic and must never become the
primary selection metric without a written decision.

## Features

The deterministic feature builder can add:

- parsed year/month and continuous month index;
- cyclical month sine/cosine;
- latitude/longitude spherical encodings;
- coarse spatial blocks;
- soil-moisture and TWS interactions;
- SPEI short-vs-long contrasts where matching columns exist.

It excludes `Target` by construction. Target-derived climatologies, rolling
statistics, encodings, lag joins, and neighbour targets are intentionally not
implemented in the deterministic builder; they require fold-local fitting and
an explicit leakage review.

## Residual prediction

The residual configurations learn:

```text
delta = Target - TWS_t
prediction = TWS_t + predicted_delta
```

This turns persistence into the reference point. It is a hypothesis, not an
assumption: the experiment is accepted only when fixed validation improves.

## Build an ensemble

After at least two compatible runs have complete OOF and test predictions:

```bash
python scripts/build_ensemble.py \
  --config configs/ensemble.yaml
```

The ensemble:

- inner-joins predictions by `ID`;
- verifies identical OOF targets and coverage;
- learns nonnegative OOF blend weights;
- normalizes weights to sum to one;
- reports member and blended RMSE;
- saves test predictions with full provenance.

Weights must be frozen before consulting the public leaderboard.

## Create a submission

```bash
python scripts/make_submission.py \
  --predictions artifacts/runs/<run-id>/test_predictions.csv \
  --sample data/raw/SampleSubmission.csv \
  --output submissions/<submission-id>.csv \
  --run-id <run-id>
```

The command refuses to write unless:

- columns are exactly `ID` and `Target`;
- every test ID appears exactly once;
- no ID is missing or duplicated;
- all predictions are finite and numeric;
- output row count matches the sample;
- provenance is recorded in `submissions/registry.csv`.

It does **not** upload to Zindi.

## Reproduce the selected solution

```bash
python scripts/reproduce_final.py \
  --config configs/010_ridge_residual.yaml \
  --output submissions/reproduced_final.csv
```

This runs the configured experiment, creates the submission, and refreshes
the report assets. The final selected configuration should complete from raw
files without manual spreadsheet edits.

## Tests

```bash
pytest -q
```

Tests cover:

- composite-ID parsing and schema checks;
- chronology and spatial-group isolation;
- exclusion of target columns from features;
- exact RMSE calculation;
- ID-based ensemble and submission alignment;
- rejection of malformed submissions;
- deterministic end-to-end execution on synthetic data.
- independent recomputation and audit of completed run artifacts.

## Loop-engineering workflow

The durable loop is:

```text
MISSION + STATE
    -> select one hypothesis from TASKS
    -> run one immutable config
    -> independent leakage/reproducibility check
    -> record metrics and evidence
    -> update STATE and DECISIONS
    -> choose the next hypothesis
```

Recommended agent roles:

- **Explorer:** read-only data/idea investigation; proposes a measurable
  hypothesis.
- **Builder:** implements one approved feature or model in an isolated
  worktree.
- **Verifier:** checks chronology, leakage, tests, reproducibility, and report
  evidence independently of the builder.

No loop may spend a submission automatically. Public leaderboard feedback is
scarce, noisy evidence because only about 30% of the test set is public.

## Competition links

- [Information and rules](https://zindi.world/competitions/one-step-ahead-of-drought-forecasting-global-water-storage-challenge)
- [Data description](https://zindi.world/competitions/one-step-ahead-of-drought-forecasting-global-water-storage-challenge/data)

The repository records a checked snapshot in `docs/competition_spec.md`.
Always re-check the live rules before final submission.
