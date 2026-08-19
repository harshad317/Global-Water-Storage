# Project state

Last updated: 2026-08-19

This is the short, durable memory for the next human or agent. Keep it
factual, current, and brief. Detailed run-by-run history belongs in
`TASKS.md`'s Run/evidence column; durable architectural choices belong in
`DECISIONS.md`. This file holds only current state, never a day-by-day
narrative -- do not append new dated activity bullets here.

## Stage

**DATA-001, PIPE-001 (feature-exclusion enforcement), PIPE-002
(raw/canonical schema-role separation), GATE-001 (signed-source immutability
enforcement), VAL-001 (primary frozen validation split), BASE-004 (first
real candidate, mask-aware Ridge), and BASE-005 (causal-recursive
persistence/Ridge-residual/LightGBM-residual ladder) are all accepted.
BASE-005's recursive LightGBM run (`032_recursive_lgbm_residual`) is the
current best model (pooled OOF RMSE 0.700500; public leaderboard score
0.788048336) and this repository has since been reconciled into one
canonical, reproducible BASE-005 checkpoint (2026-08-19, DECISIONS.md
D-028); see "Next action" below for all three packaged candidates' recorded
public scores and outstanding human approval.** A synthetic end-to-end run that
reproduces the complete official naming asymmetry (Train `sample_id`/
`target`, Test `ID`/`TWS_t_masked`) passes `run_experiment`, `audit_run`,
ensemble alignment, and submission construction/validation. PIPE-002 closed a
leakage gap: calendar/spatial derived features (`year`/`month`/`month_index`/
`month_sin`/`month_cos`, `latitude`/`longitude` and their spherical and
spatial-bin derivatives) are gated by `DatasetSchema.feature_columns` the
same way TWS/soil/SPEI derived features already were; `audit_run` enforces
canonical `ID`/`Target` regardless of a run's raw config naming and requires
`test_predictions.csv` to exactly match `SampleSubmission.csv`'s ID set;
`build_ensemble` rejects non-canonical `join_key`/`target_column`
configuration explicitly. GATE-001 closes a separate, independent trust gap:
`docs/data_contract.md` is a generated evidence snapshot, not approval by
itself, so an official (human-gated) run now independently re-verifies all
five approved source files' current hashes against the signed contract
before a run directory exists, writes any artifact, loads any CSV, or fits
anything, and `audit_run` independently re-derives the same evidence
afterward rather than trusting a run's own recorded hashes. A first
correction round (2026-08-13) hardened `audit_run` after independent review
found reproducible audit bypasses: it independently re-checks
`data/verification.yaml`'s own sign-off before trusting the signed
contract's Source files table, recomputes a run's persisted
`resolved_config.yaml` hash against `metadata.json`'s recorded
`config_hash`, classifies a run as official fail-closed, and requires each
of the five source paths to match an exact per-key filename. A second
correction round (2026-08-13) found that round-1 fix still trusted a run's
own `resolved_config.yaml` too much: `audit_run` now requires an explicit,
caller-supplied `project_root` (a trusted project checkout, never the run
directory itself) and derives official/synthetic classification plus the
canonical contract/verification/five-source-file paths exclusively from
`project_root/configs/data.yaml` -- nothing a run's own artifacts claim
about any of that can influence the audit any more. `enforce_source_immutability`
now also fails closed, before any data loads, when a config's paths
structurally look official but `human_gate.require_verified_contract` is
false or missing, instead of silently treating it as synthetic. And the
former "recheck after loading" mechanism (a second, separate re-hash) is
superseded by an atomic hash-and-parse read inside `_load_data`: each
official CSV's bytes are read from disk exactly once, and both the hash
check and the parsed DataFrame come from that single copy, closing a
swap-and-restore window a separate hash-then-parse (or a later, separate
re-hash) could not. A third correction round (2026-08-13, D-018) closed
three further reproduced bypasses in the second round's design: `audit_run`'s
trusted `project_root/configs/data.yaml` must now exist and be readable --
a missing one fails the audit outright instead of being silently treated as
"no policy, so synthetic"; `enforce_source_immutability` and `audit_run` now
classify official/synthetic through one shared function,
`data.classify_data_gate`, which fails closed on ANY ONE (not only all
three) official-only path still configured while the flag is off, closing a
"disable the flag and remove just one path" dodge the second round's
per-side, all-three-required checks missed; and for an official audit,
`test_predictions_match_sample_submission` now resolves
`SampleSubmission.csv` from the TRUSTED `project_root`, never from the run's
own `resolved_config.yaml`, so a run cannot redirect that check at a decoy
file engineered to match incomplete predictions. A fourth correction round
(2026-08-13, D-019) retired round three's `classify_data_gate`
official/synthetic heuristic entirely in favor of one explicit, top-level
`data_config.data_mode` field -- `"official"` or `"synthetic"`, never
inferred from `human_gate` or from paths being configured or absent -- so a
missing or invalid `data_mode` now fails closed in both
`enforce_source_immutability` and `audit_run`, and an explicit `"synthetic"`
is honored unconditionally even for a config that is official in every other
respect. An explicit `"official"` declaration must still be internally
consistent -- `human_gate.require_verified_contract: true` and every
required official path configured, checked by a shared
`official_mode_problems` function before a run directory is created and
again by the audit -- and for an official audit the signed contract and the
trusted `SampleSubmission.csv` are now each read exactly once, atomically
hashing and parsing the same in-memory bytes rather than a separate
hash-only read followed by a separate parse. A fifth correction round
(2026-08-13, D-020) closed the one item the fourth round flagged for the
record plus a matching audit-side gap: `_load_data` now resolves `data_mode`
before anything else, so a synthetic config never inspects `human_gate` at
all; `enforce_source_immutability` and `_load_data` each verify the signed
contract through one shared helper that reads its bytes exactly once per
call, bringing the contract's total reads across one official run down to
two (one per call site) rather than four; and `audit_run`'s general
`available_source_hashes_match` check now reuses the trusted
`SampleSubmission.csv` hash already read atomically elsewhere in the same
audit, instead of an independent re-read of the identical file.

**GATE-001 is accepted (2026-08-13).** This checkpoint was closed against the
real official files, not synthetic fixtures: the full 139-test suite,
`ruff check .`, `git diff --check`, a Python 3.9 syntax check, and the real
`enforce_source_immutability` preflight all passed against the actual
`Train.csv`/`Test.csv`/`SampleSubmission.csv`/`StarterNotebook.ipynb`/
`Trustworthiness_Evaluation.pdf` and the human-signed `data/verification.yaml`
(`status: verified`, reviewer `Harshad`, `reviewed_at: 2026-08-13`).
`docs/data_contract.md`'s own generated text still literally reads
UNVERIFIED and was left untouched -- that text is a snapshot of generation
time, not the approval itself (D-012, D-020), and hand-editing a signed
contract or `data/verification.yaml` is never permitted regardless of
status. This status transition was explicitly pre-authorized, conditional on
those checks passing; no further "audit the audit" review round was run.

**VAL-001 is accepted (2026-08-13).** *(Historical: this paragraph documents
the ORIGINAL 2026-08-13 freeze and the `_v1` artifact directory. As of
2026-08-19 the configured, currently-verified artifact is `_v2` -- same split
ID and geometry, migrated artifact format -- see the paragraph immediately
below for the current state and DECISIONS.md D-029.)* The primary
expanding-window split is frozen for real against the actual `Train.csv` as
split ID
`expanding_time_18origins_3fold_v1` (3 folds; `validation_steps: 18`;
`minimum_train_steps: 84`; `gap_steps: 0`; 84 + 18*3 = 138 = Train's exact
observed-timestamp count, so the folds partition every Train month with none
left over). Fold boundaries were independently confirmed against real data
to match exactly: fold 0 trains through 2009-09 (1,311,187 rows) and
validates 2009-10..2011-05 (280,836 rows); fold 1 trains through 2011-05
(1,592,023 rows) and validates 2011-08..2013-07 (280,936 rows); fold 2
trains through 2013-07 (1,872,959 rows) and validates 2013-11..2015-08
(281,062 rows); 842,834 validation assignments in total. `gap_steps: 0` is
deliberate: Train's last month (2015-08) is exactly one calendar month
before the real Test set's first forecast origin (2015-09) with zero
artificial buffer, and every one of the 15,552 first-origin Test rows has a
visible `TWS_t`. A real freeze/verify mechanism now exists
(`drought_forecast.split_freeze`, `scripts/freeze_split.py freeze|verify`):
a compact validation-only artifact (`ID`, `fold`, `validation_time`,
`simulated_tws_t_masked`) plus a manifest (split configuration, Train hash,
assignment hash, fold dates/counts, code/config provenance, generation time)
under `artifacts/splits/expanding_time_18origins_3fold_v1/` -- the artifact
`split.frozen_dir` pointed at, and this mechanism verified against, at the
time (as of 2026-08-19 it points at the migrated `_v2` artifact instead; see
below) -- which refuses silent overwrites and independently re-verifies
whichever directory is currently configured on every official run
(`drought_forecast.experiment.enforce_frozen_split`, opt-in via
`split.frozen_dir`, wired into `configs/split_primary.yaml`) -- rejecting a
missing, provisional, stale, tampered, semantically different, or
live-unreproducible artifact before a run directory exists. A
target-independent simulation of prediction-time `TWS_t` availability
(`drought_forecast.availability`) is independently confirmed to reproduce
the real, official `Test.csv`'s `TWS_t_masked` column exactly (186,913 of
280,961 rows masked, zero mismatches) and is applied per fold to the frozen
split (700,620 of 842,834 validation rows masked, 142,214 visible). See
DECISIONS.md D-021 for the full evidence trail. Full suite 139->167,
167/167 passing; `ruff check .` clean; syntax check clean.

**VAL-001's frozen artifact was migrated to the canonical v2 format
(2026-08-19) and is configured + locally verified.** `configs/split_primary.yaml`'s
`frozen_dir` now points at `artifacts/splits/expanding_time_18origins_3fold_v2/`
(the same logical split ID and geometry, unchanged -- only the artifact
directory/format is versioned): the original 2026-08-13 `_v1` freeze was
written by a legacy `split_freeze.py` in a non-canonical
`manifest.json`/ID-first-column format that the canonical, restored
`split_freeze.py` (BASE-005 reconciliation, D-028) cannot verify
(`verify_frozen_split` fails closed against `_v1` with a missing-`manifest.yaml`
error); `_v2` is a non-destructive re-freeze of the identical split in the
canonical `manifest.yaml`/fold-first-column format, confirmed semantically
identical to `_v1` before the switch (same 842,834 IDs, same fold/
validation_time/simulated_tws_t_masked values, same assignment hash
`894c14f4...`), and `_v1` itself was left byte-for-byte untouched. This
device's real, user-generated `_v2` artifact (not a sandbox-generated copy)
has been independently confirmed present and clean: both
`scripts/freeze_split.py verify` and the production `enforce_frozen_split`
preflight pass against it, and its `validation_assignments.csv` hash
(`894c14f4...`) matches byte-for-byte. See DECISIONS.md D-029,
`configs/split_primary.yaml`'s own dated migration comment, and
`docs/validation_strategy.md`'s Status note for the full detail.

**BASE-004 is accepted (2026-08-13): the first real candidate.** One
official, mask-aware, direct-Target Ridge run
(`005_ridge_direct_maskaware-20260813T171135159737Z-e724a3ab`, config
`configs/005_ridge_direct_maskaware.yaml`) completed against the real data
and the frozen VAL-001 split: pooled OOF RMSE 0.811934 (842,834 rows);
masked-row RMSE 0.857221 (700,620 rows); visible-row RMSE 0.535566 (142,214
rows); visible-only persistence RMSE 0.572547 (16.87% coverage -- the only
persistence figure this run reports anywhere); pooled bias +0.182. `_run_cv`
gained an opt-in mask-aware validation path (`validation_masking.enabled`):
each fold's validation `TWS_t` is nulled on a copy of the feature matrix
before prediction, using ONLY the frozen split's own `simulated_tws_t_masked`
column, so the fold's own train-fitted median imputer handles it exactly
like Test's genuinely missing rows -- proven not to be a no-op by a decisive
synthetic test (an absurd out-of-range `TWS_t` on a masked row is imputed
away; the same value on a visible row reaches the estimator and blows up the
prediction). `make verify` passed all 19 checks (independent OOF RMSE
recompute matches to float precision). A local-only submission candidate
(`submissions/candidates/first_ridge_005_ridge_direct_maskaware-20260813T171135159737Z-e724a3ab.csv`,
SHA-256 `c9988981251d7edb48e087143226581b7e0193ac9bf9ca2ac78c14a59ceafd92`) was
built and independently re-validated (280,961 rows; exact columns/ID
set/order; unique/non-null IDs; all-finite Target). Spatial stress
deliberately deferred (sandbox memory headroom well below the mission's 18GB
Mac target), not skipped. See DECISIONS.md D-022 for the full evidence
trail. Full suite 167->170, 170/170 passing; `ruff check .` clean. This
candidate was subsequently submitted externally by the human (2026-08-13);
public score 0.912043271 is recorded in `submissions/registry.csv`
(DECISIONS.md D-026), and it was later superseded as the accepted best model
by BASE-005 (below) on every gate metric. Registry `human_approved_at`/
`human_approved_by`/`selected_for_private` remain empty for all three
packaged candidates -- see "Next action" for current status.

## Frozen objective

Predict `TWS(t+1)` from information available at time `t`. Optimize the complete
50% RMSE / 30% trustworthiness / 20% innovation-and-practicality evaluation.

## Current best

| Item | Value |
|---|---|
| Accepted run | `032_recursive_lgbm_residual-20260818T091012643697Z-ebcab2a0` (BASE-005, recursive LightGBM residual) |
| Primary OOF RMSE | 0.700500 (pooled, 842,834 rows) |
| Public leaderboard score | 0.788048336 (DECISIONS.md D-027) |
| Reproducible candidate | `submissions/candidates/third_recursive_lgbm_032_recursive_lgbm_residual-20260818T091012643697Z-ebcab2a0.csv` (submitted externally 2026-08-18; registry approval fields not yet recorded) |

All three packaged, independently verified candidates have now been
submitted externally by the human, with public scores recorded (lower RMSE
is better; DECISIONS.md D-026/D-027):

| Candidate | Local OOF RMSE | Public score | Notes |
|---|---:|---:|---|
| BASE-004 `005_ridge_direct_maskaware` (mask-aware Ridge) | 0.811934 | 0.912043271 | Submitted 2026-08-13; superseded |
| BASE-005 rung B `031_recursive_ridge_residual` (recursive Ridge) | 0.709940 | 0.793204417 | Submitted 2026-08-18; superseded |
| BASE-005 rung C `032_recursive_lgbm_residual` (recursive LightGBM) | 0.700500 | 0.788048336 | Submitted 2026-08-18; current best |

None of the three has a recorded `human_approved_at`/`human_approved_by`/
`selected_for_private` in `submissions/registry.csv` yet (see "Next
action"). BASE-004-specific slice metrics, not yet reproduced for BASE-005's
rungs (see each run's own `report.md`): persistence OOF RMSE 0.572547
(visible-only, 142,214 rows / 16.87% coverage); spatial stress RMSE not
measured (deliberately deferred, sandbox memory headroom); extreme-event
RMSE 1.811762 (low/high tail, see `slice_metrics.csv`).

## Active work

| Task | Owner | Started | Status |
|---|---|---|---|
| Repository bootstrap | Coordinator | 2026-08-12 | Completed |
| Official data inspection (DATA-001) | Agent (Explorer) | 2026-08-12 | Accepted -- human-signed 2026-08-13 |
| Feature-exclusion pipeline enforcement (PIPE-001) | Agent (Explorer) | 2026-08-13 | Accepted 2026-08-13 |
| Schema-role boundary hardening (PIPE-002) | Agent (Explorer) | 2026-08-13 | Accepted 2026-08-13 |
| Signed-source immutability enforcement (GATE-001) | Agent (Explorer) | 2026-08-13 | Accepted 2026-08-13 -- checkpoint closed against real official data |
| Primary validation split (VAL-001) | Agent (Explorer) | 2026-08-13 | Accepted 2026-08-13 -- frozen against real data |
| First mask-aware Ridge candidate (BASE-004) | Agent (Explorer) | 2026-08-13 | Accepted 2026-08-13 -- run + verify + packaging complete; submitted externally 2026-08-13, public score recorded (D-026); superseded by BASE-005 |
| Causal-recursive ladder (BASE-005) | Agent (Explorer) | 2026-08-18 | Accepted 2026-08-18 -- 3 runs (persistence/Ridge-residual/LightGBM-residual) against real data; rungs B/C submitted externally 2026-08-18, public scores recorded (D-027); rung C (`032`) is current best |
| BASE-005 repository reconciliation | Agent (Explorer) | 2026-08-19 | Completed 2026-08-19 -- one canonical checkpoint (D-028); repo-hygiene only, no model/metric/candidate change |

## Human gates

- [x] Official files placed unchanged in `data/raw/`. Human-signed
  2026-08-13 in `data/verification.yaml` (not written by any agent).
- [x] Generated `docs/data_contract.md` reviewed and marked verified --
  `data/verification.yaml`: `status: verified`.
- [x] Matching approval hash recorded by a human in `data/verification.yaml`.
- [x] Primary split chosen after train/test geometry inspection. Frozen
  2026-08-13 as `expanding_time_18origins_3fold_v1` (see DECISIONS.md D-021).
- [ ] Any external source explicitly approved.
- [ ] Submission candidate explicitly approved before upload.
- [ ] Two private-leaderboard candidates explicitly selected before close.

## Submission budget

| Counter | Used | Limit |
|---|---:|---:|
| Today | 0 | 5 |
| Overall | 3 | 200 |

All 3 overall submissions were made externally by the human (BASE-004 on
2026-08-13; BASE-005 rungs B and C on 2026-08-18 -- see "Current best" and
DECISIONS.md D-026/D-027), never by an automated tool or agent. No tool or
agent is authorized to spend this budget.

## Known blockers and risks

1. **Resolved 2026-08-13 by VAL-001 + BASE-004.** Test has `TWS_t` missing in
   66.5263% of rows (0% in train). VAL-001 resolved WHICH validation rows
   should simulate that same missingness (a target-independent rule --
   masked exactly when the same held-out population has another row for the
   identical cell one calendar month earlier -- confirmed to reproduce the
   real `TWS_t_masked` column exactly) and implemented it as a frozen,
   per-fold artifact. BASE-004 implemented HOW a model handles a missing
   `TWS_t`: each fold's validation `TWS_t` is nulled (only where the frozen
   artifact marks it masked) on a copy of the feature matrix fed to
   `estimator.predict()`, and the SAME fold-fitted median imputer
   (`docs/leakage_policy.md`) that already runs inside every fold fills the
   gap -- proven not to be a no-op by a dedicated synthetic test. Real Test's
   own natural `TWS_t` missingness needs no separate handling: it passes
   through the identical fold-fitted imputer already.
2. **Open:** The trustworthiness PDF has not yet been extracted into a
   criterion-level evidence checklist (needed for TRUST-001).
3. **Resolved 2026-08-13 by VAL-001** (full evidence in TASKS.md and
   DECISIONS.md D-021): the primary split is frozen as
   `expanding_time_18origins_3fold_v1`, matching D-003's provisional
   expanding-window choice, now confirmed against the real measured geometry
   (Train 2002-05-01..2015-08-01 / 138 observed months, Test
   2015-09-01..2018-12-01 / 18 observed months across a 40-calendar-month
   span, identical 15,715 lat/lon cells in both -- locations seen, only
   dates later).
4. **Resolved 2026-08-13 by PIPE-001/PIPE-002** (full evidence in TASKS.md):
   `features.py`/`experiment.py` now enforce `DatasetSchema.feature_columns`
   as the single allowlist for both raw and derived/interaction features,
   and every persisted artifact (OOF, test predictions, fold assignments,
   submissions, ensemble alignment) now keys on canonical `ID`/`Target`
   regardless of the raw source files' own column names -- including
   Train's real id/target columns (`sample_id`/`target`), which differ from
   Test/Sample's (`ID`/`Target`). `_slice_metrics`'s former hardcoded
   `raw_rows["ID"]` (raised `KeyError: 'ID'` against the real Train file) is
   fixed. PIPE-002's continuation (2026-08-13) closed the same class of gap
   for calendar/spatial derived features (`year`/`month`/`month_index`/
   `month_sin`/`month_cos`, `latitude`/`longitude` and their spherical/
   spatial-bin derivatives), and hardened `audit_run` (canonical `ID`/
   `Target` enforced regardless of a run's raw config naming; a run's
   `test_predictions.csv` now required to exactly match `SampleSubmission.csv`'s
   ID set, resolved from the run's own `resolved_config.yaml`) and
   `build_ensemble` (explicit rejection of non-canonical `join_key`/
   `target_column` configuration).
5. **Clarified 2026-08-13 by GATE-001, hardened 2026-08-13 by five
   correction rounds (D-016, D-017, D-018, D-019, D-020):** `docs/data_contract.md`
   is a generated evidence snapshot, not the approval itself -- regenerating
   it proves nothing about whether the current raw files are authorized.
   Authoritative human approval is `data/verification.yaml` (status,
   reviewer, date) plus an exact match between its recorded
   `contract_sha256` and the contract's current hash (D-012), plus the five
   official source files' current hashes still matching what that signed
   contract recorded for them (D-015) under an exact per-key required
   filename (`data.py`'s `IMMUTABLE_SOURCE_FILENAMES`, not a basename-only
   lookup). Whether any of this applies at all is decided by one explicit,
   top-level `data_config.data_mode` field -- `"official"` or `"synthetic"`,
   never inferred from `human_gate`, from paths being configured or absent,
   or from anything else (`data.resolve_data_mode`, D-019, replacing
   D-017/D-018's `classify_data_gate` official-looking-paths heuristic
   entirely); a missing or invalid `data_mode` fails closed in both the
   preflight and the audit, and an explicit `"synthetic"` is honored
   unconditionally even for a config that is official in every other
   respect. An explicit `"official"` declaration must still be internally
   consistent -- `human_gate.require_verified_contract: true` AND every
   required official path configured (`data.official_mode_problems`, D-019,
   shared by both sides) -- checked independently before an official run
   (`enforce_source_immutability`, before a run directory exists, an
   artifact is written, a CSV is loaded, or anything is fit) and again
   atomically at the moment the data is actually read (`_load_data` hashes
   and parses each official CSV from one single read, D-017, superseding
   D-015's separate post-load re-hash). `audit_run` never trusts a run's own
   `resolved_config.yaml`/`metadata.json` as approval evidence (D-016), and
   as of D-017 requires an explicit, caller-supplied `project_root` -- a
   trusted project checkout, never the run directory itself -- and derives
   `data_mode` classification (through that same `resolve_data_mode`/
   `official_mode_problems`, D-019) plus the canonical contract/verification/
   five-source-file paths EXCLUSIVELY from `project_root/configs/data.yaml`,
   which must itself exist and be readable or the audit fails outright
   (D-018); it still recomputes `resolved_config.yaml`'s hash against
   `metadata.json`'s `config_hash` to detect any post-run edit, and as of
   D-018 also resolves an official run's applicable `SampleSubmission.csv`
   from that same trusted `project_root` rather than the run's own config --
   as of D-019 that trusted `SampleSubmission.csv`, and the signed contract,
   are each read exactly once, atomically hashing and parsing the same
   in-memory bytes rather than a separate hash-only read followed by a
   separate parse, and as of D-020 that same reuse extends to the general,
   best-effort `available_source_hashes_match` check, which no longer
   independently re-reads the trusted `SampleSubmission.csv` when a run's
   own claimed path for it resolves to the identical file. As of D-020,
   `experiment.py::_load_data` also resolves `data_mode` before doing
   anything else, so a synthetic config never inspects `human_gate` at all
   (previously it could, harmlessly in most cases but not when `human_gate`
   was itself malformed or still set to require verification), and both
   `enforce_source_immutability` and `_load_data` verify the signed contract
   through one shared, atomic-read helper, bringing the contract's own total
   reads across one official run down to two (one per call site) rather than
   four. Never hand-edit a signed `docs/data_contract.md` or
   `data/verification.yaml`; regenerate and re-review through the normal
   inspection flow instead.

## Next action

BASE-004's candidate is built, independently verified, and packaged
(`submissions/candidates/first_ridge_005_ridge_direct_maskaware-20260813T171135159737Z-e724a3ab.csv`).
Its user-reported public score (0.912043271) is now recorded in
`submissions/registry.csv` against that same submission_id (DECISIONS.md
D-026); `submitted_at` and any rank/private score remain blank -- not
reported by the human, never invented.

BASE-005 (causal recursive rollout, replacing median-imputed `TWS_t` with the
model's own prior-month prediction on every masked row) ran its full bounded
ladder against the real data and produced two further eligible candidates,
both independently verified and packaged, both materially stronger than
BASE-004 on every gate metric (DECISIONS.md D-023 through D-025; TASKS.md
BASE-005). Both candidates' user-reported public scores are now recorded too
(DECISIONS.md D-027) -- both beat BASE-004's public score by a similar margin
to their local-OOF gap, and preserve the same B-vs-C ordering seen locally:

- `submissions/candidates/second_recursive_ridge_031_recursive_ridge_residual-20260818T090336400623Z-47b11a1b.csv`
  (recursive Ridge residual; local OOF RMSE 0.709940; public 0.793204417).
- `submissions/candidates/third_recursive_lgbm_032_recursive_lgbm_residual-20260818T091012643697Z-ebcab2a0.csv`
  (recursive LightGBM residual, the ladder's best performer; local OOF RMSE
  0.700500; public 0.788048336).

Nothing further is automated for any of the three packaged candidates:

1. A human reviews each run's report/evidence (`artifacts/runs/005_ridge_direct_maskaware-20260813T171135159737Z-e724a3ab/report.md`,
   `artifacts/runs/031_recursive_ridge_residual-20260818T090336400623Z-47b11a1b/report.md`,
   `artifacts/runs/032_recursive_lgbm_residual-20260818T091012643697Z-ebcab2a0/report.md`,
   DECISIONS.md D-022 through D-026) and the three candidate CSVs.
2. If satisfied, a human -- never an agent -- records explicit approval in
   `submissions/registry.csv` (`human_approved_at`/`human_approved_by`) for
   whichever candidate(s) they choose, decides `selected_for_private`, and
   performs any further Zindi action manually. All three candidates
   (BASE-004 and both BASE-005 rungs) have already been submitted externally
   by the human, and all three now have a recorded public score; none has a
   recorded `human_approved_at`/`human_approved_by`/`selected_for_private`
   yet.

This repository has since been reconciled into one canonical, reproducible
BASE-005 checkpoint (2026-08-19, DECISIONS.md D-028): `recursive.py` (not
`rollout.py`) is the sole recursive implementation; `availability.py`,
`split_freeze.py`, `audit.py`, `reporting.py`, and the `full_fit_provenance.json`
schema are unified between what production actually writes and what the
auditor/reporter read; `audit.py` now fails closed on missing recursive-run
evidence; both registry CSVs are LF-normalized and merged (device's 3 failed
`030_recursive_persistence` attempts preserved alongside the successful
rows). This is repo-hygiene/consistency work only -- it changed no model, no
metric, and no candidate file, so nothing above changed as a result. See the
reconciliation's own final report (delivered directly, not filed here) for
full verification evidence.
