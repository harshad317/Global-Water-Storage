# Agent operating contract

These instructions apply to every person or coding agent working anywhere in
this repository.

## Read before acting

Read these files in order at the beginning of every work session:

1. `MISSION.md`
2. `docs/competition_spec.md`
3. `docs/data_contract.md`
4. `docs/leakage_policy.md`
5. `docs/validation_strategy.md`
6. `DECISIONS.md`
7. `STATE.md`
8. `TASKS.md`

If the data contract is still marked `UNVERIFIED`, the only permitted modeling
work is synthetic smoke testing or baseline design. Inspect the real files and
obtain human sign-off before treating any inferred schema as fact.
The checked-in experiment configs enforce the corresponding approval and
contract hash through `data/verification.yaml`; agents must never mark it
verified on a human's behalf.

`docs/data_contract.md` is a generated evidence snapshot, not the approval
itself -- regenerating it proves nothing about whether the current raw files
are authorized. Authoritative human approval is `data/verification.yaml`
(status, reviewer, date) plus an exact match between its recorded
`contract_sha256` and the contract file's current hash, plus the five
official source files' current hashes still matching the hashes that signed
contract recorded for them, under an exact per-key required filename, not a
basename-only lookup. Whether any of this applies at all is decided by one
explicit, top-level `data_config.data_mode` field -- `"official"` or
`"synthetic"`, never inferred from `human_gate`, from paths being configured
or absent, or from anything else (`drought_forecast.data.resolve_data_mode`;
GATE-001 correction round 5). A missing or invalid `data_mode` fails closed
in both the preflight and the audit; an explicit `"synthetic"` is honored
unconditionally, even for a config that is official in every other respect,
since an explicit declaration is authoritative over every other signal --
closing off the earlier "does this look official" heuristic entirely. An
explicit `"official"` declaration must still be internally consistent --
`human_gate.require_verified_contract: true` AND every required official
path configured (`drought_forecast.data.official_mode_problems`, shared by
both the preflight and the audit) -- checked before
`drought_forecast.experiment.enforce_source_immutability` does anything
else: before an official run creates a run directory, writes an artifact,
loads a CSV, or fits anything. `drought_forecast.experiment._load_data`
then hashes and parses each official CSV from the exact same bytes, read
once, immediately before that data is actually used, closing the window
between the preflight check and loading more strongly than a second,
separate re-hash could. `_load_data` resolves `data_mode` before doing
anything else, so a synthetic config never inspects `human_gate` at all --
not merely happens to pass whatever it contains (GATE-001 correction round
6). Both `enforce_source_immutability` and `_load_data` verify the signed
contract through one shared helper,
`drought_forecast.experiment._verify_and_parse_contract`, which reads the
contract's bytes exactly once per call -- hash-checking
`data/verification.yaml`'s approval and parsing the Source files table from
that same read -- bringing the contract's total reads across one official
run down to two, one per call site, deliberately not collapsed to a single
shared read, since the two call sites must still verify at the two
different moments that close the swap-and-restore window described above.
`drought_forecast.audit.audit_run` independently re-derives the same
evidence afterward, but requires a caller-supplied `project_root` -- a
trusted project checkout, never the run directory being audited -- and
reads `data_mode` plus the canonical contract, verification, and required
source-file paths EXCLUSIVELY from `project_root/configs/data.yaml`, which
must itself exist and be readable: a missing or unreadable trusted policy
file fails the audit outright instead of being silently treated as proof
the run is synthetic. None of a run's own `resolved_config.yaml` (its
`data_mode`, its `human_gate` flag, its claimed paths, or its recorded
hashes) can influence that classification or path resolution any more; for
an official run this also covers `SampleSubmission.csv` itself, which
`audit_run` resolves from the trusted `project_root` rather than the run's
own config, so a run cannot redirect that check at a decoy file engineered
to match incomplete predictions -- and the signed contract and the trusted
`SampleSubmission.csv` are each read exactly once, atomically hashing and
parsing the same in-memory bytes, never a separate hash-only read followed
by a separate parse (GATE-001 correction round 5). The general, best-effort
`available_source_hashes_match` check (every run, official or not, resolved
from the run's own config) reuses that same trusted `SampleSubmission.csv`
hash whenever a run's own claimed path for that key resolves to the
identical file, instead of a second, independent hash read of it (GATE-001
correction round 6). `audit_run` only cross-checks a run's self-reported
`verified_source_hashes` against this independently-derived evidence, never
trusting it alone. Never alter a
signed `docs/data_contract.md` or `data/verification.yaml` by hand;
regenerate and re-review through the normal inspection flow instead.

## Roles

- **Explorer:** performs read-only investigation and proposes one measurable
  hypothesis with cost and leakage risk.
- **Builder:** implements one approved task in an isolated branch/worktree and
  produces tests and artifacts.
- **Verifier:** independently reviews prediction-time availability, split
  isolation, reproducibility, tests, and rubric evidence. The verifier should
  not be the builder for a serious candidate.
- **Coordinator:** chooses work from `TASKS.md`, prevents duplicate effort,
  merges only verified changes, and updates durable state.
- **Human owner:** resolves ambiguous rules, approves external sources, spends
  submission budget, and selects the two private-leaderboard candidates.

## The work loop

1. Read the durable memory and check whether another worker owns the task.
2. Select one unblocked hypothesis with a measurable acceptance condition.
3. Record the owner and status in `STATE.md`/`TASKS.md` before long work.
4. Make the smallest change that can test the hypothesis.
5. Run relevant tests and the frozen validation; do not silently change the
   split, seed, or metric.
6. Save the resolved config, data hash, Git revision, fold predictions,
   metrics, runtime, and notes in an isolated run directory.
7. Append exactly one result row to `experiments/registry.csv`, including
   failures.
8. Ask a separate verifier to check leakage and reproducibility.
9. Update `docs/rubric_evidence.md`, `STATE.md`, and `DECISIONS.md` when the
   result changes project knowledge.
10. Hand off with the exact next action and any unresolved risk.

Never run an open-ended “make it better” loop. Every loop needs a budget, a
stopping condition, and a named acceptance test.

## Data and leakage rules

- Never modify or overwrite `data/raw/`.
- Never commit raw, interim, processed, downloaded, credential, or secret data.
- Never use the target, future TWS, future covariates, validation statistics,
  public leaderboard scores, or fold-external information as model inputs.
- Fit imputers, scalers, encoders, climatologies, feature selectors, calibration,
  and learned spatial/temporal aggregates inside each training fold.
- Shift every lag and rolling window so its newest input is available at the
  simulated prediction time.
- Join by explicit keys and assert cardinality. Never trust row order.
- Treat nearby dates and locations as dependent observations; use the frozen
  time-aware primary split and separate spatial stress test.
- External data is forbidden until it is approved in
  `data/external_sources.yaml` with license, public URL, release latency,
  retrieval steps, hashes, and a leakage review.
- If prediction-time availability cannot be proved, exclude the feature.

The complete policy in `docs/leakage_policy.md` is authoritative.

## Experiment rules

- One config represents one immutable experiment.
- One experiment answers one hypothesis from `TASKS.md`.
- Use fixed seeds and deterministic options where available.
- Compare serious candidates with persistence on identical folds and rows.
- Do not tune against public leaderboard results.
- Do not delete failed run records or selectively hide unfavorable slice
  metrics.
- Do not accept a model from aggregate RMSE alone: review time, geography,
  extremes, missingness, and resource use.
- Changes to primary validation, target interpretation, or selection policy
  require a dated entry in `DECISIONS.md` before use.

## Engineering rules

- Put reusable behavior in `src/drought_forecast/`; keep scripts thin.
- Notebooks may call package code but must not contain the only copy of model or
  feature logic.
- Add or update tests for schema, chronology, leakage, metric, ID alignment, and
  submission contracts as relevant.
- Keep changes scoped; do not overwrite another worker's unrelated edits.
- Use open-source dependencies available to every competitor. AutoML is not
  allowed by the competition rules.
- Never expose credentials, personal data, or private challenge assets in logs.

## Submission safety boundary

Agents may generate and validate a local submission candidate. Agents must not:

- sign into Zindi;
- upload a file;
- call an upload endpoint;
- select private-leaderboard submissions;
- store or request Zindi credentials; or
- mark `human_approved` in the submission registry on a human's behalf.

Before a human upload, the candidate must pass submission tests, have a file
hash and run provenance, be entered in `submissions/registry.csv`, and receive
an explicit human approval. The human records the public score and submission
time afterward. Five daily submissions and 200 total are hard upper bounds,
not targets.

## Stop and escalate

Stop rather than guess when:

- official rules conflict with repository assumptions;
- target, ID, time, coordinate, or label semantics are ambiguous;
- a feature's availability at prediction time is uncertain;
- external data, network access, credentials, or paid compute are needed;
- validation geometry must change;
- a result would consume submission budget; or
- reproducibility or leakage checks fail.

Record the blocker in `STATE.md` and give the human the smallest decision that
unblocks progress.

## Definition of done for a task

A task is done only when its acceptance condition is measured, tests pass,
artifacts and provenance exist, the registry is updated, an independent review
has no unresolved critical finding, and durable state names the next move.
