# Project state

Last updated: 2026-08-12

This is the short, durable memory for the next human or agent. Keep it factual,
current, and brief. History belongs in registries and `DECISIONS.md`.

## Stage

**Implementation complete / blocked on official data inspection.** The full
pipeline and independent verifier pass synthetic end-to-end tests. No
real-data experiment is yet valid.

## Frozen objective

Predict `TWS(t+1)` from information available at time `t`. Optimize the complete
50% RMSE / 30% trustworthiness / 20% innovation-and-practicality evaluation.

## Current best

| Item | Value |
|---|---|
| Accepted run | None |
| Primary OOF RMSE | Not measured |
| Persistence OOF RMSE | Not measured |
| Spatial stress RMSE | Not measured |
| Extreme-event RMSE | Not measured |
| Public leaderboard score | Not submitted |
| Reproducible candidate | None |

## Active work

| Task | Owner | Started | Status |
|---|---|---|---|
| Repository bootstrap | Coordinator | 2026-08-12 | Completed |
| Official data inspection (DATA-001) | Agent (Explorer) | 2026-08-12 | Measured — human sign-off pending |

## Human gates

- [ ] Official files placed unchanged in `data/raw/`.
- [ ] Generated `docs/data_contract.md` reviewed and marked verified.
- [ ] Matching approval hash recorded by a human in `data/verification.yaml`.
- [ ] Primary split chosen after train/test geometry inspection.
- [ ] Any external source explicitly approved.
- [ ] Submission candidate explicitly approved before upload.
- [ ] Two private-leaderboard candidates explicitly selected before close.

## Submission budget

| Counter | Used | Limit |
|---|---:|---:|
| Today | 0 | 5 |
| Overall | 0 | 200 |

No tool or agent is authorized to spend this budget.

## Known blockers and risks

1. Raw files are present and measured (2,154,021 train rows, 280,961 test
   rows — matches published counts), but `docs/data_contract.md` is still
   UNVERIFIED pending human sign-off; no real-data modeling is permitted yet.
2. REVIEW warning from inspection: `Train/test feature columns differ; extra
   in test=['TWS_t_masked']`. Test also has `TWS_t` missing in 66.5263% of
   rows (0% missing in train). Needs a human decision on prediction-time
   availability of `TWS_t` at test time and whether `TWS_t_masked` is a
   legitimate release-time flag or a leakage risk.
3. Train's ID column is named `sample_id`; Test's is named `ID`. Train's
   target column is lowercase `target`; `SampleSubmission.csv`'s is
   capitalized `Target` (dtype `int64`, likely a placeholder). Column-name
   mapping across files needs explicit human confirmation before any join
   logic is trusted.
4. Measured geometry: Train spans 2002-05-01 to 2015-08-01, Test spans
   2015-09-01 to 2018-12-01 — no date overlap, test strictly later. Both
   share the same 15,715 unique lat/lon cells (no new test coordinates).
   This measured geometry is consistent with D-003's provisional
   expanding-window primary split per `docs/validation_strategy.md`, but the
   split decision itself is still not finalized/frozen.
5. The trustworthiness PDF has not yet been extracted into a criterion-level
   evidence checklist.

## Next action

`docs/data_contract.md` has been regenerated from the real raw files (see
Known blockers #1-4 above). A human must review it, resolve the REVIEW
warning and the column-naming questions, and record sign-off in
`data/verification.yaml` (`status: verified` + matching `contract_sha256`)
before VAL-001/BASE-001 or any persistence run may start.

## Last verified activity

- 2026-08-12: Competition information and data pages re-checked.
- 2026-08-12: Mission, loop boundaries, provisional configs, and evidence
  templates scaffolded.
- 2026-08-12: Data, feature, split, model, experiment, ensemble, reporting,
  submission, and independent audit modules implemented.
- 2026-08-12: Full suite passed: 39 tests, including deterministic synthetic
  training, ID-safe blending, submission validation, and run verification.
- 2026-08-12: Ruff, Python 3.9 compilation, CLI imports, YAML parsing, and
  notebook JSON parsing passed.
- 2026-08-12: Repo recovered from contaminated Qwen run (false STATE.md
  blocker + fabricated `run_dir`/`baseline_hashes.txt` evidence); backups
  under `/private/tmp/zindi-drought-qwen-recovery-20260812T171028Z/`.
- 2026-08-12: Full suite re-run clean: 42 passed, no plugin-autoload issue
  encountered (no such workaround exists anywhere in this repo — checked
  README, Makefile, pyproject.toml, setup.cfg, CI workflow, tests/; no
  conftest.py present).
- 2026-08-12: DATA-001 executed for real via `scripts/inspect_data.py
  --config configs/data.yaml --output docs/data_contract.md` (PYTHONPATH=src,
  no install). 3 files inspected, 1 REVIEW warning. Contract regenerated;
  status remains UNVERIFIED, human gate unsigned. `data/raw/` and
  `data/verification.yaml` confirmed unchanged.
