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
| Official data inspection | Human owner | Not started | Blocked on downloads |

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

1. Raw competition files are not present, so exact columns and target placement
   are unverified.
2. The public data description says labels are separate while the visible file
   list does not name a separate label file; inspect the download rather than
   guessing.
3. The exact test time/geography relationship is unknown; the primary split is
   provisional until geometry is measured.
4. The trustworthiness PDF has not yet been extracted into a criterion-level
   evidence checklist.

## Next action

Place the five official downloads in `data/raw/`, then run:

```bash
python scripts/inspect_data.py \
  --config configs/data.yaml \
  --output docs/data_contract.md
```

Review every warning, resolve target/ID/time/coordinate mappings, and record
human sign-off in the generated contract before running persistence.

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
