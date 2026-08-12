# Decision log

Record durable choices, not daily activity. Append new decisions; do not rewrite
history. If a decision changes, add a superseding row and preserve the old one.

| ID | Date | Status | Decision | Reason and consequences |
|---|---|---|---|---|
| D-001 | 2026-08-12 | Accepted | Optimize the complete 50/30/20 rubric, with primary OOF RMSE as the model-selection metric. | A leaderboard-only workflow neglects half of the final evaluation and encourages public-set overfitting. |
| D-002 | 2026-08-12 | Accepted | Use `TWS_t` persistence as the mandatory reference for every serious model. | It is cheap, interpretable, operational, and exposes whether added complexity predicts useful change. |
| D-003 | 2026-08-12 | Provisional | Use expanding-window time validation as the primary split and blocked geography as a stress test. | The task is one-step-ahead forecasting with dependent space/time observations. Finalize only after inspecting test geometry. |
| D-004 | 2026-08-12 | Accepted | Run experiments from immutable YAML configs and retain OOF/test predictions plus provenance. | This makes comparisons auditable and enables the 72-hour code/report review. |
| D-005 | 2026-08-12 | Accepted | Learn residuals (`Target - TWS_t`) in early trainable baselines. | Persistence becomes an explicit prior; the hypothesis still must beat direct persistence on frozen folds. |
| D-006 | 2026-08-12 | Accepted | Fit every learned preprocessing or aggregate inside a fold. | Global fitting can leak validation distribution or targets even when the final estimator sees only training rows. |
| D-007 | 2026-08-12 | Accepted | Require human approval for external data, Zindi uploads, and private-submission selection. | These actions affect eligibility, scarce submission budget, credentials, and final judging. |
| D-008 | 2026-08-12 | Accepted | Never use public leaderboard scores to learn ensemble weights or feature parameters. | The public board covers only about 30% of test data and is noisy, reusable holdout information. |
| D-009 | 2026-08-12 | Accepted | Keep reusable analysis in package code; use notebooks only as thin inspection/reporting clients. | One-command reproduction must not depend on manual cell state. |
| D-010 | 2026-08-12 | Pending verification | Treat target location, ID parsing, exact SPEI fields, and split geometry as unknown until data inspection. | The visible data description contains ambiguity; guessing would contaminate all downstream evidence. |
| D-011 | 2026-08-12 | Accepted | Require `scripts/verify_run.py` to pass before a run can be promoted. | The checker independently recomputes OOF RMSE and validates IDs, fold assignments, feature exclusion, split hash, provenance, and available source hashes. |
| D-012 | 2026-08-12 | Accepted | Enforce the reviewed data-contract hash in code before official experiments run. | Documentation alone cannot prevent an unattended loop from training on an unreviewed or changed schema; the human-controlled verification file closes that gap. |

## New-decision template

```md
| D-XXX | YYYY-MM-DD | Proposed/Accepted/Superseded | Decision | Evidence, alternatives, consequences, and the ID of any superseded decision. |
```
