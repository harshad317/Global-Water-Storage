# Hypothesis queue

The coordinator takes the highest-priority unblocked row. A task tests one
hypothesis, has a compute limit, and ends with a measured acceptance decision.
Do not erase rejected hypotheses; change their status and link the run.

Status vocabulary: `blocked`, `queued`, `active`, `verify`, `accepted`,
`rejected`, `superseded`.

| ID | Priority | Hypothesis or deliverable | Acceptance condition | Budget | Status | Run/evidence |
|---|---|---|---|---:|---|---|
| DATA-001 | P0 | The official files can be mapped to a stable schema without guessing. | Hashes, row counts, exact fields, target location, ID uniqueness, train/test geometry, and warnings are in a human-verified data contract. | 20 min | verify | `docs/data_contract.md` (regenerated 2026-08-12 via `scripts/inspect_data.py`; 1 REVIEW warning; human sign-off pending) |
| VAL-001 | P0 | A time-aware split can simulate the hidden test more faithfully than random folds. | Test geometry is measured; a primary strategy is documented, frozen by ID, and chronology tests pass. | 30 min | blocked | DATA-001 |
| BASE-001 | P0 | Persistence is a strong, reproducible reference forecast. | OOF `prediction = TWS_t` exists for every primary validation row with global and slice RMSE plus provenance. | 10 min | blocked | VAL-001 |
| BASE-002 | P0 | Learning `Target - TWS_t` with Ridge improves on persistence. | Primary OOF RMSE improves; spatial/extreme slices show no material regression; all tests pass. | 30 min | blocked | BASE-001 |
| BASE-003 | P0 | Nonlinear residual boosting improves on Ridge without unacceptable cost. | Repeated/frozen OOF gain exceeds noise threshold; stress metrics and resource use are documented. | 60 min | blocked | BASE-002 |
| TRUST-001 | P0 | Criterion-level evidence can be generated during experiments. | Trustworthiness PDF is reviewed and every criterion maps to an owner, metric, figure, table, or limitation. | 45 min | blocked | Needs PDF |
| FEAT-001 | P1 | Cyclical seasonality improves residual forecasts. | Predeclared ablation improves at least three time folds and overall OOF RMSE. | 30 min | blocked | BASE-002 |
| FEAT-002 | P1 | SPEI short/long contrasts capture drought transitions. | Leakage-safe ablation improves drought/extreme slices and does not materially harm global RMSE. | 45 min | blocked | DATA-001, BASE-002 |
| FEAT-003 | P1 | Spherical coordinate encodings improve geographic generalization. | Spatial stress RMSE improves on identical held-out blocks and rows. | 45 min | blocked | VAL-001, BASE-002 |
| ROBUST-001 | P1 | Errors are stable enough across seasons and latitude bands for practical use. | Slice dashboard reports counts, RMSE, bias, and uncertainty; weak regions are named in the model card. | 30 min | blocked | First accepted model |
| ENS-001 | P1 | Diverse accepted models provide complementary OOF errors. | ID-aligned nonnegative OOF blend beats every member by a predeclared margin; weights are frozen before leaderboard use. | 45 min | blocked | At least 2 accepted runs |
| REPRO-001 | P1 | The candidate can be rebuilt from untouched raw files. | Clean-environment one-command reproduction creates a byte/schema-valid candidate with documented runtime and versions. | 90 min | blocked | Accepted candidate |
| EXT-001 | P2 | A specific operational Copernicus variable adds unique timely signal. | Source is human-approved; latency and provenance are proven; ablation improves frozen CV and stress tests. | 3 h | blocked | Named source required |
| SUB-001 | P0 | The selected candidate is safe to upload. | Tests, hashes, provenance, local metrics, report evidence, and explicit human approval are complete. | 20 min | blocked | REPRO-001 |
| DEMO-001 | P1 | The final solution can be explained clearly in three minutes. | Rehearsal covers problem, model, leakage defense, robustness, practicality, and one honest limitation. | 30 min | blocked | Final candidate |

## Experiment admission checklist

Before changing a task to `active`, write down:

- the exact config and frozen split;
- the single changed factor;
- expected direction and minimum useful gain;
- leakage risk;
- compute/time limit;
- acceptance and rejection conditions; and
- verifier identity.

