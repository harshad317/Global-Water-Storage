# Finalization loop

Purpose: turn one verified candidate into a reproducible package for a human
release, submission, publication, or deployment decision.

This loop does not grant authority for the external action itself.

## Entry criteria

- Candidate and fallback are independently verified.
- Critical contract/security/privacy/leakage findings are closed.
- The exact code, input versions, config, seed, and evaluation protocol are
  frozen.
- Reports distinguish measured facts, inferences, and limitations.
- A human owner is named for the final decision.

## Default budget

- Candidate freeze and manifest: 20 minutes.
- Clean reproduction: original end-to-end runtime plus 25% overhead, one retry
  only for a documented environmental failure.
- Report/evidence consistency pass: 60 minutes.
- Package preflight: 30 minutes.

Do not respond to a failed finalization by tuning the candidate. Return to the
experiment loop with a new run ID.

## Phase 1: freeze

Record:

- candidate/fallback run IDs;
- clean code revision and dependency versions;
- input, split, model, prediction, and package hashes;
- exact reproduction command and expected outputs;
- deterministic tolerance; and
- known limitations and expiry/retraining conditions.

No implementation or parameter changes after freeze. Any change creates a new
candidate and requires re-verification.

## Phase 2: reproduce from the declared starting point

Use a clean process/environment and only documented approved inputs. Run tests,
the full pipeline, metric recomputation, package generation, and schema/hash
checks. Capture wall time, peak resources, logs, and produced versions.

If the result diverges beyond tolerance, stop. Never hand-edit the output to
match the frozen candidate.

## Phase 3: evidence and report audit

For every material claim, identify an artifact or mark it as a limitation.
Cross-check tables, figures, registry rows, versions, hashes, and commands. Make
sure negative results, weak slices/users/regions, operational assumptions,
resource cost, and human oversight are visible.

## Phase 4: package preflight

Verify:

- exact required filenames/schema/format;
- complete and unique keys/records;
- finite/valid output values;
- no secrets, private raw data, caches, or unrelated artifacts;
- open and permitted dependencies/licenses;
- clean-start instructions and reasonable runtime;
- package hash matches the reviewed artifact; and
- fallback/recovery procedure is documented.

Create a candidate record with external-action fields blank.

## Phase 5: human-only gate

Present the human owner with:

```text
Candidate and fallback:
Expected benefit:
Validation/reproduction verdict:
Known limitations:
Resource/submission/release budget impact:
Exact file/package hash:
External action requested:
```

Only the human may provide credentials, approve or perform an upload,
submission, private-candidate selection, production deployment, publication,
purchase, or other consequential external action. An agent must not infer
approval from the existence of a validated candidate.

After the human acts, record their reported actor/time/result without claiming
to have observed more than the available evidence.

## Stop conditions

Stop finalization for any failed test, hash/schema mismatch, reproduction drift,
unresolved critical finding, secret/private-data risk, license/rule ambiguity,
budget conflict, or missing human owner. Return the smallest actionable blocker;
do not weaken a gate to meet a deadline.

