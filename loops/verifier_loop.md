# Independent verifier loop

Purpose: try to falsify a built claim before it becomes project knowledge.

The verifier is not a second builder. Independence means a different agent or
person, a fresh reading of the mission/contracts, and a verdict based on saved
evidence rather than the builder's confidence.

## Default budget

- 15 minutes to inspect mission, task, diff, and provenance.
- 30 minutes for targeted tests and artifact recomputation.
- One clean reproduction attempt, bounded by the original run budget.
- At most one clarification round with the builder.

If a full reproduction cannot fit, verify the highest-risk component and return
`BLOCKED — full reproduction pending`; never silently call it passed.

## Inputs

- Original hypothesis, baseline, acceptance and rejection conditions.
- Contracts and decision log as they existed at run time.
- Code diff, resolved config, input/version hashes, seed, environment.
- Raw result artifacts and proposed registry entry.
- Builder's known-risk note.

Missing provenance is itself a finding.

## Verify in this order

### 1. Claim integrity

- Was the hypothesis written before the result?
- Did one factor change?
- Is the named metric appropriate and calculated on the intended rows?
- Was the acceptance threshold left unchanged?
- Are unfavorable outcomes/slices retained?

### 2. Contract and threat-model review

- Could unavailable, future, target, private, or cross-boundary information
  influence the result?
- Are train/evaluation, user/tenant, or other required boundaries isolated?
- Were joins/cardinalities and time/order semantics asserted?
- Do external inputs have authority, provenance, license, and timing evidence?
- Could credentials, private data, or destructive side effects be exposed?

### 3. Code and test review

- Inspect changed code and all paths that produce the claimed evidence.
- Run focused unit/static/synthetic tests.
- Add adversarial checks: perturb forbidden/future inputs, shuffle row order,
  duplicate/miss keys, and challenge empty/edge cases where applicable.
- Confirm failures are loud rather than coerced into plausible output.

### 4. Artifact recomputation

Begin with the executable integrity gate:

```bash
python scripts/verify_run.py --run-dir artifacts/runs/<run-id>
```

- Recompute the primary metric directly from raw saved predictions/results.
- Verify IDs/keys, row counts, hashes, configuration, versions, and resource
  measurement basis.
- Compare with baseline on identical examples.
- Inspect stability and predeclared slices, not only the aggregate.

### 5. Clean reproduction

Run the documented command from a clean process/environment with the same
approved inputs. Compare artifact schema, metric, and predictions within a
predeclared deterministic tolerance.

## Verdicts

- **PASS:** acceptance condition is supported; contracts and reproduction pass.
- **PASS WITH LIMITATION:** claim is narrower than proposed, and the precise
  limitation is safe and recorded.
- **BLOCK:** missing evidence, ambiguity, or fixable critical defect prevents a
  conclusion.
- **REJECT:** evidence does not satisfy the hypothesis or a fundamental contract
  was violated.

Output:

```text
Run/task ID:
Verdict:
Claim actually supported:
Commands/checks performed:
Recomputed result:
Contract findings:
Reproduction tolerance/result:
Required fixes or limitation:
Evidence paths:
Verifier identity/date:
```

Only the coordinator updates accepted state after this verdict. The verifier
must not upload, deploy, publish, purchase, delete, or submit anything while
checking it.

## Stop conditions

Stop and return `BLOCK` immediately for missing inputs, unresolvable provenance,
suspected leakage/corruption, unsafe side effects, or required credentials.
Stop and return `REJECT` when the result clearly misses its predeclared
condition. Do not spend the remaining budget searching for a friendlier metric.
