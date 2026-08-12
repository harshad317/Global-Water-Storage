# Experiment loop

Purpose: convert one uncertain idea into a small, reproducible body of evidence.

## Default budget

Override these values in the task before starting, never during a disappointing
run:

| Phase | Default wall time | Attempt limit | Expected output |
|---|---:|---:|---|
| Discovery | 20 minutes | 1 | One ranked hypothesis and risk note |
| Build/smoke test | 60 minutes | 2 | Code/config, tests, small evidence |
| Full bounded run | 2 hours | 1 | Immutable run artifacts |
| Triage/handoff | 15 minutes | 1 | Registry/state/next action |

Also declare compute, memory, network, financial, and external-call limits where
relevant. Reaching a limit is a normal terminal result, not permission to expand
scope silently.

## Preconditions

- Mission and contracts are readable.
- Durable state contains no conflicting active owner.
- The task has one changed factor, measurable acceptance/rejection conditions,
  and a named baseline.
- Input versions, evaluation protocol, seed, budget, and output directory are
  fixed.
- Required authority and external resources are already available.

If any precondition is false, record `blocked` and the smallest human decision
or discovery needed.

## Phase 1: discover

The discoverer reads existing runs and asks:

1. What is the largest current uncertainty or failure?
2. What single change could affect it?
3. What result would change our decision?
4. What safety, leakage, privacy, or validity risk could make the result false?
5. What is the cheapest discriminating test?

Output exactly one proposed task:

```text
Hypothesis:
Baseline:
Single changed factor:
Metric/evidence:
Minimum useful effect:
Rejection condition:
Risk/contract checks:
Budget:
Verifier:
```

Do not build during discovery. Duplicated or non-falsifiable ideas return to the
queue with a reason.

## Phase 2: build

The builder:

1. claims the task and creates a unique run ID;
2. makes the smallest implementation that tests the hypothesis;
3. runs cheap static/unit/synthetic checks before expensive work;
4. resolves and saves all inputs/configuration;
5. executes within the declared budget;
6. saves raw predictions/results, metrics, logs, versions, seed, resource use,
   and failure output; and
7. writes a factual result against the predeclared acceptance condition.

Do not change several feature/model/product factors in one run. Do not repair a
bad result by modifying the metric, holdout, seed, or threshold after viewing it.
Create a new hypothesis/run if a design change is justified.

## Phase 3: request independent verification

Mark the task `built`, freeze the evidence directory, and hand the verifier:

- original hypothesis and acceptance condition;
- exact diff/config/input versions;
- commands and environment;
- artifact hashes and registry row; and
- known weaknesses without arguing for acceptance.

The builder may answer factual questions but may not self-approve.

## Phase 4: update durable state

After the verifier verdict, the coordinator:

1. records the terminal run in the append-only registry;
2. updates the task status and evidence link;
3. records only durable choices in the decision log;
4. refreshes current best, blockers, budget, and exact next action in state;
5. updates report/rubric evidence if the claim is accepted; and
6. releases task ownership.

State is updated even for failures. A failed experiment that closes a branch of
the search is useful progress.

## Stop conditions

Stop immediately and preserve evidence when:

- an acceptance or rejection condition is reached;
- a time/compute/attempt/external-call limit is reached;
- inputs or contracts are ambiguous;
- results suggest leakage, corruption, privacy, or safety risk;
- reproduction diverges beyond tolerance;
- work needs credentials, purchase, policy change, or irreversible side effect;
- another worker owns the same task; or
- the next step is a human-only submission/release decision.

Never continue merely because the result is disappointing. Write the next
hypothesis and return control to the coordinator.

