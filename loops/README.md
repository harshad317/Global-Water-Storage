# Portable evidence-first loops

This directory defines a small orchestration protocol that can be reused in any
data, engineering, research, or competition project. It does not depend on a
particular agent vendor or task tracker.

The loop turns an open-ended goal into bounded, inspectable work:

```text
mission + durable state
  -> discover one high-value hypothesis
  -> build the smallest test
  -> independently verify evidence
  -> update state and decisions
  -> repeat or stop
```

## Required project interfaces

Adapt filenames if needed, but keep these roles:

| Interface | Purpose |
|---|---|
| Mission | Stable goal, success criteria, non-goals, authority boundaries |
| State | Current best, active ownership, blockers, budget, exact next action |
| Task queue | Ordered hypotheses with acceptance/rejection conditions |
| Decision log | Dated durable choices and superseding decisions |
| Contracts | Data, safety, validation, API, or product invariants |
| Run registry | Append-only index of successes and failures |
| Artifact directory | Immutable evidence for each run |

The state file is a cache, not a history. Registries and the decision log retain
history. Every handoff must be understandable without chat transcripts.

## Roles and separation

- **Discoverer:** investigates and proposes one bounded hypothesis.
- **Builder:** changes code/config and generates evidence.
- **Verifier:** independently tests the claim and checks contracts.
- **Coordinator:** owns the queue, resolves conflicts, and writes final state.
- **Human owner:** makes consequential policy, credential, release, deployment,
  purchase, or submission decisions.

The builder and verifier must be different for material candidates. An AI
reviewer reduces risk but never transfers responsibility away from the human.

## State transitions

```text
queued -> active -> built -> verifying -> verified -> accepted
                    |           |             |
                    v           v             v
                  failed      blocked       rejected
```

Only one owner may mark a task `active`. A terminal state includes evidence,
reason, and next action. Retrying creates a new run ID; it does not erase the
failed attempt.

## Global invariants

1. One loop answers one hypothesis.
2. Every loop has time/compute/attempt budgets before work starts.
3. Evidence is saved before conclusions are written.
4. Verification is independent for material outcomes.
5. Uncertainty at an authority or safety boundary fails closed.
6. External side effects require the authority stated in the mission.
7. Credentials never enter prompts, logs, state, or artifacts.
8. Submission, deployment, publication, payment, deletion, and irreversible
   actions remain human-only unless the mission explicitly grants narrower
   authority. This repository never grants automated submission authority.

## Loop files

- `experiment_loop.md`: discovery through evidence-producing build.
- `verifier_loop.md`: independent contract and reproducibility review.
- `finalization_loop.md`: candidate freeze, clean reproduction, packaging, and
  human release gate.

## Minimum handoff

Every loop ends with:

```text
Run/task ID:
Claim tested:
Changed factor:
Evidence paths:
Result versus acceptance condition:
Verifier/verdict:
Budget consumed:
Risks/blockers:
Durable files updated:
Exact next action:
```

If this cannot be filled in, the loop is not finished.

