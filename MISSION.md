# Mission

Build a reproducible, leakage-resistant system that predicts global Total Water
Storage (TWS) one time step ahead and produces the evidence needed to defend the
solution under the competition's full evaluation rubric.

## The finish line

The project is complete only when all of the following are true:

1. A valid `ID,Target` submission can be reproduced from the untouched raw
   competition files with one documented command.
2. The selected model beats the `TWS(t+1) = TWS_t` persistence baseline on the
   frozen primary validation and does not fail the spatial stress test.
3. Every feature is demonstrably available at the simulated prediction time.
4. Every reported score is traceable to a config, Git revision, data hash,
   frozen split, seed, and saved prediction artifact.
5. Trustworthiness, bias, robustness, efficiency, limitations, and operational
   practicality are supported by measured evidence rather than claims.
6. A human has reviewed the final artifacts and explicitly approved any Zindi
   upload and private-leaderboard selection.

## Score the whole competition

| Component | Weight | Repository evidence |
|---|---:|---|
| Leaderboard RMSE | 50% | Frozen validation, persistence comparison, OOF predictions, final submission |
| AI trustworthiness | 30% | Leakage audit, slice metrics, model card, provenance, limitations |
| Innovation and practicality | 20% | Ablations, robustness tests, runtime/resource measures, operational plan |

The north-star metric is primary out-of-fold RMSE. Public leaderboard movement
is secondary evidence because it covers only about 30% of the test set.

## Operating principles

- Raw data is immutable.
- Prediction-time availability outranks model accuracy.
- Validation design is frozen before serious model selection.
- Persistence is the reference forecast; improvement must be measured.
- One experiment answers one written hypothesis.
- Reusable logic belongs in `src/`; notebooks are for inspection and narrative.
- Failed experiments are recorded because they prevent repeated dead ends.
- Reports are updated while evidence is produced, not assembled from memory at
  the end.
- Agents may prepare and verify a submission file, but only a human may upload
  it or select private-leaderboard entries.

## Non-goals

- Optimizing only for the public leaderboard.
- Random K-fold as the primary validation without a documented exception.
- AutoML, paid/private services, or packages unavailable to all competitors.
- Undocumented external data or any variable unavailable within the official
  prediction-time assumptions.
- Target-derived, future-derived, or cross-fold features.
- An opaque ensemble whose value cannot be shown with OOF evidence.
- Automatic Zindi submission, credential handling, or consumption of the
  submission budget.

## Durable loop

```text
Read MISSION + STATE + DECISIONS
  -> take the highest-priority unblocked hypothesis from TASKS
  -> run one immutable configuration in an isolated worktree
  -> save predictions, metrics, provenance, and resource measurements
  -> obtain an independent leakage/reproducibility review
  -> update registries, rubric evidence, STATE, and DECISIONS
  -> choose the next highest-value hypothesis
```

Stop the loop when a policy choice, schema ambiguity, external-data approval,
or submission decision needs human judgment. Uncertainty is a reason to
escalate, never a reason to guess.

