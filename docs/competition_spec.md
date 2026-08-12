# Competition specification

Status: **checked against the live Zindi information and data pages on
2026-08-12**. Re-check before final submission because Zindi may update rules.

## Authoritative links

- [Competition information and rules](https://zindi.world/competitions/one-step-ahead-of-drought-forecasting-global-water-storage-challenge)
- [Competition data page](https://zindi.world/competitions/one-step-ahead-of-drought-forecasting-global-water-storage-challenge/data)

The downloaded `Trustworthiness_Evaluation.pdf` and any signed-in competition
notices must also be reviewed. When sources conflict, stop and ask the human
owner to resolve the conflict; do not silently choose the convenient reading.

## Objective

Predict global Total Water Storage one step ahead. The index is relative to the
availability of GRACE TWS observations: target `t+1` is the time step after the
latest available GRACE observation, not necessarily the wall-clock month when a
forecast is run. TWS includes groundwater, soil moisture, surface water, and
snow.

The solution is expected to improve predictive accuracy and demonstrate
robustness across space and time.

## Published data description

| Item | Published value |
|---|---|
| Training rows | 2,154,021 |
| Test rows | 280,961 |
| Record key | Coordinates (latitude, longitude) and date |
| Current-storage input | `TWS_t` |
| Drought inputs | Described as `SPEI_01` through `SPEI_12` |
| Soil input | `SOIL_MOISTURE_t` |
| Target | TWS for `t+1` |

The data page also describes SPEI values at 1-, 3-, 6-, and 12-month scales.
The exact downloaded headers, not this prose, determine the actual schema.

The visible file list contains:

- `Train.csv` (described as training inputs and labels);
- `Test.csv`;
- `SampleSubmission.csv`;
- `StarterNotebook.ipynb`; and
- `Trustworthiness_Evaluation.pdf`.

The same page says target values are supplied in a separate CSV but does not
name a separate label file in the visible list. This is an unresolved source
ambiguity. `scripts/inspect_data.py` must determine whether `Target` is inside
`Train.csv`, provided through another joined download, or named differently.
Modeling may not guess.

## Evaluation

There are two phases:

| Component | Weight | Description |
|---|---:|---|
| Phase 1: leaderboard | 50% | RMSE on submitted TWS predictions |
| Phase 2: AI trustworthiness | 30% | Ethical guidance, transparency, and bias mitigation in the required report |
| Phase 2: innovation and practicality | 20% | Creative, adaptable, robust, practical real-world approach |

The top ten leaderboard solutions are subject to rubric review and must provide
model, code, and report. The stated response window after the request at
competition close is 72 hours.

RMSE is:

```text
sqrt(mean((Target - prediction) ** 2))
```

Lower is better.

## Submission contract

- Exactly two columns: `ID` and `Target`.
- Include every test entry exactly once.
- Row order does not matter, so alignment must use `ID`.
- Predictions must be raw finite numeric TWS values.
- Maximum five submissions per day and 200 overall.
- Before close, select two submissions for private-leaderboard judging; if none
  are selected, Zindi uses the two best public submissions.
- About 30% of the test set determines the public leaderboard and the remaining
  70% determines the private leaderboard.

Only a human may upload or select submissions. Repository tools stop after
creating and validating local files.

## Key rules affecting the solution

- Only publicly available open-source languages, tools, and packages.
- AutoML tools are not permitted.
- Team size is at most four.
- Challenge data is published under CC BY-SA 4.0.
- External data must be freely and operationally available; the rules state
  that operational data should be available within one month of acquisition.
- Additional Copernicus covariates are allowed only when available under the
  stated prediction-time assumptions, contain no direct or indirect future
  GRACE/TWS information, and are fully documented.
- Openly available pretrained models are permitted.
- Paid services and free trials requiring a credit card are not permitted.
- Seeds must be set and submitted code must reproduce the score.
- Custom packages in the submission notebook are not accepted.
- Code/information may not be shared privately outside a registered team.
- Data leakage or unusable solutions may be disqualified.

## Dates and prize snapshot

| Event | Date/value shown on 2026-08-12 |
|---|---|
| Start | 2026-07-09 |
| Close | 2026-09-13 |
| Private reveal | 2026-09-13 |
| Total prize | EUR 2,000 |

## Repository gates derived from the rules

1. Preserve raw downloads and hashes.
2. Resolve schema and timing in `docs/data_contract.md`.
3. Enforce `docs/leakage_policy.md` in code and independent review.
4. Freeze validation before model selection.
5. Record seeds, environment, runtime, and every experiment.
6. Build trustworthiness/practicality evidence continuously.
7. Require explicit human approval for external data and all submission actions.

