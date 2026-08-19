# Data contract

**STATUS: UNVERIFIED — MODELLING GATE CLOSED**

> Generated from the immutable source CSVs. Review all warnings before modelling.

## Source files

| File | Rows | Bytes | SHA-256 | Duplicate ID rows |
|---|---:|---:|---|---:|
| Train.csv | 2154021 | 289126551 | `97ff1912b35871574a01900c24a792a9a418653e87f01dccc1788c6838d94b1f` | 0 |
| Test.csv | 280961 | 34365988 | `314da7996fa947b30797d82ea8d0ea34240fe52683ecf102a21c37f00f61c196` | 0 |
| SampleSubmission.csv | 280961 | 6105524 | `77881bc7257791d583c5a1f496a5639864d490a0237515338fc5305ec943db22` | 0 |
| StarterNotebook.ipynb | — | 1236676 | `a9adf72aa1b75c41c72357f1e5bbe2e1b2c90d787d0c9c9fbce7a46bfb3874b4` | — |
| Trustworthiness_Evaluation.pdf | — | 139715 | `2bd35b41f3be73b6117ed32b0b7ebcd33d2068058317d929dae98d2695780088` | — |

## Example ID values

For human format confirmation only -- not an assertion of any convention.

- **Train:** `20020501_-55.5_-68.5`, `20020501_-55.5_-67.5`, `20020501_-54.5_-71.5`, `20020501_-54.5_-70.5`, `20020501_-54.5_-69.5`
- **Test:** `20150901_-55.5_-68.5`, `20150901_-55.5_-67.5`, `20150901_-54.5_-71.5`, `20150901_-54.5_-70.5`, `20150901_-54.5_-69.5`
- **Sample submission:** `20150901_-55.5_-68.5`, `20150901_-55.5_-67.5`, `20150901_-54.5_-71.5`, `20150901_-54.5_-70.5`, `20150901_-54.5_-69.5`

## Train schema

| Column | dtype | Missing | Missing % | Infinite | Role |
|---|---|---:|---:|---:|---|
| sample_id | `object` | 0 | 0.0000% | 0 | Input/ID |
| time | `object` | 0 | 0.0000% | 0 | Input/ID |
| lat | `float64` | 0 | 0.0000% | 0 | Input/ID |
| lon | `float64` | 0 | 0.0000% | 0 | Input/ID |
| TWS_t | `float64` | 0 | 0.0000% | 0 | Input/ID |
| SPEI_01_t | `float64` | 0 | 0.0000% | 0 | Input/ID |
| SPEI_03_t | `float64` | 0 | 0.0000% | 0 | Input/ID |
| SPEI_06_t | `float64` | 0 | 0.0000% | 0 | Input/ID |
| SPEI_12_t | `float64` | 0 | 0.0000% | 0 | Input/ID |
| SOIL_MOISTURE_t | `float64` | 0 | 0.0000% | 0 | Input/ID |
| month_sin | `float64` | 0 | 0.0000% | 0 | Input/ID |
| month_cos | `float64` | 0 | 0.0000% | 0 | Input/ID |
| target | `float64` | 0 | 0.0000% | 0 | Target (training only) |

## Test schema

| Column | dtype | Missing | Missing % | Infinite | Role |
|---|---|---:|---:|---:|---|
| ID | `object` | 0 | 0.0000% | 0 | Input/ID |
| time | `object` | 0 | 0.0000% | 0 | Input/ID |
| lat | `float64` | 0 | 0.0000% | 0 | Input/ID |
| lon | `float64` | 0 | 0.0000% | 0 | Input/ID |
| TWS_t | `float64` | 186913 | 66.5263% | 0 | Input/ID |
| SPEI_01_t | `float64` | 0 | 0.0000% | 0 | Input/ID |
| SPEI_03_t | `float64` | 0 | 0.0000% | 0 | Input/ID |
| SPEI_06_t | `float64` | 0 | 0.0000% | 0 | Input/ID |
| SPEI_12_t | `float64` | 0 | 0.0000% | 0 | Input/ID |
| SOIL_MOISTURE_t | `float64` | 0 | 0.0000% | 0 | Input/ID |
| month_sin | `float64` | 0 | 0.0000% | 0 | Input/ID |
| month_cos | `float64` | 0 | 0.0000% | 0 | Input/ID |
| TWS_t_masked | `bool` | 0 | 0.0000% | 0 | Test-only metadata (declared safe, excluded from features) |

## Sample submission schema

| Column | dtype | Missing | Missing % | Infinite | Role |
|---|---|---:|---:|---:|---|
| ID | `object` | 0 | 0.0000% | 0 | Input/ID |
| Target | `int64` | 0 | 0.0000% | 0 | Target placeholder (output format only, not a real label) |

## Spatiotemporal coverage

| Dataset | First time | Last time | Latitude | Longitude | Unique cells |
|---|---|---|---|---|---:|
| Train | 2002-05-01 | 2015-08-01 | -55.5 to 83.5 | -179.5 to 179.5 | 15715 |
| Test | 2015-09-01 | 2018-12-01 | -55.5 to 83.5 | -179.5 to 179.5 | 15715 |

## Notes

- Train: id role -> `sample_id`, target role -> `target`
- Train: ID-encoded date/lat/lon exactly agree with the explicit columns for all 2154021 row(s) -- informational only.
- Test: id role -> `ID`
- Test: `TWS_t_masked` exactly matches `TWS_t` missingness for all 280961 row(s) -- informational only; this does not by itself decide whether the column is safe to use as a feature.
- Test: ID-encoded date/lat/lon exactly agree with the explicit columns for all 280961 row(s) -- informational only.
- Test: `TWS_t_masked` declared test-only metadata per configs/data.yaml (schema.expected_test_only_columns); excluded from every inferred feature matrix regardless of the missingness check above.
- Sample submission: id role -> `ID`, target role -> `Target`
- Test.csv and SampleSubmission.csv rows are already in the same ID order (not required, but noted).

## Modelling gate

- No structural warnings detected. Human leakage review is still required.

The target and all target-derived values are training-only. Preprocessing must be fitted inside each fold, and predictions must be joined to the sample submission by ID.

## Human verification gate

Generation of this file does not verify the data contract. A human must inspect the downloaded files and explicitly record the decision below before modelling.

- [ ] Confirm the exact target source and one-step-ahead meaning.
- [ ] Confirm every feature was available at prediction time.
- [ ] Confirm train/test temporal and spatial geometry.
- [ ] Confirm ID column naming and literal string format are consistent across files (see Example ID values above).
- [ ] Confirm any `*_masked`-style flag column's semantics and its base column's availability at prediction time.
- [ ] Resolve every **REVIEW** warning above.
- [ ] Update `docs/leakage_policy.md` with the verified column contract.

**Human reviewer:** _not signed_  
**Review date:** _not signed_  
**Decision:** UNVERIFIED — MODELLING GATE CLOSED
