# Data contract

> **STATUS: UNVERIFIED — generated placeholder.** Real-data modeling is blocked
> until `scripts/inspect_data.py` replaces the measured sections and a human
> signs the verification block.

Generated/updated: 2026-08-12 (scaffold only)

## Inspection command

```bash
python scripts/inspect_data.py \
  --config configs/data.yaml \
  --output docs/data_contract.md
```

The inspector must read data without modifying `data/raw/` and record all
warnings rather than coercing an ambiguous schema.

## File inventory

| File | Present | Bytes | SHA-256 | Rows | Role |
|---|---:|---:|---|---:|---|
| `Train.csv` | Not inspected | — | — | Published: 2,154,021 | Training features and possibly target |
| `Test.csv` | Not inspected | — | — | Published: 280,961 | Test features |
| `SampleSubmission.csv` | Not inspected | — | — | — | Submission schema/ID set |
| `StarterNotebook.ipynb` | Not inspected | — | — | — | Official example |
| `Trustworthiness_Evaluation.pdf` | Not inspected | — | — | — | Phase-two rubric |
| Separate label CSV | Unknown | — | — | — | Data page says labels are separate |

## Expected fields — not yet assertions

| Logical field | Candidate name | Type | Available at prediction time? | Missing % | Leakage risk | Verified |
|---|---|---|---|---:|---|---:|
| Record key | `ID` | string | Yes | — | Join/cardinality | No |
| Date | Parsed from `ID` or column | monthly time | Yes | — | Parsing/order | No |
| Latitude | Parsed from `ID` or column | numeric | Yes | — | Low | No |
| Longitude | Parsed from `ID` or column | numeric | Yes | — | Low | No |
| Current TWS | `TWS_t` | numeric | Yes, per published description | — | Baseline feature | No |
| SPEI | `SPEI_*` | numeric | Expected at `t`; exact horizons unknown | — | Release-time semantics | No |
| Soil moisture | `SOIL_MOISTURE_t` | numeric | Yes, per published description | — | Release-time semantics | No |
| Next-step TWS | `Target` or separate label | numeric | Training only | — | Target; never a feature | No |

## Required measured checks

### Schema and integrity

- [ ] Exact columns and dtypes for every CSV.
- [ ] Row counts match or explain published counts.
- [ ] `ID` is non-null and unique within train, test, labels, and sample.
- [ ] Target placement/name and join cardinality are unambiguous.
- [ ] Sample columns are exactly `ID,Target`.
- [ ] Sample and test ID sets match exactly.
- [ ] Missing, infinite, constant, and duplicate-feature rates recorded.
- [ ] Exact duplicate rows and duplicate coordinate/date observations counted.

### Time and geography

- [ ] ID parsing round-trips without collision.
- [ ] Calendar/date range and cadence recorded.
- [ ] Latitude/longitude ranges and grid resolution recorded.
- [ ] Train/test date overlap and later-test dates measured.
- [ ] Train/test coordinate overlap and unseen coordinates measured.
- [ ] Counts by date and coarse spatial block recorded.
- [ ] Prediction horizon and each covariate's time semantics verified against
      official material.

### Distribution

- [ ] Target, `TWS_t`, soil moisture, and every SPEI variable summarized.
- [ ] Train/test shift reported globally, by month, and by latitude band.
- [ ] Persistence residual `Target - TWS_t` summarized.
- [ ] Suspiciously exact target proxies or correlations investigated.

## Geometry summary

| Question | Measured answer |
|---|---|
| Are test dates strictly later than train dates? | Unknown |
| Are test coordinates all seen in training? | Unknown |
| Does test combine future dates and new coordinates? | Unknown |
| Recommended primary split | Pending measurement |
| Recommended spatial stress split | Pending measurement |

## Warnings requiring human resolution

1. Target file/location ambiguity in the public data description.
2. Exact SPEI names and horizons are not yet verified.
3. The primary validation proxy cannot be finalized before geometry inspection.

## Human verification

Do not mark this block complete automatically.

- Reviewer: ____________________
- Review date: __________________
- Raw-data hash manifest: ____________________
- Target mapping confirmed: yes / no
- Prediction-time semantics confirmed: yes / no
- Primary split decision recorded as: ____________________
- Contract status changed to `VERIFIED`: yes / no
- Notes: ____________________

