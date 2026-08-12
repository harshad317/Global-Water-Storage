# Submission registry and human gate

This directory may contain locally generated `ID,Target` candidates. Candidate
CSVs are ignored by Git; `registry.csv` stores provenance and human decisions.

## Lifecycle

1. A verified run produces test predictions.
2. `make_submission.py` joins predictions to the official sample by `ID` and
   validates exact columns, complete ID coverage, uniqueness, row count, numeric
   type, and finite values.
3. The tool writes a local candidate, computes its SHA-256, and appends a
   registry row with blank upload/approval fields.
4. A human reviews local evidence and records `human_approved_at` and
   `human_approved_by` if they choose to spend submission budget.
5. The human—not an agent—uploads through Zindi, then records `submitted_at` and
   the resulting `public_rmse`.
6. The human records private selection in `selected_for_private`.

An agent must never populate human approval fields, authenticate to Zindi,
upload a candidate, or select private-leaderboard entries.

## Field rules

- `submission_id` is unique and immutable.
- `run_ids` is a semicolon-separated list for ensembles.
- `local_rmse` comes from frozen OOF evidence, not the training score.
- `public_rmse` and `submitted_at` remain blank until the human reports them.
- `file_hash` identifies the exact local file reviewed/uploaded.
- `selected_for_private` is blank, `yes`, or `no`; only a human changes it.
- `human_approved_at/by` are blank for unapproved candidates.
- `notes` records validation result, report status, and relevant warnings.

Submission limits are five per day and 200 total. Those are ceilings, not an
experiment budget. Never delete rows to make the counters look smaller.

