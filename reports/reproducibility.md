# Reproducibility record

Status: **template — final candidate not yet selected**

## Identity

| Item | Value |
|---|---|
| Run ID | `[TODO]` |
| Config | `[TODO]` |
| Git SHA / clean status | `[TODO]` |
| Raw-data manifest hash | `[TODO]` |
| Split ID/hash | `[TODO]` |
| Seed | `[TODO]` |
| Submission SHA-256 | `[TODO]` |

## Environment

- Operating system/architecture: `[TODO]`
- Python version: `[TODO]`
- Dependency lock/freeze artifact: `[TODO]`
- Hardware, memory, CPU/GPU: `[TODO]`
- Threads and environment variables: `[TODO]`
- Network required after data placement: `[yes/no and why]`

Only publicly available open-source packages may be used. Record exact versions
and confirm there is no paid/private service, AutoML, custom unpublished package,
or credential dependency.

## Clean reproduction procedure

Starting from a clean checkout with untouched official files under `data/raw/`:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pip install -e .
pytest -q
python scripts/reproduce_final.py \
  --config configs/SELECTED.yaml \
  --output submissions/reproduced_final.csv
```

Replace `SELECTED.yaml` only after candidate freeze. No manual notebook execution
or spreadsheet editing may be required.

## Expected outputs

| Artifact | Expected path | Hash/schema/metric |
|---|---|---|
| Resolved config | `[TODO]` | `[TODO]` |
| Fold assignments | `[TODO]` | `[TODO]` |
| OOF predictions | `[TODO]` | `[TODO]` |
| Test predictions | `[TODO]` | `[TODO]` |
| Run report | `[TODO]` | `[TODO]` |
| Submission | `submissions/reproduced_final.csv` | Exactly `ID,Target`; `[TODO hash]` |

## Determinism result

Run the final procedure at least twice when the backend permits. Report absolute
metric difference, prediction difference summary, and declared tolerance.
`[TODO]`

## Resource measurements

| Run | Wall time | Peak memory | Model size | Prediction throughput | Measurement method |
|---|---:|---:|---:|---:|---|
| `[TODO]` | `[TODO]` | `[TODO]` | `[TODO]` | `[TODO]` | `[TODO]` |

## Independent verification

- Verifier (not final builder): `[TODO]`
- Date/environment: `[TODO]`
- Tests passed: `[TODO]`
- Metric reproduced within tolerance: `[TODO]`
- Submission ID/hash match: `[TODO]`
- Leakage checklist passed: `[TODO]`
- Unresolved differences: `[TODO]`

## Human submission record

Local reproduction does not authorize upload. Record the human approver,
approval time, uploaded file hash, Zindi submission time, and private-selection
decision in `submissions/registry.csv`. `[TODO]`

