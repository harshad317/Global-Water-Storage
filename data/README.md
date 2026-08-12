# Data boundary

Competition downloads are private working inputs. They are never committed,
modified in place, or silently replaced.

## Directory contract

```text
data/
├── raw/                 # Untouched official downloads; read-only to all code
├── interim/             # Rebuildable inspection/join/cache outputs
├── processed/           # Rebuildable model-ready outputs
├── external_sources.yaml
├── verification.yaml    # Human-controlled contract approval and hash
└── README.md
```

Expected official files after joining the competition:

```text
data/raw/Train.csv
data/raw/Test.csv
data/raw/SampleSubmission.csv
data/raw/StarterNotebook.ipynb
data/raw/Trustworthiness_Evaluation.pdf
```

The public page is ambiguous about a separate target CSV. If another official
file appears after joining, preserve it in `raw/`, record it during inspection,
and resolve the mapping in `docs/data_contract.md`. Never rename or merge raw
files to make an assumption look true.

## First-use procedure

1. Download through your authorized Zindi account.
2. Place the files in `data/raw/` without editing or opening/saving them through
   spreadsheet software.
3. Make a backup outside the repository if desired.
4. Run the inspector:

   ```bash
   python scripts/inspect_data.py \
     --config configs/data.yaml \
     --output docs/data_contract.md
   ```

5. Review file hashes, schema, target location, ID uniqueness, temporal/spatial
   geometry, and every warning.
6. After human review, record the reviewer, date, `verified` status, and exact
   contract SHA-256 in `verification.yaml`. Experiments remain blocked until
   these fields match the current contract.

Every experiment records raw hashes. If a hash changes, treat it as a new data
version and investigate before running models.

## Immutability and privacy

- Code opens `raw/` read-only and never writes beneath it.
- Generated data goes to `interim/`, `processed/`, or `artifacts/`.
- All three data subdirectories are ignored by Git except `.gitkeep` files.
- Do not paste challenge rows, signed URLs, cookies, or credentials into issues,
  logs, prompts, notebooks, reports, or commits.
- Do not share challenge data or private code outside the registered team.

## External data

External data is denied by default. A human must approve a fully documented
entry in `external_sources.yaml` before download, feature engineering, or model
use. The approval requires an open license, public reproducible access,
operational release latency, prediction-time availability, deterministic
retrieval, hashes, join behavior, and a leakage audit.

Deleting `interim/` and `processed/` must not destroy unique information: both
must be reproducible from approved immutable sources and versioned code.
