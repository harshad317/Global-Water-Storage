#!/usr/bin/env python3
"""Re-run a selected config and create a validated local submission candidate."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Optional, Sequence

import pandas as pd

from drought_forecast.config import resolve_from
from drought_forecast.experiment import (
    append_submission_registry,
    resolve_experiment_config,
    run_experiment,
)
from drought_forecast.reporting import write_reproducibility_report
from drought_forecast.submission import submission_sha256, write_submission


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, help="Selected immutable experiment YAML")
    parser.add_argument("--output", required=True, help="New reproduced candidate CSV")
    parser.add_argument(
        "--registry", default="submissions/registry.csv", help="Submission registry CSV"
    )
    parser.add_argument("--submission-id", help="Optional candidate registry identifier")
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    output = Path(args.output).resolve()
    if output.exists():
        raise FileExistsError("Refusing to overwrite reproduced candidate: %s" % output)
    resolved = resolve_experiment_config(args.config)
    result = run_experiment(args.config)
    paths = dict(resolved.data.get("paths", {}))
    if not paths.get("sample_submission"):
        raise ValueError("Data config does not define sample_submission")
    sample_path = resolve_from(resolved.data_path, paths["sample_submission"])
    sample = pd.read_csv(sample_path)
    predictions = pd.read_csv(result.test_predictions_path)
    written = write_submission(predictions, sample, output, prediction_column="prediction")
    file_hash = submission_sha256(written)
    submission_id = args.submission_id or ("reproduced-%s" % result.run_id)
    append_submission_registry(
        Path(args.registry).resolve(),
        {
            "submission_id": submission_id,
            "run_ids": result.run_id,
            "local_rmse": result.metrics.get("oof_rmse", ""),
            "file_hash": file_hash,
            "notes": "Clean reproduction candidate; not uploaded or human-approved",
        },
    )
    reproducibility_path = write_reproducibility_report(
        result.run_dir / "reproducibility.md",
        result.run_id,
        written,
        file_hash,
        result.metadata,
        {
            "Experiment completed": True,
            "Submission schema validated": True,
            "ID coverage validated": True,
            "Finite predictions validated": True,
            "Human upload approval": False,
        },
    )
    print(
        json.dumps(
            {
                "run_id": result.run_id,
                "submission_id": submission_id,
                "submission": str(written),
                "sha256": file_hash,
                "reproducibility_report": str(reproducibility_path),
                "uploaded": False,
            },
            indent=2,
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
