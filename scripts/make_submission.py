#!/usr/bin/env python3
"""Create and register a local submission candidate; never upload it."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Optional, Sequence

import pandas as pd

from drought_forecast.experiment import append_submission_registry
from drought_forecast.submission import submission_sha256, write_submission


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--predictions", required=True, help="ID-keyed prediction CSV")
    parser.add_argument("--sample", required=True, help="Official SampleSubmission.csv")
    parser.add_argument("--output", required=True, help="New local candidate CSV")
    parser.add_argument("--run-id", required=True, help="Source run or ensemble ID")
    parser.add_argument("--submission-id", help="Registry ID; defaults to output filename stem")
    parser.add_argument("--local-rmse", type=float, help="Frozen local OOF RMSE")
    parser.add_argument("--prediction-column", help="Explicit prediction column if ambiguous")
    parser.add_argument(
        "--registry", default="submissions/registry.csv", help="Submission registry CSV"
    )
    return parser


def create_candidate(
    predictions_path: Path,
    sample_path: Path,
    output_path: Path,
    run_id: str,
    registry_path: Path,
    submission_id: Optional[str] = None,
    local_rmse: Optional[float] = None,
    prediction_column: Optional[str] = None,
) -> dict:
    if output_path.exists():
        raise FileExistsError("Refusing to overwrite submission candidate: %s" % output_path)
    predictions = pd.read_csv(predictions_path)
    sample = pd.read_csv(sample_path)
    written = write_submission(
        predictions,
        sample,
        output_path,
        prediction_column=prediction_column,
    )
    file_hash = submission_sha256(written)
    candidate_id = submission_id or output_path.stem
    append_submission_registry(
        registry_path,
        {
            "submission_id": candidate_id,
            "run_ids": run_id,
            "local_rmse": "" if local_rmse is None else local_rmse,
            "file_hash": file_hash,
            "notes": "Local candidate only; not uploaded or human-approved",
        },
    )
    return {
        "submission_id": candidate_id,
        "path": str(written),
        "sha256": file_hash,
        "run_ids": run_id,
        "uploaded": False,
        "human_approved": False,
    }


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    result = create_candidate(
        predictions_path=Path(args.predictions).resolve(),
        sample_path=Path(args.sample).resolve(),
        output_path=Path(args.output).resolve(),
        run_id=args.run_id,
        registry_path=Path(args.registry).resolve(),
        submission_id=args.submission_id,
        local_rmse=args.local_rmse,
        prediction_column=args.prediction_column,
    )
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
