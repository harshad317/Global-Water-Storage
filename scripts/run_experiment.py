#!/usr/bin/env python3
"""Run one immutable YAML experiment and print its artifact locations."""

from __future__ import annotations

import argparse
import json
from typing import Optional, Sequence

from drought_forecast.experiment import run_experiment


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, help="Experiment YAML path")
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    result = run_experiment(args.config)
    print(
        json.dumps(
            {
                "run_id": result.run_id,
                "run_dir": str(result.run_dir),
                "oof_rmse": result.metrics.get("oof_rmse"),
                "persistence_rmse": result.metrics.get("persistence_rmse"),
                "test_predictions": str(result.test_predictions_path),
                "report": str(result.report_path),
            },
            indent=2,
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
