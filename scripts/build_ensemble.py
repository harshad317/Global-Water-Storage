#!/usr/bin/env python3
"""Learn a frozen nonnegative blend from compatible OOF run artifacts."""

from __future__ import annotations

import argparse
import json
from typing import Optional, Sequence

from drought_forecast.ensemble import build_ensemble


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, help="Ensemble YAML path")
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    result = build_ensemble(args.config)
    print(
        json.dumps(
            {
                "ensemble_id": result.ensemble_id,
                "output_dir": str(result.output_dir),
                "oof_rmse": result.metrics.get("oof_rmse"),
                "accepted": result.metrics.get("accepted"),
                "weights": result.weights,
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
