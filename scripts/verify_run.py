#!/usr/bin/env python3
"""Independently verify a completed experiment run and persist the verdict."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Optional, Sequence

from drought_forecast.audit import audit_run, write_audit_report


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", required=True, help="Completed artifacts/runs/<run-id> directory")
    parser.add_argument(
        "--project-root",
        required=True,
        help=(
            "Trusted project checkout providing the canonical configs/data.yaml -- e.g. this "
            "repository's own root. Never point this at the run directory itself or any other "
            "location a run's own artifacts could influence (GATE-001 correction round 3)."
        ),
    )
    parser.add_argument("--output", help="Optional verification JSON path")
    parser.add_argument("--metric-tolerance", type=float, default=1e-12)
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    audit = audit_run(args.run_dir, args.project_root, metric_tolerance=args.metric_tolerance)
    output = write_audit_report(audit, Path(args.output) if args.output else None)
    payload = audit.as_dict()
    payload["report"] = str(output)
    print(json.dumps(payload, indent=2, sort_keys=True))
    return 0 if audit.passed else 1


if __name__ == "__main__":
    raise SystemExit(main())

