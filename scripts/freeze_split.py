#!/usr/bin/env python3
"""Freeze or verify the primary validation split as a durable artifact."""

from __future__ import annotations

import argparse
import json
from typing import Optional, Sequence

from drought_forecast.config import load_yaml
from drought_forecast.split_freeze import (
    SplitFreezeError,
    freeze_primary_split,
    verify_frozen_split,
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="mode", required=True)

    freeze_parser = subparsers.add_parser(
        "freeze", help="Compute and persist a frozen split artifact"
    )
    freeze_parser.add_argument("--train", required=True, help="Path to the immutable Train.csv")
    freeze_parser.add_argument(
        "--split-config",
        required=True,
        help="Path to the split YAML (e.g. configs/split_primary.yaml)",
    )
    freeze_parser.add_argument(
        "--output",
        required=True,
        help="Directory to write manifest.yaml/validation_assignments.csv into",
    )
    freeze_parser.add_argument(
        "--project-root",
        default=".",
        help="Project root used only to record human-readable relative paths in the manifest",
    )
    freeze_parser.add_argument(
        "--force",
        action="store_true",
        help="Overwrite an existing frozen artifact at --output (refused by default)",
    )

    verify_parser = subparsers.add_parser(
        "verify", help="Verify a frozen split artifact is trustworthy"
    )
    verify_parser.add_argument(
        "--train", required=True, help="Path to the immutable Train.csv to verify against"
    )
    verify_parser.add_argument(
        "--split-config", required=True, help="Path to the split YAML the run would use"
    )
    verify_parser.add_argument(
        "--frozen-dir",
        required=True,
        help="Directory containing manifest.yaml/validation_assignments.csv",
    )

    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_parser().parse_args(argv)

    if args.mode == "freeze":
        manifest = freeze_primary_split(
            train_path=args.train,
            split_config_path=args.split_config,
            output_dir=args.output,
            force=args.force,
            project_root=args.project_root,
        )
        print(json.dumps(manifest.as_dict(), indent=2, sort_keys=False))
        print(f"Froze split {manifest.geometry.split_id!r} into {args.output}")
        return 0

    split_config = load_yaml(args.split_config)
    try:
        manifest = verify_frozen_split(
            args.frozen_dir,
            train_path=args.train,
            split_config=split_config,
        )
    except SplitFreezeError as exc:
        print(f"FROZEN SPLIT VERIFICATION FAILED: {exc}")
        return 1
    print(json.dumps(manifest.as_dict(), indent=2, sort_keys=False))
    print(f"Frozen split {manifest.geometry.split_id!r} verified clean.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
