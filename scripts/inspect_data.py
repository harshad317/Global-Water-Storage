#!/usr/bin/env python3
"""Inspect immutable competition CSVs and write the data-contract gate."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Optional, Sequence

from drought_forecast.config import load_yaml, resolve_from
from drought_forecast.data import inspect_competition_data


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, help="Path to configs/data.yaml")
    parser.add_argument("--output", help="Override the configured Markdown output path")
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    config_path = Path(args.config).resolve()
    config = load_yaml(config_path)
    paths = dict(config.get("paths", {}))
    schema = dict(config.get("schema", {}))
    required = ("train", "test", "sample_submission")
    missing = [key for key in required if not paths.get(key)]
    if missing:
        raise ValueError("Data config is missing paths: %s" % missing)
    output = (
        Path(args.output).resolve()
        if args.output
        else resolve_from(config_path, paths.get("data_contract", "../docs/data_contract.md"))
    )
    contract = inspect_competition_data(
        train_path=resolve_from(config_path, paths["train"]),
        test_path=resolve_from(config_path, paths["test"]),
        sample_submission_path=resolve_from(config_path, paths["sample_submission"]),
        output_path=output,
        id_column=str(schema.get("id_column", "ID")),
        target_column=str(schema.get("target_column", "Target")),
        labels_path=(
            resolve_from(config_path, paths["labels"]) if paths.get("labels") else None
        ),
        starter_notebook_path=(
            resolve_from(config_path, paths["starter_notebook"])
            if paths.get("starter_notebook")
            else None
        ),
        trustworthiness_document_path=(
            resolve_from(config_path, paths["trustworthiness_document"])
            if paths.get("trustworthiness_document")
            else None
        ),
        expected_test_only_columns=[
            str(column) for column in schema.get("expected_test_only_columns", [])
        ],
    )
    print("Wrote data contract: %s" % output)
    total_files = len(contract.files) + len(contract.supplementary_files)
    print("Files inspected: %d; review warnings: %d" % (total_files, len(contract.warnings)))
    for warning in contract.warnings:
        print("REVIEW: %s" % warning)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
