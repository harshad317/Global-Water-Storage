"""ID-safe submission construction and validation (no uploading)."""

from __future__ import annotations

from pathlib import Path
from typing import Optional, Union

import numpy as np
import pandas as pd

from .data import PathLike, sha256_file
from .schema import ID_COLUMN, TARGET_COLUMN


class SubmissionValidationError(ValueError):
    """Raised before any malformed submission can be written."""


def _canonical_ids(values: pd.Series, source: str) -> pd.Series:
    if values.isna().any():
        raise SubmissionValidationError(f"{source} contains missing IDs")
    canonical = values.astype(str)
    if canonical.duplicated().any():
        examples = canonical[canonical.duplicated(keep=False)].head(5).tolist()
        raise SubmissionValidationError(
            f"{source} contains duplicate IDs, for example {examples}"
        )
    return canonical


def _prediction_table(
    predictions: Union[pd.DataFrame, pd.Series],
    id_column: str,
    target_column: str,
    prediction_column: Optional[str],
) -> pd.DataFrame:
    if isinstance(predictions, pd.Series):
        if isinstance(predictions.index, pd.RangeIndex):
            raise SubmissionValidationError(
                "A prediction Series must be indexed by IDs; positional predictions are unsafe"
            )
        table = pd.DataFrame(
            {id_column: predictions.index.to_numpy(), "__prediction": predictions.to_numpy()}
        )
        return table
    if not isinstance(predictions, pd.DataFrame):
        raise TypeError("predictions must be a DataFrame or an ID-indexed Series")
    if id_column not in predictions.columns:
        raise SubmissionValidationError(
            f"Predictions must include {id_column!r}; implicit row order is forbidden"
        )

    if prediction_column is not None:
        candidates = [prediction_column] if prediction_column in predictions.columns else []
    else:
        preferred = [target_column, "prediction", "Prediction", "pred", "y_pred"]
        candidates = [column for column in preferred if column in predictions.columns]
    candidates = list(dict.fromkeys(candidates))
    if len(candidates) != 1:
        raise SubmissionValidationError(
            "Could not resolve exactly one prediction column; pass prediction_column explicitly"
        )
    return predictions[[id_column, candidates[0]]].rename(columns={candidates[0]: "__prediction"})


def validate_submission(
    submission: pd.DataFrame,
    sample_submission: pd.DataFrame,
    id_column: str = ID_COLUMN,
    target_column: str = TARGET_COLUMN,
) -> pd.DataFrame:
    """Validate exact columns, ID coverage, uniqueness, order, and finite predictions."""

    expected_columns = [id_column, target_column]
    if list(sample_submission.columns) != expected_columns:
        raise SubmissionValidationError(
            f"Sample submission columns must be exactly {expected_columns} in that order"
        )
    if list(submission.columns) != expected_columns:
        raise SubmissionValidationError(
            f"Submission columns must be exactly {expected_columns} in that order"
        )
    if len(submission) != len(sample_submission):
        raise SubmissionValidationError(
            f"Submission has {len(submission)} rows; expected {len(sample_submission)}"
        )

    sample_ids = _canonical_ids(sample_submission[id_column], "sample submission")
    submission_ids = _canonical_ids(submission[id_column], "submission")
    sample_set = set(sample_ids)
    submission_set = set(submission_ids)
    if sample_set != submission_set:
        missing = sorted(sample_set - submission_set)[:5]
        extra = sorted(submission_set - sample_set)[:5]
        raise SubmissionValidationError(
            f"Submission ID set differs from sample; missing={missing}, extra={extra}"
        )
    if submission_ids.tolist() != sample_ids.tolist():
        raise SubmissionValidationError(
            "Submission rows must follow sample-submission order after ID alignment"
        )

    numeric = pd.to_numeric(submission[target_column], errors="coerce").to_numpy(dtype=float)
    if not np.isfinite(numeric).all():
        raise SubmissionValidationError("Target predictions must all be finite numeric values")
    validated = submission.copy()
    validated[target_column] = numeric
    return validated


def build_submission(
    predictions: Union[pd.DataFrame, pd.Series],
    sample_submission: pd.DataFrame,
    id_column: str = ID_COLUMN,
    target_column: str = TARGET_COLUMN,
    prediction_column: Optional[str] = None,
) -> pd.DataFrame:
    """Join predictions to the official sample by ID and return sample-ordered output."""

    if id_column not in sample_submission.columns:
        raise SubmissionValidationError(f"Sample submission is missing {id_column!r}")
    sample_ids = _canonical_ids(sample_submission[id_column], "sample submission")
    table = _prediction_table(predictions, id_column, target_column, prediction_column)
    prediction_ids = _canonical_ids(table[id_column], "predictions")
    sample_set = set(sample_ids)
    prediction_set = set(prediction_ids)
    if sample_set != prediction_set:
        missing = sorted(sample_set - prediction_set)[:5]
        extra = sorted(prediction_set - sample_set)[:5]
        raise SubmissionValidationError(
            f"Prediction ID set differs from sample; missing={missing}, extra={extra}"
        )

    values = pd.to_numeric(table["__prediction"], errors="coerce").to_numpy(dtype=float)
    if not np.isfinite(values).all():
        raise SubmissionValidationError("Predictions must all be finite numeric values")
    value_by_id = dict(zip(prediction_ids.tolist(), values.tolist()))
    submission = pd.DataFrame(
        {
            id_column: sample_submission[id_column].to_numpy(copy=True),
            target_column: [value_by_id[value] for value in sample_ids],
        }
    )
    return validate_submission(
        submission,
        sample_submission,
        id_column=id_column,
        target_column=target_column,
    )


def write_submission(
    predictions: Union[pd.DataFrame, pd.Series],
    sample_submission: pd.DataFrame,
    output_path: PathLike,
    id_column: str = ID_COLUMN,
    target_column: str = TARGET_COLUMN,
    prediction_column: Optional[str] = None,
) -> Path:
    """Build, revalidate, and atomically write a CSV; return its resolved path."""

    submission = build_submission(
        predictions,
        sample_submission,
        id_column=id_column,
        target_column=target_column,
        prediction_column=prediction_column,
    )
    destination = Path(output_path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix(destination.suffix + ".tmp")
    submission.to_csv(temporary, index=False)
    temporary.replace(destination)
    return destination.resolve()


def validate_submission_file(
    submission_path: PathLike,
    sample_submission_path: PathLike,
    id_column: str = ID_COLUMN,
    target_column: str = TARGET_COLUMN,
) -> pd.DataFrame:
    """Load and validate a previously written submission file."""

    submission = pd.read_csv(submission_path)
    sample = pd.read_csv(sample_submission_path)
    return validate_submission(submission, sample, id_column=id_column, target_column=target_column)


def submission_sha256(path: PathLike) -> str:
    """Return the immutable file identifier recorded in the submission registry."""

    return sha256_file(path)


make_submission = build_submission
