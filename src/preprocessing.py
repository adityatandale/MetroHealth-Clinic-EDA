"""Reusable preprocessing utilities for MetroHealth appointment data."""

from __future__ import annotations

from pathlib import Path
from typing import Union

import pandas as pd

DataFrameLike = pd.DataFrame
PathLike = Union[str, Path]


def clean_data(raw_df: pd.DataFrame) -> pd.DataFrame:
    """Clean appointment records and engineer the lead-time feature.

    Args:
        raw_df: Raw appointment records. The input DataFrame is not modified.

    Returns:
        A cleaned copy with valid patient ages, imputed wait times, and
        ``lead_time_days`` / ``invalid_lead_time`` columns.

    Raises:
        KeyError: If a required input column is missing.
    """
    required_columns = {
        "patient_age", "status", "wait_minutes", "appointment_date", "booked_on"
    }
    missing_columns = required_columns.difference(raw_df.columns)
    if missing_columns:
        raise KeyError(f"Missing required columns: {sorted(missing_columns)}")

    cleaned = raw_df.copy()
    cleaned["patient_age"] = pd.to_numeric(cleaned["patient_age"], errors="coerce")
    cleaned = cleaned.loc[cleaned["patient_age"].between(0, 100, inclusive="both")].copy()

    cleaned["wait_minutes"] = pd.to_numeric(cleaned["wait_minutes"], errors="coerce")
    completed_mask = cleaned["status"].astype("string").str.casefold().eq("completed")
    completed_median = cleaned.loc[completed_mask, "wait_minutes"].median()
    if pd.isna(completed_median):
        completed_median = cleaned["wait_minutes"].median()
    if pd.notna(completed_median):
        cleaned["wait_minutes"] = cleaned["wait_minutes"].fillna(float(completed_median))

    booked_dates = pd.to_datetime(cleaned["booked_on"], errors="coerce")
    appointment_dates = pd.to_datetime(cleaned["appointment_date"], errors="coerce")
    raw_lead_time = (appointment_dates - booked_dates).dt.days
    cleaned["invalid_lead_time"] = raw_lead_time.lt(0).fillna(False)
    cleaned["lead_time_days"] = raw_lead_time.clip(lower=0).astype("Int64")

    return cleaned.reset_index(drop=True)


class Pipeline:
    """Reusable wrapper for MetroHealth appointment preprocessing."""

    def transform(self, raw_df: pd.DataFrame) -> pd.DataFrame:
        """Apply the cleaning and feature-engineering steps.

        Args:
            raw_df: Raw appointment records.

        Returns:
            A cleaned DataFrame ready for downstream analysis or modeling.
        """
        return clean_data(raw_df)

    def transform_csv(self, input_path: PathLike, output_path: PathLike) -> pd.DataFrame:
        """Read, preprocess, and save an appointment CSV file.

        Args:
            input_path: Path to the raw CSV file.
            output_path: Destination path for the cleaned CSV file.

        Returns:
            The cleaned appointment DataFrame.
        """
        raw_df = pd.read_csv(input_path)
        cleaned_df = self.transform(raw_df)
        destination = Path(output_path)
        destination.parent.mkdir(parents=True, exist_ok=True)
        cleaned_df.to_csv(destination, index=False)
        return cleaned_df


if __name__ == "__main__":
    project_root = Path(__file__).resolve().parents[1]
    source = project_root / "datasets" / "clinic_appointments.csv"
    destination = project_root / "datasets" / "clinic_appointments_cleaned.csv"
    result = Pipeline().transform_csv(source, destination)
    print(f"Raw data processed successfully: {len(result)} rows saved to {destination}")
