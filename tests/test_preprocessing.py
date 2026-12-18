"""Unit tests for MetroHealth preprocessing."""

import pandas as pd
import pytest

from src.preprocessing import Pipeline, clean_data


def sample_data() -> pd.DataFrame:
    """Create a small appointment sample for tests.

    Returns:
        A DataFrame containing valid and invalid appointment examples.
    """
    return pd.DataFrame(
        {
            "patient_age": [30, 45, 120, 50],
            "status": ["Completed", "Completed", "No-show", "Completed"],
            "wait_minutes": [20, None, 40, 30],
            "booked_on": ["2026-12-01", "2026-12-05", "2026-12-10", "2026-12-20"],
            "appointment_date": ["2026-12-06", "2026-12-08", "2026-12-09", "2026-12-15"],
        }
    )


def test_lead_time_days_calculation() -> None:
    """Calculate positive lead time from the two date columns."""
    result = clean_data(sample_data())
    assert result.loc[0, "lead_time_days"] == 5
    assert result.loc[1, "lead_time_days"] == 3


def test_negative_lead_time_is_flagged_and_set_to_zero() -> None:
    """Flag an appointment booked after its appointment date."""
    result = clean_data(sample_data())
    # The age-120 row is removed, leaving the negative-date row at index 2.
    assert result.loc[2, "invalid_lead_time"]
    assert result.loc[2, "lead_time_days"] == 0


def test_age_filter_and_completed_median_imputation() -> None:
    """Remove out-of-range ages and impute missing waits with completed median."""
    result = Pipeline().transform(sample_data())
    assert result["patient_age"].between(0, 100).all()
    # Completed wait values are 20 and 30, so the median is 25.
    assert result.loc[0, "wait_minutes"] == 20
    assert result.loc[1, "wait_minutes"] == 25


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-q"]))
