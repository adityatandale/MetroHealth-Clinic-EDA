
"""AIML-0002-W1-01: Clinic Appointments EDA"""

from pathlib import Path
import pandas as pd
import numpy as np


def main():

    # Load dataset
    dataset_path = (
        Path(__file__).parent
        / "datasets"
        / "clinic_appointments.csv"
    )

    if not dataset_path.exists():
        raise FileNotFoundError(
            f"Dataset not found: {dataset_path}"
        )

    df = pd.read_csv(dataset_path)

    # Validate required columns
    required_columns = ["status", "department", "wait_minutes"]

    missing_columns = [
        column for column in required_columns
        if column not in df.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Missing required columns: {missing_columns}"
        )

    # Calculate total appointments
    total_appointments = len(df)

    # Calculate no-show percentage
    statuses = df["status"].astype(str).str.strip().str.lower()

    no_show_count = (statuses == "no-show").sum()

    if total_appointments > 0:
        no_show_percentage = (
            no_show_count / total_appointments
        ) * 100
    else:
        no_show_percentage = 0

    # Average wait time for completed appointments
    completed = df.loc[statuses == "completed"].copy()

    completed["wait_minutes"] = pd.to_numeric(
        completed["wait_minutes"],
        errors="coerce"
    )

    completed["wait_minutes"] = completed[
        "wait_minutes"
    ].replace([np.inf, -np.inf], np.nan)

    average_wait_by_department = (
        completed.groupby("department")["wait_minutes"]
        .mean()
        .round(2)
    )

    # Display results
    print("METROHEALTH CLINIC APPOINTMENTS - EDA")
    print("-------------------------------------")
    print(f"Total appointments: {total_appointments}")
    print(f"No-show appointments: {no_show_count}")
    print(f"No-show percentage: {no_show_percentage:.2f}%")

    print(
        "\nAverage wait time by department "
        "(completed appointments):"
    )

    print(average_wait_by_department.to_string())


if __name__ == "__main__":
    main()
