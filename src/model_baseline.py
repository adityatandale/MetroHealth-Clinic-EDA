"""AIML-0002-W1-02: Baseline Logistic Regression for appointment no-show risk."""

from pathlib import Path
import joblib
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import precision_score, recall_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "datasets" / "clinic_appointments.csv"
MODEL_PATH = ROOT / "models" / "logistic_regression_baseline.joblib"


def main():
    if not DATA_PATH.exists():
        raise FileNotFoundError(f"Dataset not found: {DATA_PATH}")

    df = pd.read_csv(DATA_PATH)

    required = {
        "status", "booked_on", "appointment_date", "branch",
        "department", "patient_age", "gender", "patient_type",
        "booking_channel", "sms_reminder", "insurance"
    }
    missing = required.difference(df.columns)
    if missing:
        raise ValueError(f"Dataset is missing required columns: {sorted(missing)}")

    # Derive the binary target: 1 = No-show; 0 = completed or cancelled.
    status = df["status"].astype("string").str.strip().str.lower()
    df["is_no_show"] = (status == "no-show").astype(int)

    # Use only information plausibly available before the appointment.
    booked = pd.to_datetime(df["booked_on"], errors="coerce")
    appointment = pd.to_datetime(df["appointment_date"], errors="coerce")
    df["booking_lead_days"] = (appointment - booked).dt.days
    df["appointment_month"] = appointment.dt.month
    df["appointment_weekday"] = appointment.dt.dayofweek

    numeric_features = [
        "patient_age", "booking_lead_days",
        "appointment_month", "appointment_weekday"
    ]
    categorical_features = [
        "branch", "department", "gender", "patient_type",
        "booking_channel", "sms_reminder", "insurance"
    ]
    feature_columns = numeric_features + categorical_features

    X = df[feature_columns].copy()
    y = df["is_no_show"]

    # Remove rows whose target is unavailable; feature missingness is imputed.
    valid_target = status.notna()
    X = X.loc[valid_target]
    y = y.loc[valid_target]

    if y.nunique() != 2:
        raise ValueError("The target must contain both no-show and non-no-show classes.")

    numeric_pipeline = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ])
    categorical_pipeline = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore"))
    ])

    preprocessing = ColumnTransformer(transformers=[
        ("numeric", numeric_pipeline, numeric_features),
        ("categorical", categorical_pipeline, categorical_features)
    ])

    model = Pipeline(steps=[
        ("preprocessing", preprocessing),
        ("classifier", LogisticRegression(
            max_iter=1000,
            class_weight="balanced",
            random_state=42
        ))
    ])

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y
    )

    model.fit(X_train, y_train)
    predictions = model.predict(X_test)
    probabilities = model.predict_proba(X_test)[:, 1]

    precision = precision_score(y_test, predictions, zero_division=0)
    recall = recall_score(y_test, predictions, zero_division=0)
    roc_auc = roc_auc_score(y_test, probabilities)

    print("METROHEALTH NO-SHOW BASELINE MODEL")
    print("---------------------------------")
    print(f"Training records: {len(X_train)}")
    print(f"Testing records: {len(X_test)}")
    print(f"No-show rate in full dataset: {y.mean():.2%}")
    print(f"Precision: {precision:.4f}")
    print(f"Recall:    {recall:.4f}")
    print(f"ROC-AUC:   {roc_auc:.4f}")

    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, MODEL_PATH)
    print(f"Model saved to: {MODEL_PATH.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
