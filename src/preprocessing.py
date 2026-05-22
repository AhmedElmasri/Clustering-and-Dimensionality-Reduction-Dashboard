"""Feature engineering and preprocessing functions for the clustering project."""
from __future__ import annotations

from typing import Iterable
import pandas as pd
from .config import DATE_COLUMN, DROP_COLUMNS


def add_date_features(df: pd.DataFrame, date_column: str = DATE_COLUMN) -> pd.DataFrame:
    """Create date-part features from the original date column.

    This mirrors the notebook logic by extracting year, month, day, hour, minute,
    and second from the `date` field.
    """
    df = df.copy()
    if date_column not in df.columns:
        raise KeyError(f"Required date column is missing: {date_column}")

    parsed_date = pd.to_datetime(df[date_column], errors="coerce")
    if parsed_date.isna().any():
        bad_rows = int(parsed_date.isna().sum())
        raise ValueError(f"Found {bad_rows} rows with invalid date values in '{date_column}'.")

    df["Date_year"] = parsed_date.dt.year
    df["Date_month"] = parsed_date.dt.month
    df["Date_day"] = parsed_date.dt.day
    df["Date_hour"] = parsed_date.dt.hour
    df["Date_minute"] = parsed_date.dt.minute
    # Keep the original notebook spelling to avoid changing generated feature names.
    df["Date_seconde"] = parsed_date.dt.second
    return df


def drop_unused_columns(df: pd.DataFrame, columns: Iterable[str] = DROP_COLUMNS) -> pd.DataFrame:
    """Drop text/high-cardinality columns not used by the notebook model."""
    df = df.copy()
    existing_columns = [col for col in columns if col in df.columns]
    return df.drop(columns=existing_columns)


def preprocess_data(df: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    """Apply the full notebook preprocessing flow and return numeric features.

    Steps preserved from the notebook:
    1. Convert `date` to engineered date-part columns.
    2. Drop date, street, statezip, city, and country.
    3. Keep the numeric feature matrix used by PCA/clustering.
    """
    processed = add_date_features(df)
    processed = drop_unused_columns(processed)

    numeric_features = processed.select_dtypes(include="number").columns.tolist()
    processed = processed[numeric_features]

    if processed.isnull().sum().sum() > 0:
        # Dataset currently has no missing values, but this makes the pipeline safer.
        processed = processed.fillna(processed.median(numeric_only=True))

    return processed, numeric_features


def preprocess_new_data(df: pd.DataFrame, feature_columns: list[str]) -> pd.DataFrame:
    """Preprocess new records for KMeans inference using stored feature columns."""
    processed, _ = preprocess_data(df)

    missing = [col for col in feature_columns if col not in processed.columns]
    if missing:
        raise KeyError(f"New data is missing required processed features: {missing}")

    return processed[feature_columns]
