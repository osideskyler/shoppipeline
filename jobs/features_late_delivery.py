"""
Shared feature engineering for late delivery — used by ETL, training, and inference.

Identifier columns (order_id, customer_id) must not be passed to the sklearn model;
they are kept in the frame only for joins / upserts.
"""

from __future__ import annotations

import pandas as pd

FEATURE_COLUMNS = [
    "num_items",
    "total_value",
    "avg_weight",
    "customer_age",
    "order_dow",
    "order_month",
]

LABEL_COLUMN = "label_late_delivery"


def add_engineered_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Mutates a copy: parses datetimes and adds customer_age, order_dow, order_month."""
    out = df.copy()
    out["order_timestamp"] = pd.to_datetime(out["order_timestamp"], utc=True, errors="coerce")
    out["birthdate"] = pd.to_datetime(out["birthdate"], errors="coerce")

    # Age in whole years at order time (matches inference semantics)
    delta = out["order_timestamp"] - out["birthdate"]
    out["customer_age"] = (delta.dt.days // 365).astype(float)
    out["order_dow"] = out["order_timestamp"].dt.dayofweek.astype(int)
    out["order_month"] = out["order_timestamp"].dt.month.astype(int)

    return out


def modeling_frame_from_raw(df: pd.DataFrame) -> pd.DataFrame:
    """Raw extract columns + engineered fields; one row per order."""
    m = add_engineered_columns(df)
    keep = [
        "order_id",
        "customer_id",
        "num_items",
        "total_value",
        "avg_weight",
        LABEL_COLUMN,
        "customer_age",
        "order_dow",
        "order_month",
    ]
    missing = [c for c in keep if c not in m.columns]
    if missing:
        raise ValueError(f"Missing columns for modeling frame: {missing}")
    return m[keep].dropna(subset=[LABEL_COLUMN])


def features_for_prediction(df: pd.DataFrame) -> pd.DataFrame:
    """DataFrame with only FEATURE_COLUMNS, aligned with training."""
    m = add_engineered_columns(df)
    for c in FEATURE_COLUMNS:
        if c not in m.columns:
            raise ValueError(f"Missing feature column: {c}")
    return m[FEATURE_COLUMNS].copy()
