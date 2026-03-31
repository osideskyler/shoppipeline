"""Train sklearn Pipeline from modeling_orders; write model + metadata + metrics."""

from __future__ import annotations

import json
import logging
import sys
from datetime import datetime, timezone

import joblib
import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from config import (
    CLASS_IMBALANCE_WARN_PCT,
    ENFORCE_METRIC_FLOOR,
    METRICS_PATH,
    MIN_ROC_AUC,
    MODEL_METADATA_PATH,
    MODEL_PATH,
    MODEL_VERSION,
)
from features_late_delivery import FEATURE_COLUMNS, LABEL_COLUMN
from utils_db import db_conn, log_connection_target

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
logger = logging.getLogger(__name__)

RANDOM_STATE = 42


def main() -> int:
    log_connection_target()

    with db_conn() as conn:
        df = pd.read_sql("SELECT * FROM public.modeling_orders", conn)

    if df.empty:
        logger.error("modeling_orders is empty — run etl_build_warehouse.py first.")
        return 1

    y = df[LABEL_COLUMN].astype(int)
    X = df[FEATURE_COLUMNS]

    pos_rate = y.mean() * 100
    if pos_rate < CLASS_IMBALANCE_WARN_PCT or (100 - pos_rate) < CLASS_IMBALANCE_WARN_PCT:
        logger.warning(
            "Class imbalance: positive rate %.2f%% (warn if either class < %.1f%%).",
            pos_rate,
            CLASS_IMBALANCE_WARN_PCT,
        )

    if y.nunique() < 2:
        logger.error("Need both classes in modeling_orders to train.")
        return 1

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=RANDOM_STATE,
        stratify=y,
    )

    logger.info("Train size=%s holdout=%s", len(X_train), len(X_test))

    pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            (
                "clf",
                LogisticRegression(max_iter=2000, random_state=RANDOM_STATE),
            ),
        ]
    )
    pipeline.fit(X_train, y_train)

    y_pred = pipeline.predict(X_test)
    y_proba = pipeline.predict_proba(X_test)[:, 1]

    acc = float(accuracy_score(y_test, y_pred))
    f1 = float(f1_score(y_test, y_pred, zero_division=0))
    try:
        roc = float(roc_auc_score(y_test, y_proba))
    except ValueError:
        roc = float("nan")

    metrics = {
        "accuracy": acc,
        "f1": f1,
        "roc_auc": roc,
        "n_train": int(len(X_train)),
        "n_test": int(len(X_test)),
        "evaluated_at": datetime.now(timezone.utc).isoformat(),
    }
    METRICS_PATH.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    logger.info("Metrics: %s", metrics)

    if ENFORCE_METRIC_FLOOR and not np.isnan(roc) and roc < MIN_ROC_AUC:
        logger.error("ROC-AUC %.4f below MIN_ROC_AUC=%s — refusing to save model.", roc, MIN_ROC_AUC)
        return 1

    meta = {
        "model_name": "late_delivery_pipeline",
        "model_version": MODEL_VERSION,
        "feature_columns": FEATURE_COLUMNS,
        "label_column": LABEL_COLUMN,
        "warehouse_table": "modeling_orders",
        "random_state": RANDOM_STATE,
        "trained_at": datetime.now(timezone.utc).isoformat(),
        "model_path": str(MODEL_PATH),
    }
    MODEL_METADATA_PATH.write_text(json.dumps(meta, indent=2), encoding="utf-8")

    joblib.dump(pipeline, MODEL_PATH)
    logger.info("Saved model to %s", MODEL_PATH)
    return 0


if __name__ == "__main__":
    sys.exit(main())
