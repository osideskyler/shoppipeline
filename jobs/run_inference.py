"""Load saved model; score unfulfilled orders; upsert order_predictions."""

from __future__ import annotations

import logging
import sys
from datetime import datetime, timezone

import joblib
import pandas as pd

from config import MODEL_PATH
from features_late_delivery import features_for_prediction
from utils_db import db_conn, log_connection_target

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
logger = logging.getLogger(__name__)

LIVE_SQL = """
SELECT
  o.order_id,
  o.customer_id,
  o.num_items,
  o.total_value,
  o.avg_weight,
  o.order_timestamp,
  c.birthdate
FROM orders o
JOIN customers c ON c.customer_id = o.customer_id
WHERE o.fulfilled = 0
"""

UPSERT_SQL = """
INSERT INTO public.order_predictions (
  order_id,
  late_delivery_probability,
  predicted_late_delivery,
  prediction_timestamp
)
VALUES (%s, %s, %s, %s)
ON CONFLICT (order_id) DO UPDATE SET
  late_delivery_probability = EXCLUDED.late_delivery_probability,
  predicted_late_delivery = EXCLUDED.predicted_late_delivery,
  prediction_timestamp = EXCLUDED.prediction_timestamp
"""


def main() -> int:
    log_connection_target()

    if not MODEL_PATH.is_file():
        logger.error("Missing model file at %s — run train_model or download CI artifact.", MODEL_PATH)
        return 1

    model = joblib.load(MODEL_PATH)

    with db_conn() as conn:
        df = pd.read_sql(LIVE_SQL, conn)

    if df.empty:
        logger.info("No unfulfilled orders to score.")
        return 0

    X = features_for_prediction(df)
    proba = model.predict_proba(X)[:, 1]
    pred = model.predict(X)

    ts = datetime.now(timezone.utc)
    rows: list[tuple] = [
        (
            int(oid),
            float(p),
            int(pr),
            ts,
        )
        for oid, p, pr in zip(df["order_id"], proba, pred, strict=True)
    ]

    with db_conn() as conn:
        with conn.cursor() as cur:
            for row in rows:
                cur.execute(UPSERT_SQL, row)

    logger.info("Scored %s orders at %s", len(rows), ts.isoformat())
    return 0


if __name__ == "__main__":
    sys.exit(main())
