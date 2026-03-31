"""ETL: operational Postgres → modeling_orders (replace strategy)."""

from __future__ import annotations

import logging
import sys
import pandas as pd

from config import MIN_TRAINING_ROWS
from features_late_delivery import modeling_frame_from_raw
from utils_db import db_conn, log_connection_target

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
logger = logging.getLogger(__name__)

EXTRACT_SQL = """
SELECT
  o.order_id,
  o.customer_id,
  o.num_items,
  o.total_value,
  o.avg_weight,
  o.order_timestamp,
  o.late_delivery AS label_late_delivery,
  c.birthdate
FROM orders o
JOIN customers c ON c.customer_id = o.customer_id
WHERE o.late_delivery IS NOT NULL
"""


def main() -> int:
    log_connection_target()

    with db_conn() as conn:
        df = pd.read_sql(EXTRACT_SQL, conn)

    if df.empty:
        logger.error("Extract returned 0 rows (need orders with late_delivery IS NOT NULL).")
        return 1

    df_model = modeling_frame_from_raw(df)
    if df_model.empty:
        logger.error("No modeling rows after dropping null labels.")
        return 1

    if len(df_model) < MIN_TRAINING_ROWS:
        logger.error(
            "Row count %s below MIN_TRAINING_ROWS=%s — add data or lower MIN_TRAINING_ROWS.",
            len(df_model),
            MIN_TRAINING_ROWS,
        )
        return 1

    if "order_timestamp" in df.columns:
        ot = pd.to_datetime(df["order_timestamp"], utc=True, errors="coerce")
        logger.info(
            "order_timestamp range: %s .. %s",
            ot.min(),
            ot.max(),
        )

    nulls = df_model.isnull().sum()
    logger.info("Null counts (modeling frame):\n%s", nulls[nulls > 0] or "none")

    # modeling_orders table has no order_timestamp column — only features + label
    load_cols = [c for c in df_model.columns if c != "order_timestamp"]
    to_load = df_model[load_cols]

    with db_conn() as conn:
        with conn.cursor() as cur:
            cur.execute("TRUNCATE public.modeling_orders")
            cols = list(to_load.columns)
            placeholders = ", ".join(["%s"] * len(cols))
            col_sql = ", ".join(cols)
            insert_sql = f"INSERT INTO public.modeling_orders ({col_sql}) VALUES ({placeholders})"
            for row in to_load.itertuples(index=False):
                cur.execute(insert_sql, tuple(row))

    logger.info("modeling_orders loaded: %s rows", len(to_load))
    return 0


if __name__ == "__main__":
    sys.exit(main())
