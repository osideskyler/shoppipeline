-- Operational + pipeline schema (aligned with docs/PIPELINE_PLAN.md and docs/WEB_APP_PLAN.md)
-- Apply via Supabase CLI (`supabase db push`) or SQL Editor.

-- ---------------------------------------------------------------------------
-- customers
-- ---------------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS public.customers (
  customer_id BIGSERIAL PRIMARY KEY,
  first_name TEXT NOT NULL,
  last_name TEXT NOT NULL,
  email TEXT NOT NULL,
  birthdate DATE,
  gender TEXT
);

-- ---------------------------------------------------------------------------
-- products
-- ---------------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS public.products (
  product_id BIGSERIAL PRIMARY KEY,
  product_name TEXT NOT NULL,
  price NUMERIC(12, 4) NOT NULL CHECK (price >= 0),
  weight NUMERIC(12, 4)
);

-- ---------------------------------------------------------------------------
-- orders (operational; late_delivery is the training label when known)
-- ---------------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS public.orders (
  order_id BIGSERIAL PRIMARY KEY,
  customer_id BIGINT NOT NULL REFERENCES public.customers (customer_id) ON DELETE CASCADE,
  order_timestamp TIMESTAMPTZ NOT NULL DEFAULT NOW(),
  fulfilled SMALLINT NOT NULL DEFAULT 0 CHECK (fulfilled IN (0, 1)),
  total_value NUMERIC(14, 4) NOT NULL DEFAULT 0 CHECK (total_value >= 0),
  num_items INTEGER NOT NULL DEFAULT 0 CHECK (num_items >= 0),
  avg_weight NUMERIC(14, 4),
  late_delivery INTEGER CHECK (late_delivery IS NULL OR late_delivery IN (0, 1)),
  is_fraud INTEGER CHECK (is_fraud IS NULL OR is_fraud IN (0, 1))
);

CREATE INDEX IF NOT EXISTS idx_orders_customer ON public.orders (customer_id);
CREATE INDEX IF NOT EXISTS idx_orders_fulfilled ON public.orders (fulfilled);

-- ---------------------------------------------------------------------------
-- order_items
-- ---------------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS public.order_items (
  order_item_id BIGSERIAL PRIMARY KEY,
  order_id BIGINT NOT NULL REFERENCES public.orders (order_id) ON DELETE CASCADE,
  product_id BIGINT NOT NULL REFERENCES public.products (product_id),
  quantity INTEGER NOT NULL CHECK (quantity > 0),
  unit_price NUMERIC(12, 4) NOT NULL CHECK (unit_price >= 0)
);

CREATE INDEX IF NOT EXISTS idx_order_items_order ON public.order_items (order_id);

-- ---------------------------------------------------------------------------
-- order_predictions (written only by jobs/run_inference.py)
-- ---------------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS public.order_predictions (
  order_id BIGINT PRIMARY KEY REFERENCES public.orders (order_id) ON DELETE CASCADE,
  late_delivery_probability DOUBLE PRECISION NOT NULL CHECK (
    late_delivery_probability >= 0
    AND late_delivery_probability <= 1
  ),
  predicted_late_delivery INTEGER NOT NULL CHECK (predicted_late_delivery IN (0, 1)),
  prediction_timestamp TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

-- ---------------------------------------------------------------------------
-- modeling_orders (ETL output; TRUNCATE + INSERT each full pipeline run)
-- ---------------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS public.modeling_orders (
  order_id BIGINT PRIMARY KEY,
  customer_id BIGINT NOT NULL,
  num_items INTEGER NOT NULL,
  total_value DOUBLE PRECISION NOT NULL,
  avg_weight DOUBLE PRECISION,
  customer_age DOUBLE PRECISION,
  order_dow INTEGER NOT NULL,
  order_month INTEGER NOT NULL,
  label_late_delivery INTEGER NOT NULL CHECK (label_late_delivery IN (0, 1))
);

COMMENT ON TABLE public.order_predictions IS 'Late-delivery scores; upserted by GitHub Actions inference job only.';
COMMENT ON TABLE public.modeling_orders IS 'Denormalized training snapshot built by jobs/etl_build_warehouse.py.';
COMMENT ON COLUMN public.orders.late_delivery IS 'Historical label 0/1; NULL until outcome known (excluded from ETL until set).';
