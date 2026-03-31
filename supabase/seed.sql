-- Dev seed: run after migrations (Supabase: `supabase db reset` or SQL Editor).
-- Safe to truncate in dev; do not run blindly in production.

TRUNCATE public.order_predictions, public.order_items, public.orders, public.products, public.customers RESTART IDENTITY CASCADE;

INSERT INTO public.customers (first_name, last_name, email, birthdate, gender)
VALUES
  ('Ada', 'Lovelace', 'ada@example.com', '1985-03-15', 'F'),
  ('Alan', 'Turing', 'alan@example.com', '1990-07-23', 'M'),
  ('Grace', 'Hopper', 'grace@example.com', '1978-11-22', 'F');

INSERT INTO public.products (product_name, price, weight)
VALUES
  ('Widget A', 19.99, 1.2),
  ('Widget B', 29.50, 2.0),
  ('Gadget C', 9.99, 0.5);

-- Historical orders with known labels for ETL/training (fulfilled = 1, late_delivery set)
INSERT INTO public.orders (
  customer_id, order_timestamp, fulfilled, total_value, num_items, avg_weight, late_delivery
)
VALUES
  (1, NOW() - INTERVAL '60 days', 1, 120.00, 4, 1.5, 0),
  (1, NOW() - INTERVAL '45 days', 1, 45.50, 2, 1.0, 1),
  (2, NOW() - INTERVAL '30 days', 1, 200.00, 6, 1.8, 0),
  (2, NOW() - INTERVAL '20 days', 1, 59.99, 3, 1.2, 1),
  (3, NOW() - INTERVAL '15 days', 1, 89.00, 5, 1.1, 0),
  (3, NOW() - INTERVAL '10 days', 1, 30.00, 1, 0.5, 1),
  (1, NOW() - INTERVAL '5 days', 1, 75.00, 3, 1.3, 0),
  (2, NOW() - INTERVAL '3 days', 1, 150.00, 7, 2.0, 1);

-- Line items for first few orders (simplified)
INSERT INTO public.order_items (order_id, product_id, quantity, unit_price)
VALUES
  (1, 1, 2, 19.99),
  (1, 2, 2, 29.50),
  (2, 3, 5, 9.99),
  (3, 1, 3, 19.99),
  (3, 2, 3, 29.50);

-- Unfulfilled orders for inference smoke tests (labels NULL — excluded from training ETL)
INSERT INTO public.orders (
  customer_id, order_timestamp, fulfilled, total_value, num_items, avg_weight, late_delivery
)
VALUES
  (1, NOW(), 0, 99.00, 2, 1.4, NULL),
  (3, NOW() - INTERVAL '1 hour', 0, 49.00, 1, 0.5, NULL);

INSERT INTO public.order_items (order_id, product_id, quantity, unit_price)
VALUES
  (9, 1, 2, 19.99),
  (9, 3, 6, 9.99),
  (10, 2, 1, 29.50);
