# ML pipeline plan (GitHub Actions + Supabase)

This document is the **execution-ready** plan for:

1. **Operational late-delivery ML pipeline** — ETL → training → inference (Chapter 17 §17.3–17.7), adapted to **Supabase Postgres** and **GitHub Actions**.
2. **Assignment Part 2** — **CRISP-DM Jupyter notebook** predicting **`orders.is_fraud`** (see [PROJECT_CONTEXT.md](../PROJECT_CONTEXT.md) Part 2).

It pairs with [WEB_APP_PLAN.md](WEB_APP_PLAN.md) (Part 1 Next.js on Vercel).

## Goals

- Implement **ETL → training → inference** as repeatable Python scripts under `jobs/`, using **Supabase Postgres** instead of local `shop.db` / `warehouse.db` files.
- Automate runs with **GitHub Actions**: `schedule` (cron) plus **`workflow_dispatch`** so the Vercel app can trigger scoring (see [WEB_APP_PLAN.md — Run Scoring](WEB_APP_PLAN.md#run-scoring-integration-github-rest-api)).
- Persist artifacts: `late_delivery_model.sav`, `model_metadata.json`, `metrics.json`.
- Provide a **submission-ready outline** for the **`is_fraud` notebook** (business understanding through deployment section).

## Scope vs course material

| Course layout | This project |
|---------------|--------------|
| `data/shop.db`, `data/warehouse.db` | Single **Postgres** database on Supabase; analytical table e.g. `modeling_orders` (or `warehouse.modeling_orders`) |
| `sqlite3` in `jobs/utils_db.py` | **psycopg** (v3) or **SQLAlchemy** + `DATABASE_URL` with **SSL** |
| Local cron / manual runs | GitHub Actions `schedule` + `workflow_dispatch` |
| SQLite `INSERT OR REPLACE` | Postgres `INSERT ... ON CONFLICT (order_id) DO UPDATE` into `order_predictions` |

## End-to-end flow

```mermaid
flowchart LR
  subgraph gha [GitHub Actions]
    ETL[etl_build_warehouse]
    Train[train_model]
    Infer[run_inference]
  end
  Supabase[(Supabase Postgres)]
  ETL --> Train --> Infer
  ETL --> Supabase
  Train --> Supabase
  Infer --> Supabase
```

---

## Python environment and dependencies

| Item | Recommendation |
|------|------------------|
| Python | **3.11** or **3.12** (match CI `python-version`) |
| Dependency file | `requirements.txt` at repo root or `jobs/requirements.txt` |
| Core libs | `pandas`, `numpy`, `scikit-learn`, `joblib`, `psycopg[binary]` (or `sqlalchemy` + `psycopg`) |

**Install (local):**

```bash
cd jobs   # or repo root, depending on where requirements.txt lives
python -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

**CI:** Use the same `requirements.txt` in the workflow `pip install -r ...` step.

---

## Monorepo placement

```text
project/
  apps/web/                      # Next.js — see WEB_APP_PLAN.md
  jobs/
    __init__.py                  # optional
    config.py
    utils_db.py
    features_late_delivery.py    # shared transforms for train + inference (recommended)
    etl_build_warehouse.py
    train_model.py
    run_inference.py
  supabase/
    migrations/                  # DDL: operational + modeling_orders + order_predictions
  .github/
    workflows/
      pipeline.yml
  requirements.txt               # or jobs/requirements.txt
```

---

## Database design

### Operational tables (shared with web app)

Authoritative DDL: **`supabase/migrations/`**. The pipeline and [WEB_APP_PLAN.md](WEB_APP_PLAN.md) must agree on names.

| Table | Notes |
|-------|--------|
| `customers` | Includes `birthdate` (or equivalent) if ETL computes age |
| `orders` | Includes columns needed for modeling: e.g. `num_items`, `total_value`, `avg_weight`, `order_timestamp`, and label `late_delivery` or `label_late_delivery` per migration |
| `order_items`, `products` | Used if ETL aggregates item-level stats |
| `order_predictions` | Written **only** by `run_inference.py` |

### `order_predictions` (contract)

Aligned with §17.6 / §17.7:

| Column | Type (conceptual) |
|--------|-------------------|
| `order_id` | `PRIMARY KEY` — FK to `orders.order_id` |
| `late_delivery_probability` | `double precision` |
| `predicted_late_delivery` | `integer` or `boolean` |
| `prediction_timestamp` | `timestamptz` (recommended) |

**Upsert (Postgres):**

```sql
INSERT INTO order_predictions (order_id, late_delivery_probability, predicted_late_delivery, prediction_timestamp)
VALUES (%s, %s, %s, %s)
ON CONFLICT (order_id) DO UPDATE SET
  late_delivery_probability = EXCLUDED.late_delivery_probability,
  predicted_late_delivery = EXCLUDED.predicted_late_delivery,
  prediction_timestamp = EXCLUDED.prediction_timestamp;
```

### Warehouse / modeling layer (`modeling_orders`)

- **Recommended:** physical table `modeling_orders` filled by ETL (`TRUNCATE` + `INSERT` or `DELETE` + `INSERT` for idempotency).
- **Alternative:** materialized view (more operational overhead).

### ETL → training schema (aligned with §17.7 course example)

The course’s scheduled-jobs example builds rows like:

| Column | Role |
|--------|------|
| `order_id` | **Identifier** — exclude from `X` when training (leakage) unless you intentionally use only for deduping |
| `customer_id` | **Identifier** — usually exclude from `X` |
| `num_items`, `total_value`, `avg_weight` | Features |
| `customer_age`, `order_dow`, `order_month` | Features |
| `label_late_delivery` | Binary label from `orders` |

**Rule:** `features_late_delivery.py` (or equivalent) must implement the **same** transforms for `train_model.py` and `run_inference.py`. `model_metadata.json` **must** list the final feature column names used in the trained `Pipeline`.

---

## Job descriptions (file contracts)

### `config.py`

| Responsibility | Detail |
|----------------|--------|
| `DATABASE_URL` | From env in CI (`secrets.DATABASE_URL`); local `.env` for dev |
| `ARTIFACTS_DIR` | e.g. `Path(os.environ.get("ARTIFACTS_DIR", "./artifacts"))` — in CI set to `$GITHUB_WORKSPACE/artifacts` |
| Paths | `MODEL_PATH`, `MODEL_METADATA_PATH`, `METRICS_PATH` under `ARTIFACTS_DIR` |
| Exit codes | Scripts exit `0` on success, non-zero on failure (so GHA fails visibly) |

### `utils_db.py`

| Responsibility | Detail |
|----------------|--------|
| Connection | `psycopg.connect(os.environ["DATABASE_URL"])` or SQLAlchemy engine with `pool_pre_ping=True` |
| Context manager | `with conn:` / `conn.commit()` / `conn.rollback()` on error |
| Helpers | Optional `ensure_predictions_table` **only** for dev DBs; production relies on migrations |

**Logging:** Never log the full `DATABASE_URL`.

### `etl_build_warehouse.py`

| Phase | Actions |
|-------|---------|
| Extract | `SELECT` from `orders` JOIN `customers` (+ aggregates from `order_items`/`products` if required by schema) |
| Transform | Parse datetimes; compute `customer_age`, `order_dow`, `order_month`; ensure label column present and non-null |
| Load | Write to `modeling_orders` (replace strategy) |
| Log | Row counts, min/max `order_timestamp`, null counts per column |

**Failure:** If extract returns 0 rows or label all-null → exit non-zero.

### `train_model.py`

| Input | `SELECT * FROM modeling_orders` (or explicit column list) |
| Output | `late_delivery_model.sav`, `model_metadata.json`, `metrics.json` |
| Split | `train_test_split(..., stratify=y, random_state=42)` (or fixed seed in metadata) |
| Model | sklearn `Pipeline` (imputer + scaler + classifier as in course — e.g. `LogisticRegression`) |
| Metrics | At minimum: accuracy, F1, ROC-AUC on holdout (persist to `metrics.json`) |
| Features | **Drop** identifier columns (`order_id`, `customer_id`) from `X` before fitting unless you document a justified exception |

**Log:** Train/test sizes, metric values, path to saved model.

### `run_inference.py`

| Input | Load `late_delivery_model.sav` from `ARTIFACTS_DIR` (downloaded in CI for inference-only runs) |
| Query | Unfulfilled orders from operational tables with columns needed to compute **the same** features as training |
| Output | Upsert into `order_predictions` |
| Log | Count of rows scored, timestamp |

**Failure:** Missing model file → exit non-zero; DB errors → rollback and exit non-zero.

---

## Data quality and model quality gates

Before training:

- **Minimum row count** e.g. ≥ 50 rows in `modeling_orders` (tune to your data).
- **Class balance:** If one class &lt; 5% of rows, log warning and still train (or fail fast if policy requires).
- **Null audit:** Features after imputation still logged pre-imputer.

Before promoting artifacts:

- **ROC-AUC** (or primary metric) not worse than a documented floor **or** compare to previous `metrics.json` in artifact store.

---

## GitHub Actions workflow blueprint

Create `.github/workflows/pipeline.yml` with:

### Triggers

```yaml
on:
  schedule:
    - cron: "0 6 * * *"   # example: daily 06:00 UTC — adjust
  workflow_dispatch:
    inputs:
      mode:
        description: "full or inference-only"
        required: true
        default: "inference-only"
        type: choice
        options:
          - full
          - inference-only
```

This matches the web app dispatch body: `"inputs": { "mode": "inference-only" }` (see [WEB_APP_PLAN.md](WEB_APP_PLAN.md)).

### Job steps (conceptual)

1. `actions/checkout@v4`
2. `actions/setup-python@v5` with `python-version: "3.11"`
3. Cache pip
4. `pip install -r requirements.txt`
5. Export `DATABASE_URL` from `secrets.DATABASE_URL`
6. Set `ARTIFACTS_DIR: ${{ github.workspace }}/artifacts`
7. If `mode == full` OR `schedule`: run `python jobs/etl_build_warehouse.py` then `python jobs/train_model.py`
8. If `mode == inference-only`: **download** latest `late_delivery_model.sav` (and deps) from previous workflow run artifact or Supabase Storage — document chosen strategy
9. Run `python jobs/run_inference.py`
10. Upload `artifacts/` as workflow artifacts (retention e.g. 30 days)
11. Optional: upload model to Supabase Storage for long-lived inference-only runs

### Permissions

- Workflow needs `contents: read` at minimum; use `secrets` for DB URL.
- Vercel’s PAT triggers **this** workflow; no extra token inside the workflow for that dispatch.

### Idempotency and failure recovery

| Failure | Action |
|---------|--------|
| ETL fails | Do not run train or inference; fix data/schema; re-run |
| Train fails | Do not deploy new `.sav`; keep previous artifact for inference |
| Inference fails | `order_predictions` may be stale; re-run `workflow_dispatch` with `inference-only` after fix |
| Partial upsert | Use transaction per batch or single transaction in `run_inference.py` |

---

## Local development

```bash
export DATABASE_URL="postgresql://..."   # Supabase session mode or pooler per Supabase docs
export ARTIFACTS_DIR="./artifacts"
mkdir -p artifacts
python jobs/etl_build_warehouse.py
python jobs/train_model.py
python jobs/run_inference.py
```

Use Supabase **local** CLI or a **dev project**; never commit `.env`.

---

## Assignment Part 2: CRISP-DM notebook — `is_fraud`

**Submission:** one `.ipynb` file per [PROJECT_CONTEXT.md](../PROJECT_CONTEXT.md) Part 2.

**Data source (pick one):**

- **A)** Local `shop.db` (SQLite) as in assignment — `sqlite3` or SQLAlchemy `sqlite://`.
- **B)** Supabase Postgres — read-only connection string; query `orders` and related tables.

**Target:** `orders.is_fraud` (binary classification). If the column is missing in a sample DB, note it in Business Understanding and use the assignment’s assumed schema.

### Notebook structure (required sections)

Use this **exact heading order** (or equivalent) so graders can scan:

1. **Business Understanding**  
   - Problem statement: detect fraudulent orders.  
   - Stakeholders / cost of false positives vs false negatives.  
   - Success criteria: e.g. maximize **PR-AUC** or **F1** at a fixed review budget; define **primary metric** explicitly.

2. **Data Understanding**  
   - Load from SQLite or Postgres; show **schema** (`orders` columns, `is_fraud` distribution).  
   - **Ch. 6-style** feature-level summaries: describe(), histograms, missing rates.  
   - **Ch. 8-style** relationships: correlation heatmap or pairwise plots for numeric features; cross-tabs for categoricals vs `is_fraud`.

3. **Data Preparation**  
   - **Ch. 2–4:** Handle missing values, outliers (document winsorize/drop rules).  
   - **Ch. 7:** Build a **sklearn `Pipeline`** (or `ColumnTransformer`) for preprocessing — **fit only on training split** after split.  
   - **Feature engineering:** e.g. customer-level aggregates, time-based features from `order_timestamp`, product/category rollups — **avoid leakage** (no future data in features for a row).  
   - Document train/validation/test split policy.

4. **Modeling**  
   - **Ch. 13:** Baseline (e.g. logistic regression) + at least one **Ch. 14** ensemble (**RandomForest** and/or **GradientBoosting** or **XGBoost** if available).  
   - Hyperparameter search optional but encouraged (small grid or random search with CV).  
   - **Comparison table:** model name, CV score, holdout metric.

5. **Evaluation**  
   - **Ch. 15:** Report on **holdout** set: confusion matrix, ROC curve, PR curve (important for imbalance), precision/recall/F1 at default threshold.  
   - **Threshold selection:** choose threshold by **F1**, **Youden’s J**, or **cost-weighted** rule — state explicitly.  
   - **Ch. 16:** Feature importance or coefficient summary + **feature selection** experiment (e.g. drop low-importance features, RFE, or L1) — compare before/after.

6. **Deployment**  
   - **Serialize** final model + preprocessor: `joblib.dump(pipeline, "fraud_model.sav")` (or sklearn `Pipeline` saved once).  
   - **Integration narrative:** how this would plug into Chapter 17’s pattern (batch job writes scores to `orders` or a `fraud_predictions` table; **not** inside Vercel request path). One short paragraph + optional pseudocode.

### Class imbalance

- Report `is_fraud` prevalence.  
- Use **class_weight** or **balanced** metrics; **do not** only report accuracy.  
- Prefer **PR-AUC** and **recall at fixed precision** if fraud is rare.

### Reproducibility checklist

| Item | Requirement |
|------|-------------|
| Random seeds | `random_state=42` (or fixed) for splits, sklearn, numpy |
| Split | Stratified `train_test_split` or stratified K-fold; **test set used once** for final numbers |
| Versions | Final cell: `print(sklearn.__version__)`, `pandas.__version__`, Python version |
| Artifacts | Save `fraud_model.sav` path noted in notebook; optional `metrics.json` |

### Submission checklist (before upload)

- [ ] Every CRISP-DM phase has **narrative + code + results** (not only code).  
- [ ] Leakage explicitly checked (time-based split if `order_timestamp` exists).  
- [ ] Holdout metrics clearly labeled — not CV scores presented as final test performance.  
- [ ] Final serialized model + deployment section present.  
- [ ] Notebook runs top-to-bottom with **Restart Kernel & Run All** (verify locally).

---

## Part 1 vs Part 2 (clarity)

| Deliverable | Artifact | Where |
|-------------|----------|--------|
| Part 1 web app | Next.js on Vercel | [WEB_APP_PLAN.md](WEB_APP_PLAN.md) |
| Part 1 scoring | GitHub Actions inference | This doc — `workflow_dispatch` |
| Part 2 fraud model | `.ipynb` notebook | This section — **not** required to match late-delivery features |

---

## Out of scope (unless you add later)

- Running sklearn inside Supabase Edge Functions.  
- Training inside Vercel serverless.

---

## Risks

- **Connection string exposure:** GitHub Encrypted Secrets only; rotate DB password if leaked.  
- **Artifact retention:** Default Actions artifacts expire — copy model to Storage for long-lived inference-only.  
- **Schema drift:** Migrations must land before job code expects new columns.  
- **Identifier leakage:** Dropping `order_id`/`customer_id` from training `X` for operational models.

---

## Cross-reference: shared contracts

- Priority-queue SQL and `order_predictions` columns: [WEB_APP_PLAN.md](WEB_APP_PLAN.md).  
- `workflow_dispatch` **inputs** must match the YAML `workflow_dispatch.inputs` names (`mode`: `full` | `inference-only`).  
- Order of operations: app inserts order → inference upserts `order_predictions` → web app reads queue.
