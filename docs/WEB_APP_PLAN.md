# Web application plan (Vercel + Supabase)

This document is the **execution-ready** implementation plan for the **web app** workstream, derived from course Chapter 17 (especially §17.2, §17.8–17.9) and **assignment Part 1** in [PROJECT_CONTEXT.md](../PROJECT_CONTEXT.md). It pairs with [PIPELINE_PLAN.md](PIPELINE_PLAN.md) (operational ML jobs + Part 2 notebook).

## Goals

- Deliver the “Vibe Code App” behavior: select customer (no login), dashboard, place order, order history, late-delivery priority queue, and a **Run Scoring** control that kicks off ML scoring **without** embedding Python/sklearn in the Next.js runtime.
- Deploy the app on **Vercel** with **Supabase Postgres** as the system of record (replacing committed `shop.db` in production).
- Meet **Part 1** acceptance criteria verbatim: Select Customer, dashboard summaries, place order persisted to DB, order history, Late Delivery Priority Queue (top 50 by probability), Run Scoring that triggers the inference job and allows refreshing the queue.

## Scope vs course material

| Course assumption | This project |
|-------------------|--------------|
| Local SQLite `shop.db` with `better-sqlite3` | Supabase Postgres; access via `@supabase/supabase-js` on the **server** (Route Handlers / Server Actions / Server Components only for privileged writes) |
| `python jobs/run_inference.py` spawned from Node | **Not** on Vercel. Trigger [GitHub Actions](PIPELINE_PLAN.md) via `workflow_dispatch` (see [Run Scoring integration](#run-scoring-integration-github-rest-api)) |
| Single-machine deployment | Vercel (serverless) + Supabase cloud |

**Stack choice for this repo:** Next.js (App Router) on Vercel. (The course also mentions FastAPI/ASP.NET; if you switch stacks, keep the same DB contract and scoring trigger pattern.)

## End-to-end flow

```mermaid
flowchart LR
  User[User] --> WebApp[Next.js on Vercel]
  WebApp --> Supabase[(Supabase Postgres)]
  WebApp -->|"workflow_dispatch"| GHA[GitHub Actions]
  GHA -->|"inference or full pipeline"| Supabase
```

- The app **reads and writes** operational rows in Postgres (`customers`, `orders`, `order_items`, `products`).
- The app **does not** run training/inference Python; it dispatches CI and reads `order_predictions` after the job completes.

---

## Prerequisites

| Requirement | Notes |
|-------------|--------|
| Node.js | **20 LTS** or **22** (match Vercel default; pin in `package.json` `engines` if desired) |
| Package manager | **pnpm** or **npm** (pick one; document in repo root README) |
| Accounts | GitHub (repo + Actions), Supabase, Vercel |
| Repo layout | Monorepo with Next.js under `apps/web/` (see below) |

---

## Bootstrap sequence (new contributor)

Run from repository root after cloning.

1. **Install web dependencies**

   ```bash
   cd apps/web
   npm install
   # or: pnpm install
   ```

2. **Create Supabase project** (dashboard): note **Project URL** and **anon** + **service_role** keys.

3. **Apply migrations** from the repo (see [PIPELINE_PLAN.md](PIPELINE_PLAN.md) for `supabase/migrations/`). Use Supabase CLI or SQL Editor:

   ```bash
   # If using Supabase CLI linked to project:
   supabase db push
   # or run migration SQL files manually in SQL Editor
   ```

4. **Seed dev data** (SQL seed script or `supabase/seed.sql`): enough `customers`, `products`, and optional `orders` so pages are non-empty. Production uses migrations + controlled seed or import.

5. **Configure local env** — create `apps/web/.env.local` (gitignored):

   | Variable | Purpose |
   |----------|---------|
   | `NEXT_PUBLIC_SUPABASE_URL` | Supabase project URL |
   | `NEXT_PUBLIC_SUPABASE_ANON_KEY` | Anon key (browser + server) |
   | `SUPABASE_SERVICE_ROLE_KEY` | Server-only; use only in Route Handlers/Server Actions if RLS blocks required writes |
   | `GITHUB_TOKEN` | Server-only; PAT with `workflow` scope to dispatch workflows |
   | `GITHUB_REPO` | `owner/repo` |
   | `GITHUB_WORKFLOW_FILE` | e.g. `pipeline.yml` (file name under `.github/workflows/`) |
   | `GITHUB_REF` | Optional; default `main` — branch/ref for dispatch body |
   | `CUSTOMER_COOKIE_NAME` | Optional; default e.g. `selected_customer_id` |

6. **Run dev server**

   ```bash
   cd apps/web
   npm run dev
   ```

7. **Vercel**: Import repo; set **Root Directory** to `apps/web`; paste the same env vars (Production + Preview as needed).

---

## Monorepo file map (minimal `apps/web`)

Use App Router. Suggested layout:

```text
apps/web/
  package.json
  next.config.ts
  .env.local                 # local only; not committed
  app/
    layout.tsx               # nav: Select Customer, Dashboard, Place Order, Order History, Warehouse Priority, Run Scoring
    page.tsx                 # redirect to /select-customer or /dashboard
    select-customer/page.tsx
    dashboard/page.tsx
    place-order/page.tsx
    orders/page.tsx
    orders/[order_id]/page.tsx
    warehouse/priority/page.tsx
    scoring/page.tsx         # Run Scoring UI (or name /run-scoring — pick one and use consistently)
    debug/schema/page.tsx    # NODE_ENV === 'development' only
  middleware.ts              # optional: cookie checks for protected routes
  lib/
    supabase/
      server.ts              # createServerClient / service role helper
    cookies.ts               # read/write httpOnly customer cookie
    github-dispatch.ts       # POST workflow_dispatch
```

Add `README.md` in `apps/web` with install/run/deploy one-liners.

---

## Schema and migrations handoff

The web app **must not** create ad-hoc tables in production. **Authoritative DDL** lives in `supabase/migrations/` (see [PIPELINE_PLAN.md](PIPELINE_PLAN.md)).

### Tables required before the app works

| Table | Purpose |
|-------|---------|
| `customers` | `customer_id`, `first_name`, `last_name`, `email`, `birthdate` (and any columns your pipeline/joins need) |
| `orders` | `order_id`, `customer_id`, `order_timestamp`, `fulfilled`, `total_value`, `num_items`, `avg_weight`, label column(s) for training in pipeline only |
| `order_items` | Line items: `order_id`, `product_id`, `quantity`, `price`/`unit_price` (match your migration names) |
| `products` | `product_id`, `product_name`, `price`, etc. |
| `order_predictions` | `order_id` PK, `late_delivery_probability`, `predicted_late_delivery`, `prediction_timestamp` |

**Priority queue** uses an `INNER JOIN` on `order_predictions`. Orders with **no row yet** in `order_predictions` will **not** appear until inference runs — document this in the warehouse page copy.

### RLS

- If **RLS is enabled**, add policies so the **anon** role can `SELECT`/`INSERT`/`UPDATE` what the app needs **or** restrict all DB access to server routes using **service role** (never expose service role to the client).

---

## Session UX (“act as customer”)

- On customer selection, set **`httpOnly`**, **`Secure`** (production), **`SameSite=Lax`** cookie storing `customer_id` (name: `CUSTOMER_COOKIE_NAME` or default `selected_customer_id`).
- **Protected routes** (require cookie): `/dashboard`, `/place-order`, `/orders`, `/orders/[order_id]`.
- **Public or special**: `/select-customer`, `/warehouse/priority`, `/scoring` (your choice: allow viewing queue without customer — course implies global warehouse view).
- Show a **small banner** on every page with current customer name when cookie is set (§17.9).

---

## Route-by-route implementation checklist

Align with §17.8–17.9 prompts. For each route, implement server-side data access only.

### `/select-customer`

| Item | Acceptance |
|------|------------|
| Query | `customer_id`, `first_name`, `last_name`, `email` from `customers` |
| UX | Searchable list or dropdown |
| Action | On select: set cookie, redirect to `/dashboard` |
| Error | Empty table: show message and link to seed data docs |

### `/dashboard`

| Item | Acceptance |
|------|------------|
| Guard | No cookie → redirect `/select-customer` |
| Data | Customer name, email; count of orders; sum `total_value`; last **5** orders (`order_id`, `order_timestamp`, `fulfilled`, `total_value`) |

### `/place-order`

| Item | Acceptance |
|------|------------|
| Guard | No cookie → redirect `/select-customer` |
| Read | `products`: id, name, price |
| Write | **Transaction**: insert `orders` (`fulfilled = 0`, `order_timestamp` = now), insert `order_items`, set `orders.total_value` = sum of line totals |
| After | Redirect to `/orders` with success flash/query param |

### `/orders`

| Item | Acceptance |
|------|------------|
| Guard | No cookie → redirect |
| Table | All orders for `customer_id`: `order_id`, `order_timestamp`, `fulfilled`, `total_value` |

### `/orders/[order_id]`

| Item | Acceptance |
|------|------------|
| Guard | No cookie → redirect; verify order belongs to selected customer |
| Detail | Line items: product name, quantity, unit price, line total |

### `/warehouse/priority`

| Item | Acceptance |
|------|------------|
| SQL | Use [Priority queue SQL](#priority-queue-sql-postgres) (top **50**, unfulfilled, join `order_predictions`) |
| UX | Short paragraph explaining the queue; table readable on mobile |
| Empty | Explain that predictions appear after scoring |

### `/scoring` (recommended single name)

| Item | Acceptance |
|------|------------|
| UI | Button “Run Scoring” |
| Server | Calls GitHub `workflow_dispatch` ([below](#run-scoring-integration-github-rest-api)) |
| Feedback | Success/failure, timestamp, link to Actions run if available; **do not** block until predictions exist |
| Copy | Explain async delay; link to `/warehouse/priority` |

### `/debug/schema` (development only)

| Item | Acceptance |
|------|------------|
| Guard | `process.env.NODE_ENV === 'development'` or env flag; **404** in production |

---

## Priority queue SQL (Postgres)

```sql
SELECT
  o.order_id,
  o.order_timestamp,
  o.total_value,
  o.fulfilled,
  c.customer_id,
  c.first_name || ' ' || c.last_name AS customer_name,
  p.late_delivery_probability,
  p.predicted_late_delivery,
  p.prediction_timestamp
FROM orders o
JOIN customers c ON c.customer_id = o.customer_id
JOIN order_predictions p ON p.order_id = o.order_id
WHERE o.fulfilled = 0
ORDER BY p.late_delivery_probability DESC, o.order_timestamp ASC
LIMIT 50;
```

---

## Run Scoring integration (GitHub REST API)

**Why:** Vercel cannot reliably run `python jobs/run_inference.py` in-process.

### API contract

- **Method:** `POST`
- **URL:** `https://api.github.com/repos/{owner}/{repo}/actions/workflows/{workflow_id}/dispatches`
- **Headers:** `Authorization: Bearer {GITHUB_TOKEN}`, `Accept: application/vnd.github+json`, `X-GitHub-Api-Version: 2022-11-28`
- **Body (example):**

```json
{
  "ref": "main",
  "inputs": {
    "mode": "inference-only"
  }
}
```

- **`workflow_id`:** numeric id **or** workflow **filename** (e.g. `pipeline.yml`) per GitHub API docs.
- **`ref`:** branch or tag (use `GITHUB_REF` env, default `main`).

### Server route behavior

1. Validate method `POST` (if using Route Handler).
2. Call GitHub API with server-only `GITHUB_TOKEN`.
3. On **202 Accepted**: return JSON `{ ok: true, dispatchedAt: ISO8601, message: "Workflow dispatched" }` and optionally poll `GET /repos/{owner}/{repo}/actions/runs?per_page=1` for `html_url` (careful with rate limits).
4. On error: return `{ ok: false, error: "safe message" }` — **never** return token or raw upstream body to the client.
5. **Timeout:** use `fetch` with `AbortSignal.timeout(15000)` (or similar); GitHub may be slow; show “dispatch submitted” even if link fetch fails.

### UX states

| State | UI |
|-------|-----|
| Idle | Button enabled |
| Dispatching | Button disabled, spinner |
| Dispatched | Success message + “Refresh priority queue in ~1–2 minutes” + optional link to Actions |
| Failed | Error message + retry |

### Rate limits and idempotency

- Disable button while request in flight.
- Each click = **new** workflow run (no deduplication).

---

## Environment matrix

| Variable | Local `.env.local` | Vercel Production | Vercel Preview |
|----------|-------------------|-------------------|----------------|
| `NEXT_PUBLIC_SUPABASE_URL` | Yes | Yes | Yes (preview project or branch DB) |
| `NEXT_PUBLIC_SUPABASE_ANON_KEY` | Yes | Yes | Yes |
| `SUPABASE_SERVICE_ROLE_KEY` | Optional | Optional | Optional |
| `GITHUB_TOKEN` | Optional (for local test) | Yes | Optional (use test repo or omit) |
| `GITHUB_REPO` | Yes | Yes | Yes |
| `GITHUB_WORKFLOW_FILE` | Yes | Yes | Yes |
| `GITHUB_REF` | Optional | Optional | Optional |

**Recommendation:** Use a **separate Supabase project** (or Supabase preview branch) for Preview deployments so test data never touches production.

---

## Deployment checklist (Vercel)

1. Supabase project created; migrations applied; RLS/policies verified.
2. Seed data for manual QA (customers, products).
3. GitHub Actions workflow exists and runs manually from Actions tab (`workflow_dispatch`).
4. PAT stored in Vercel with rights to trigger that workflow on the connected repo.
5. Vercel project: Root Directory = `apps/web`; env vars set; redeploy.
6. Smoke test production URL: all Part 1 flows + scoring dispatch.

---

## Part 1 verification (acceptance QA)

Map each bullet to a test:

| # | Requirement | Test |
|---|-------------|------|
| 1 | Select Customer (no login) | Open site → select customer → cookie set → land on dashboard |
| 2 | Customer dashboard | See name, email, counts, 5 recent orders |
| 3 | Place new order | Submit order → rows in `orders` + `order_items` → `total_value` correct |
| 4 | Order history | `/orders` lists orders; detail page shows line items |
| 5 | Late Delivery Priority Queue | `/warehouse/priority` shows up to 50 rows sorted by probability desc |
| 6 | Run Scoring | Click button → GitHub Actions run starts → after workflow completes, new/edited orders show predictions and appear in queue as expected |

---

## Out of scope (this document)

- **Part 2** fraud notebook — see [PIPELINE_PLAN.md](PIPELINE_PLAN.md).
- OAuth / signup / login.

---

## Risks

- **Async scoring:** Users may refresh before the workflow finishes; UI copy must set expectations.
- **Secrets:** Rotate `GITHUB_TOKEN` in Vercel when staff changes.
- **RLS misconfiguration:** Most common production break — test with anon key only in staging.
- **Join semantics:** Orders without predictions excluded from queue until first successful inference.

---

## Cross-reference: shared contracts

- Table/column names for `order_predictions` and priority-queue SQL must match [PIPELINE_PLAN.md](PIPELINE_PLAN.md).
- Order of operations: app inserts order → pipeline upserts `order_predictions` → priority queue reads predictions.
