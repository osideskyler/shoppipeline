A Simple but Realistic ML Deployment Architecture

**Project split (execution-ready plans):** [docs/WEB_APP_PLAN.md](docs/WEB_APP_PLAN.md) covers **Part 1** (Vercel + Supabase web app). [docs/PIPELINE_PLAN.md](docs/PIPELINE_PLAN.md) covers the operational ML jobs (GitHub Actions) and **Part 2** (CRISP-DM `is_fraud` notebook). The course text below remains the conceptual source.

In this chapter, “deployment” means connecting your model to a real application workflow: data flows into a live database, a scheduled training script rebuilds the model periodically, the model is saved to disk, and the application loads that saved model to make predictions on new records.

This design is intentionally simple: the training process reads directly from the same operational database used by the application. In production, many organizations insert an analytics layer (a warehouse or lakehouse) between the operational database and modeling, but this streamlined version is realistic for small teams and many early-stage products. This approach still allows for lightweight analytical copies of the data created via scheduled ETL without introducing full-scale infrastructure.
Core Components

    Application: collects inputs, writes new records, and requests predictions during user workflows.

    Operational database: the live system of record (for example, PostgreSQL, MySQL, SQL Server) storing application data.

    Periodic training script: a Python program that queries the database, cleans data, trains a model, evaluates it, and saves artifacts.

    Saved model file: a serialized artifact (for example, a .sav file) that the application can load for inference.

    Inference code path: application logic that loads the latest model and produces predictions for new inputs.

End-to-End Data Flow

    The application writes new transactions and events into the operational database.

    On a schedule (for example, nightly), a training script reads the latest data from the database.

    The script runs the same cleaning and feature engineering logic you used during modeling, rather than re-implementing transformations separately for training and inference.

    The script trains and evaluates a model, then saves the model artifact (and often a preprocessing artifact) to a known location.

    The application loads the newest saved model and uses it to generate predictions during normal workflows.



    Designing the End-to-End Pipeline

An end-to-end machine learning deployment pipeline is simply a structured way to turn the CRISP-DM process into executable code. Every stage you learned earlier—understanding data, preparing it, modeling, and evaluation—still exists. The difference is that these steps now run automatically and repeatedly.

Seen this way, deployment is not a new discipline. It is CRISP-DM operationalized.
Pipeline Stages

A well-designed pipeline breaks the workflow into clear, testable stages. Each stage should be implemented as a function or module that can be reused, logged, and debugged independently. In practice, early stages are often executed as a lightweight ETL process that prepares analytical-ready data for modeling.

    Data ingestion: Connect to the operational database, query relevant records, and load them into a working DataFrame. This step defines the snapshot of data used for training.

    Automated cleaning: Apply the same reusable cleaning functions developed earlier in the course (wrangling, dates, bins, missing data, outliers). No dataset-specific logic should appear beyond this stage.

    Feature engineering: Transform cleaned data into model-ready features, including encoding, scaling, and derived variables. These transformations must be identical during training and inference, ideally enforced through shared pipeline code.

    Model training: Fit the selected algorithm using the engineered features. This step mirrors traditional supervised learning and should include clear configuration of hyperparameters.

    Evaluation: Measure performance using a validation or holdout set. Metrics should be logged and compared over time to detect degradation or improvement.

    Model serialization: Save the trained model (and any required preprocessing objects) to disk in a standardized format such as .sav. This artifact is what the application will load for inference.

Why This Structure Matters

Separating the pipeline into stages enforces discipline. Each step has a single responsibility, which makes the system easier to test, modify, and explain.

Most deployment failures are not modeling failures—they are pipeline failures. Clear boundaries and reusable components reduce the risk of data leakage, inconsistent preprocessing, and silent behavior changes.
CRISP-DM Turned Into Code

If this structure feels familiar, it should. The pipeline maps directly to CRISP-DM:

    Business understanding → defining the prediction task and evaluation criteria

    Data understanding → ingestion and basic validation

    Data preparation → automated cleaning and feature engineering

    Modeling → training and tuning

    Evaluation → metric computation and comparison

    Deployment → serialization and integration with the application

The core insight is simple but powerful: deployment does not replace analytics fundamentals—it forces you to apply them consistently, every time the pipeline runs.


Skip to main content
Skip to book tools
MyEducator Home Page

    Course
    Skyler Smith 

Title Page

    17.1: Introduction
    17.2: Deployment Architecture
    17.3: End-to-End Pipeline
    17.4: ETL
    17.5: Training
    17.6: Inference
    17.7: Scheduled Jobs
    17.8: Vibe Code Priority Queue
    17.9: Vibe Code App
    17.10: Practice
    17.11: Assignment

Previous Page
Next Page
17.4 ETL

In real-world systems, machine learning models are rarely trained directly on live operational databases. Instead, data is extracted, transformed, and loaded (ETL) into a separate analytical store that is optimized for modeling.

In this chapter, we simulate that production pattern using two SQLite databases:
Shop.db

    shop.db — the live operational database used by the application

    warehouse.db — a denormalized analytical database used for modeling

This separation reinforces an important deployment principle: models should train on stable, well-structured data, not directly on transactional tables. The ETL process can be run repeatedly on a schedule, producing the same analytical output given the same source data.
What This ETL Script Does

The ETL process in this section performs four core steps:

    Extract relevant tables from the operational database

    Join and denormalize the data into a single modeling table

    Perform light, repeatable cleaning and feature construction

    Load the result into a separate SQLite database

All dataset-specific logic remains here. Downstream modeling code will assume that the data is already clean, consistent, and modeling-ready.
Extract and Join Operational Data

We begin by connecting to the operational database and loading the tables needed for predicting late delivery.

      import sqlite3
      import pandas as pd

      # Connect to operational database
      conn = sqlite3.connect("shop.db")

      # Load core tables
      orders = pd.read_sql("SELECT * FROM orders", conn)
      customers = pd.read_sql("SELECT * FROM customers", conn)
      order_items = pd.read_sql("SELECT * FROM order_items", conn)
      products = pd.read_sql("SELECT * FROM products", conn)

      conn.close()

      print(orders.shape, customers.shape, order_items.shape, products.shape)
      

At this stage, the data is highly normalized and not suitable for modeling. Our goal is to collapse these tables into one row per order.
Denormalize to One Row per Order

We first aggregate order-level features from the order items table.

      # Aggregate order items
      order_item_features = (
        order_items
          .merge(products, on="product_id", how="left")
          .groupby("order_id")
          .agg(
            num_items=("quantity", "sum"),
            avg_price=("price", "mean"),
            total_value=("price", "sum"),
            avg_weight=("weight", "mean")
          )
          .reset_index()
      )

      order_item_features.head()
      

Next, we join customers, orders, and aggregated item features into a single table.

      # Join everything into one modeling table
      df = (
        orders
          .merge(customers, on="customer_id", how="left")
          .merge(order_item_features, on="order_id", how="left")
      )

      df.head()
      

Feature Engineering for Late Delivery

We now create a small number of transparent features that plausibly influence delivery delays. These features are deterministic and reproducible, making them safe to use in both training and inference.

      # Convert dates
      df["order_date"] = pd.to_datetime(df["order_date"])
      df["ship_date"] = pd.to_datetime(df["ship_date"])

      # Delivery time (used only to define the label)
      df["delivery_days"] = (df["ship_date"] - df["order_date"]).dt.days

      # Customer age
      df["birthdate"] = pd.to_datetime(df["birthdate"])
      df["customer_age"] = (df["order_date"] - df["birthdate"]).dt.days // 365

      # Historical order volume per customer
      df["customer_order_count"] = (
        df.groupby("customer_id")["order_id"]
          .transform("count")
      )

      df[[
        "num_items",
        "total_value",
        "avg_weight",
        "customer_age",
        "customer_order_count"
      ]].describe()
      

Notice that no model logic appears here. This script constructs features and labels only; learning happens later.
Define the Modeling Target

For this chapter, we predict whether an order is delivered late using a simple business rule.

      # Define target: late delivery (1 = late, 0 = on time)
      df["late_delivery"] = (df["delivery_days"] > 5).astype(int)

      df["late_delivery"].value_counts(normalize=True)
      

The variable delivery_days is used only to construct the label and is intentionally excluded from modeling features to avoid data leakage.
Load into the Analytical Database

Finally, we write the denormalized dataset into a separate SQLite database used exclusively for modeling.

      # Connect to analytical database
      warehouse_conn = sqlite3.connect("warehouse.db")

      # Write modeling table
      df.to_sql(
        "fact_orders_ml",
        warehouse_conn,
        if_exists="replace",
        index=False
      )

      warehouse_conn.close()

      print("warehouse.db created with table: fact_orders_ml")
      

Key Takeaways

This ETL step turns raw application data into a stable analytical asset.

Once created, warehouse.db becomes the sole data source for training and evaluation, forming a clear contract between data engineering and modeling.

This mirrors real deployment pipelines: operational systems feed analytics systems, which feed models.

In the next section, you will build a training pipeline that assumes this data already exists and focuses entirely on modeling.
Copyright © 2026 MyEducator. All rights reserved.



Skip to main content
Skip to book tools
MyEducator Home Page

    Course
    Skyler Smith 

Title Page

    17.1: Introduction
    17.2: Deployment Architecture
    17.3: End-to-End Pipeline
    17.4: ETL
    17.5: Training
    17.6: Inference
    17.7: Scheduled Jobs
    17.8: Vibe Code Priority Queue
    17.9: Vibe Code App
    17.10: Practice
    17.11: Assignment

Previous Page
Next Page
17.5 Training

With the ETL pipeline complete, we can now focus entirely on model training. At this stage, the problem looks like any other supervised learning task you have seen earlier in this course.

This separation is intentional. The training code assumes that data cleaning and feature construction have already been handled upstream in the warehouse build step and does not reach back into the operational database.
Load the Modeling Data

We begin by loading the denormalized modeling table from the analytical database (the warehouse SQLite file). Each row represents one order, with engineered features and a labeled target.

      import sqlite3
      import pandas as pd

      conn = sqlite3.connect("warehouse.db")

      # Load the modeling table created by the ETL step
      df = pd.read_sql("SELECT * FROM fact_orders_ml", conn)
      conn.close()

      print(df.shape)
      df.head()
      

Select Features and Target

We explicitly define the columns used for modeling. This makes the pipeline transparent and ensures the same features are used during both training and inference.

      from sklearn.model_selection import train_test_split

      label_col = "late_delivery"

      feature_cols = [
        "num_items",
        "total_value",
        "avg_weight",
        "customer_age",
        "customer_order_count"
      ]

      X = df[feature_cols]
      y = df[label_col].astype(int)

      X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=0.25,
        random_state=42,
        stratify=y
      )

      X_train.shape, X_test.shape
      

Notice what is missing here: we do not perform ad-hoc cleaning or feature creation inside the training step. That work belongs in ETL so that training remains consistent, repeatable, and auditable.
Build a Training Pipeline

We now introduce scikit-learn’s Pipeline object. A pipeline packages preprocessing and the model into a single unit that can be saved to disk and reused during inference.

This is a deployment best practice: the exact same transformations must be applied at training time and prediction time.

      from sklearn.pipeline import Pipeline
      from sklearn.impute import SimpleImputer
      from sklearn.preprocessing import StandardScaler
      from sklearn.linear_model import LogisticRegression

      pipeline = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
        ("model", LogisticRegression(max_iter=1000))
      ])

      pipeline
      

Train the Model

Training becomes a single method call. The pipeline learns both preprocessing parameters (imputation values and scaling parameters) and the model weights.

      pipeline.fit(X_train, y_train)
      

Evaluate Performance

Before saving the model, evaluate on unseen data. Even in deployment contexts, this remains standard supervised learning: test sets still matter.

      from sklearn.metrics import classification_report, accuracy_score, f1_score, roc_auc_score

      y_pred = pipeline.predict(X_test)
      y_prob = pipeline.predict_proba(X_test)[:, 1]

      accuracy = accuracy_score(y_test, y_pred)
      f1 = f1_score(y_test, y_pred)
      roc_auc = roc_auc_score(y_test, y_prob)

      report = classification_report(y_test, y_pred, output_dict=True)

      accuracy, f1, roc_auc
      

In production systems, these metrics should always be recorded alongside the model so performance can be compared across retraining runs.
Save the Model Artifact

A trained model is just a file. We serialize the entire pipeline using joblib, which preserves preprocessing and modeling logic together.

      import joblib

      joblib.dump(pipeline, "late_delivery_model.sav")
      

This single file can now be loaded by any Python process for inference. That is why we say: Your model is a file.
Save Metrics and Metadata

Production models should always be accompanied by metadata (training context) and metrics (evaluation results). These files make the model auditable, traceable, and reproducible.

      import json
      from datetime import datetime

      model_version = "1.0.0"

      metadata = {
        "model_name": "late_delivery_pipeline",
        "model_version": model_version,
        "trained_at_utc": datetime.utcnow().isoformat(),
        "warehouse_table": "fact_orders_ml",
        "num_training_rows": int(X_train.shape[0]),
        "num_test_rows": int(X_test.shape[0]),
        "features": feature_cols
      }

      metrics = {
        "accuracy": float(accuracy),
        "f1": float(f1),
        "roc_auc": float(roc_auc),
        "classification_report": report
      }

      with open("model_metadata.json", "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)

      with open("metrics.json", "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)
      

What Gets Deployed

In this architecture, deployment means the application can reliably access the following artifacts:

    late_delivery_model.sav — the trained pipeline (preprocessing + model)

    model_metadata.json — version, timestamp, row counts, and feature list

    metrics.json — evaluation metrics and classification report

The scheduler may retrain this model on a schedule, but the application does not retrain. The application simply loads the latest model file or consumes predictions written back to the database.
Key Idea

Once the ETL step produces a consistent modeling table, training becomes fully repeatable and automatable.

Your model is a file.

In the next section, you will load this saved pipeline, generate late-delivery probabilities for live orders, and write predictions back into the operational database to support a warehouse priority workflow.
Copyright © 2026 MyEducator. All rights reserved.



Skip to main content
Skip to book tools
MyEducator Home Page

    Course
    Skyler Smith 

Title Page

    17.1: Introduction
    17.2: Deployment Architecture
    17.3: End-to-End Pipeline
    17.4: ETL
    17.5: Training
    17.6: Inference
    17.7: Scheduled Jobs
    17.8: Vibe Code Priority Queue
    17.9: Vibe Code App
    17.10: Practice
    17.11: Assignment

Previous Page
Next Page
17.6 Inference

Once a model has been trained and saved, deployment shifts from learning to prediction. This phase is called inference.

Inference does not involve training, gradients, or optimization. The model is loaded from disk and used to generate predictions on new data.
Load the Trained Model

We begin by loading the serialized model artifact produced during training.

      import joblib

      model = joblib.load("late_delivery_model.sav")
      model
      

This object contains both preprocessing steps and the trained classifier.
Load New Orders from the Operational Database

Predictions are generated on live operational data, not the analytical warehouse.

      import sqlite3
      import pandas as pd

      conn = sqlite3.connect("shop.db")

      query = """
      SELECT
        o.order_id,
        o.num_items,
        o.total_value,
        o.avg_weight,
        o.order_date,
        c.birthdate,
        c.customer_id
      FROM orders o
      JOIN customers c ON o.customer_id = c.customer_id
      WHERE o.fulfilled = 0
      """

      df_live = pd.read_sql(query, conn)
      df_live.head()
      

These orders have not yet been fulfilled and may benefit from prioritization.
Feature Engineering at Inference Time

Inference must apply the same feature logic used during training. In production systems, this logic should be shared code imported by both training and inference scripts.

      from datetime import datetime

      # Customer age (consistent with ETL logic)
      df_live["birthdate"] = pd.to_datetime(df_live["birthdate"])
      df_live["order_date"] = pd.to_datetime(df_live["order_date"])
      df_live["customer_age"] = (
        (df_live["order_date"] - df_live["birthdate"]).dt.days // 365
      )

      # Historical order count per customer
      order_counts = (
        df_live.groupby("customer_id")["order_id"]
          .transform("count")
      )

      df_live["customer_order_count"] = order_counts

      feature_cols = [
        "num_items",
        "total_value",
        "avg_weight",
        "customer_age",
        "customer_order_count"
      ]

      X_live = df_live[feature_cols]
      

This step reinforces why pipelines and shared feature logic are critical in deployment.
Generate Predictions

We now use the trained model to predict late delivery risk.

      df_live["late_delivery_prob"] = model.predict_proba(X_live)[:, 1]
      df_live["late_delivery_pred"] = model.predict(X_live)

      df_live[["order_id", "late_delivery_prob", "late_delivery_pred"]].head()
      

Probabilities are often more useful than binary predictions for operational decision-making.
Write Predictions Back to the Operational Database

Predictions become most valuable when written back into systems that drive action.

      cursor = conn.cursor()

      cursor.execute("""
      CREATE TABLE IF NOT EXISTS order_predictions (
        order_id INTEGER PRIMARY KEY,
        late_delivery_probability REAL,
        predicted_late_delivery INTEGER,
        prediction_timestamp TEXT
      )
      """)

      rows = [
        (
          int(row.order_id),
          float(row.late_delivery_prob),
          int(row.late_delivery_pred),
          datetime.utcnow().isoformat()
        )
        for row in df_live.itertuples()
      ]

      cursor.executemany("""
      INSERT OR REPLACE INTO order_predictions
      (order_id, late_delivery_probability, predicted_late_delivery, prediction_timestamp)
      VALUES (?, ?, ?, ?)
      """, rows)

      conn.commit()
      conn.close()
      

The operational database now contains model output alongside transactional data.
Using Predictions in the Application

At this point, the web application does not need to know anything about machine learning.

It simply queries a table that already contains predictions.

      SELECT *
      FROM order_predictions
      ORDER BY late_delivery_probability DESC;
      

This enables a warehouse dashboard to prioritize orders most likely to be delayed.
Key Deployment Pattern

    Models are trained offline

    Predictions are written into operational systems

    Applications consume predictions like any other data

This pattern avoids embedding ML logic directly into application code.
Key Idea

Inference is not about intelligence. It is about integration.

A deployed model is useful only when its predictions influence real decisions.

In the final section, we will reflect on how this pipeline mirrors real-world deployment—and when simpler solutions are preferable.
Copyright © 2026 MyEducator. All rights reserved.



Skip to main content
Skip to book tools
MyEducator Home Page

    Course
    Skyler Smith 

Title Page

    17.1: Introduction
    17.2: Deployment Architecture
    17.3: End-to-End Pipeline
    17.4: ETL
    17.5: Training
    17.6: Inference
    17.7: Scheduled Jobs
    17.8: Vibe Code Priority Queue
    17.9: Vibe Code App
    17.10: Practice
    17.11: Assignment

Previous Page
Next Page
17.7 Scheduled Jobs

So far, you have developed the pipeline in notebooks so you can experiment, inspect intermediate outputs, and debug quickly. In real deployments, however, these same steps must run automatically on a schedule.

In this chapter, we will convert the core logic into a small set of Python scripts (.py files). These scripts will be executed in a repeating cycle:

    ETL creates a denormalized modeling table in a separate SQLite warehouse file.

    Training trains a model from the warehouse table, saves the model file, and saves metadata and metrics.

    Inference loads the saved model and writes predictions back into the operational database for the application to use.

This structure helps you see the difference between analytics work (in notebooks) and production work (scheduled jobs). Each job is reusable code that can be run manually for debugging or run automatically for deployment.
Project Folder Layout

Create a folder for your project with the following structure:

      project/
        data/
          shop.db
          warehouse.db
        artifacts/
          late_delivery_model.sav
          model_metadata.json
          metrics.json
        jobs/
          config.py
          utils_db.py
          etl_build_warehouse.py
          train_model.py
          run_inference.py
      

The data folder holds your operational database (shop.db) and your simplified warehouse database (warehouse.db). The artifacts folder holds outputs produced by training.
Shared Configuration

All jobs should agree on paths and filenames. Put shared paths in one place, and make sure the artifacts folder exists before saving outputs.

      # jobs/config.py
      from pathlib import Path

      PROJECT_ROOT = Path(__file__).resolve().parents[1]

      DATA_DIR = PROJECT_ROOT / "data"
      ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"

      OP_DB_PATH = DATA_DIR / "shop.db"
      WH_DB_PATH = DATA_DIR / "warehouse.db"

      MODEL_PATH = ARTIFACTS_DIR / "late_delivery_model.sav"
      MODEL_METADATA_PATH = ARTIFACTS_DIR / "model_metadata.json"
      METRICS_PATH = ARTIFACTS_DIR / "metrics.json"
      

Database Utilities

These helpers keep database code consistent across ETL, training, and inference.

      # jobs/utils_db.py
      import sqlite3
      from contextlib import contextmanager

      @contextmanager
      def sqlite_conn(db_path):
        conn = sqlite3.connect(str(db_path))
        try:
          yield conn
        finally:
          conn.close()

      def ensure_predictions_table(conn):
        cur = conn.cursor()
        cur.execute("""
        CREATE TABLE IF NOT EXISTS order_predictions (
          order_id INTEGER PRIMARY KEY,
          late_delivery_probability REAL,
          predicted_late_delivery INTEGER,
          prediction_timestamp TEXT
        )
        """)
        conn.commit()
      

Job 1: ETL to Build the Warehouse

This job reads operational tables and writes a denormalized modeling table into a separate SQLite database (warehouse.db). If your table or column names differ, adjust the SQL query so it matches your shop.db schema.

      # jobs/etl_build_warehouse.py
      import pandas as pd
      from datetime import datetime
      from config import OP_DB_PATH, WH_DB_PATH
      from utils_db import sqlite_conn

      def build_modeling_table():
        with sqlite_conn(OP_DB_PATH) as conn:
          query = """
          SELECT
            o.order_id,
            o.customer_id,
            o.num_items,
            o.total_value,
            o.avg_weight,
            o.order_timestamp,
            o.late_delivery AS label_late_delivery,
            c.gender,
            c.birthdate
          FROM orders o
          JOIN customers c ON o.customer_id = c.customer_id
          """
          df = pd.read_sql(query, conn)

        df["order_timestamp"] = pd.to_datetime(df["order_timestamp"], errors="coerce")
        df["birthdate"] = pd.to_datetime(df["birthdate"], errors="coerce")

        # Feature engineering kept simple and repeatable
        now_year = datetime.now().year
        df["customer_age"] = now_year - df["birthdate"].dt.year

        df["order_dow"] = df["order_timestamp"].dt.dayofweek
        df["order_month"] = df["order_timestamp"].dt.month

        modeling_cols = [
          "order_id",
          "customer_id",
          "num_items",
          "total_value",
          "avg_weight",
          "customer_age",
          "order_dow",
          "order_month",
          "label_late_delivery"
        ]

        df_model = df[modeling_cols].dropna(subset=["label_late_delivery"])

        with sqlite_conn(WH_DB_PATH) as wh_conn:
          df_model.to_sql("modeling_orders", wh_conn, if_exists="replace", index=False)

        return len(df_model)

      if __name__ == "__main__":
        row_count = build_modeling_table()
        print(f"Warehouse updated. modeling_orders rows: {row_count}")
      

Job 2: Train the Model and Save Artifacts

This job trains the model from the warehouse table and writes three outputs to disk:

    late_delivery_model.sav (the trained model file)

    model_metadata.json (version, timestamp, row counts, feature list)

    metrics.json (evaluation metrics)

      # jobs/train_model.py
      import json
      from datetime import datetime
      import pandas as pd
      import joblib

      from sklearn.model_selection import train_test_split
      from sklearn.pipeline import Pipeline
      from sklearn.compose import ColumnTransformer
      from sklearn.preprocessing import OneHotEncoder
      from sklearn.impute import SimpleImputer
      from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
      from sklearn.linear_model import LogisticRegression

      from config import WH_DB_PATH, ARTIFACTS_DIR, MODEL_PATH, MODEL_METADATA_PATH, METRICS_PATH
      from utils_db import sqlite_conn

      MODEL_VERSION = "1.0.0"

      def train_and_save():
        with sqlite_conn(WH_DB_PATH) as conn:
          df = pd.read_sql("SELECT * FROM modeling_orders", conn)

        label_col = "label_late_delivery"

        feature_cols = [c for c in df.columns if c != label_col]
        X = df[feature_cols]
        y = df[label_col].astype(int)

        X_train, X_test, y_train, y_test = train_test_split(
          X, y, test_size=0.2, random_state=42, stratify=y
        )

        numeric_features = ["num_items", "total_value", "avg_weight", "customer_age", "order_dow", "order_month"]
        categorical_features = []

        numeric_pipe = Pipeline(steps=[
          ("imputer", SimpleImputer(strategy="median"))
        ])

        categorical_pipe = Pipeline(steps=[
          ("imputer", SimpleImputer(strategy="most_frequent")),
          ("onehot", OneHotEncoder(handle_unknown="ignore"))
        ])

        preprocessor = ColumnTransformer(
          transformers=[
            ("num", numeric_pipe, numeric_features),
            ("cat", categorical_pipe, categorical_features)
          ],
          remainder="drop"
        )

        clf = LogisticRegression(max_iter=500)

        model = Pipeline(steps=[
          ("prep", preprocessor),
          ("clf", clf)
        ])

        model.fit(X_train, y_train)

        y_pred = model.predict(X_test)
        y_prob = model.predict_proba(X_test)[:, 1]

        metrics = {
          "accuracy": float(accuracy_score(y_test, y_pred)),
          "f1": float(f1_score(y_test, y_pred)),
          "roc_auc": float(roc_auc_score(y_test, y_prob)),
          "row_count_train": int(len(X_train)),
          "row_count_test": int(len(X_test))
        }

        ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)

        joblib.dump(model, str(MODEL_PATH))

        metadata = {
          "model_version": MODEL_VERSION,
          "trained_at_utc": datetime.utcnow().isoformat(),
          "feature_list": feature_cols,
          "label": label_col,
          "warehouse_table": "modeling_orders",
          "warehouse_rows": int(len(df))
        }

        with open(MODEL_METADATA_PATH, "w", encoding="utf-8") as f:
          json.dump(metadata, f, indent=2)

        with open(METRICS_PATH, "w", encoding="utf-8") as f:
          json.dump(metrics, f, indent=2)

        print("Training complete.")
        print(f"Saved model: {MODEL_PATH}")
        print(f"Saved metadata: {MODEL_METADATA_PATH}")
        print(f"Saved metrics: {METRICS_PATH}")

      if __name__ == "__main__":
        train_and_save()
      

Job 3: Run Inference and Write Predictions to shop.db

This job loads the latest saved model and generates predictions for unfulfilled orders. It then writes predictions to a dedicated table keyed by order_id.

      # jobs/run_inference.py
      import pandas as pd
      import joblib
      from datetime import datetime

      from config import OP_DB_PATH, MODEL_PATH
      from utils_db import sqlite_conn, ensure_predictions_table

      def run_inference():
        model = joblib.load(str(MODEL_PATH))

        with sqlite_conn(OP_DB_PATH) as conn:
          query = """
          SELECT
            o.order_id,
            o.num_items,
            o.total_value,
            o.avg_weight,
            o.order_timestamp,
            c.birthdate
          FROM orders o
          JOIN customers c ON o.customer_id = c.customer_id
          WHERE o.fulfilled = 0
          """
          df_live = pd.read_sql(query, conn)

        df_live["order_timestamp"] = pd.to_datetime(df_live["order_timestamp"], errors="coerce")
        df_live["birthdate"] = pd.to_datetime(df_live["birthdate"], errors="coerce")

        now_year = datetime.now().year
        df_live["customer_age"] = now_year - df_live["birthdate"].dt.year

        df_live["order_dow"] = df_live["order_timestamp"].dt.dayofweek
        df_live["order_month"] = df_live["order_timestamp"].dt.month

        X_live = df_live[["num_items", "total_value", "avg_weight", "customer_age", "order_dow", "order_month"]]

        probs = model.predict_proba(X_live)[:, 1]
        preds = model.predict(X_live)

        ts = datetime.utcnow().isoformat()
        out_rows = [(int(oid), float(p), int(yhat), ts) for oid, p, yhat in zip(df_live["order_id"], probs, preds)]

        with sqlite_conn(OP_DB_PATH) as conn:
          ensure_predictions_table(conn)
          cur = conn.cursor()
          cur.executemany("""
          INSERT OR REPLACE INTO order_predictions
          (order_id, late_delivery_probability, predicted_late_delivery, prediction_timestamp)
          VALUES (?, ?, ?, ?)
          """, out_rows)
          conn.commit()

        print(f"Inference complete. Predictions written: {len(out_rows)}")

      if __name__ == "__main__":
        run_inference()
      

How These Scripts Run Automatically

In production, these scripts are executed by a scheduler. The scheduler is not “AI.” It is simply a timed process that runs commands repeatedly.

A realistic schedule for this project could be:

    ETL runs every night (build modeling table)

    Training runs every night after ETL

    Inference runs every few minutes (keep predictions fresh)

Cron Scheduling Example (Mac or Linux)

Cron is a common scheduler on Unix-like systems. You edit your scheduled commands using:

      crontab -e
      

Cron runs in a minimal environment. Use absolute paths and, if you are using a virtual environment, activate it explicitly in the command.

      # Nightly ETL at 1:00am
      0 1 * * * cd /path/to/project && /path/to/venv/bin/python jobs/etl_build_warehouse.py >> logs/etl.log 2>&1

      # Nightly training at 1:10am
      10 1 * * * cd /path/to/project && /path/to/venv/bin/python jobs/train_model.py >> logs/train.log 2>&1

      # Inference every 5 minutes
      */5 * * * * cd /path/to/project && /path/to/venv/bin/python jobs/run_inference.py >> logs/infer.log 2>&1
      

In cron syntax, the five fields represent minute, hour, day-of-month, month, and day-of-week.
Windows Scheduling Option

On Windows, you can use Task Scheduler to run the same commands on a repeating trigger. The important concept is unchanged: a scheduler runs your scripts automatically at the times you define.
Alternative Scheduling for the Vibe-Coded App

Later, in the app-building section, you will see an additional scheduling option that can be easier for student projects: running scheduled jobs inside the application process using a lightweight job runner. This is useful for demos and learning, but OS-level scheduling is still the most reliable pattern.

    Node/JavaScript: node-cron (simple) or a background worker (more robust).

    Python: APScheduler (runs scheduled Python functions or commands).

    ASP.NET/C#: Quartz.NET or Hangfire (background jobs with dashboards).

Your web application does not retrain the model. Instead, it reads predictions written into shop.db and uses them to prioritize orders.

A simple “warehouse priority list” query can sort by late_delivery_probability descending and show the top orders to fulfill first.
Copyright © 2026 MyEducator. All rights reserved.



Skip to main content
Skip to book tools
MyEducator Home Page

    Course
    Skyler Smith 

Title Page

    17.1: Introduction
    17.2: Deployment Architecture
    17.3: End-to-End Pipeline
    17.4: ETL
    17.5: Training
    17.6: Inference
    17.7: Scheduled Jobs
    17.8: Vibe Code Priority Queue
    17.9: Vibe Code App
    17.10: Practice
    17.11: Assignment

Previous Page
Next Page
17.8 Vibe Code Priority Queue
What the App Needs

At this point, training produces a model file and metrics. In a production application, the next step is to turn predictions into an operational workflow feature. Here, that feature is a warehouse priority queue: orders with the highest predicted probability of late delivery rise to the top so the warehouse can process them first.

To keep the app simple, we treat the operational database as the system of record and write predictions back to it. The app then reads a single query (or a database view, if you choose to create one) to display the priority queue. The key deployment idea is that the app does not run machine learning code—it just reads predictions like any other table.
Single Query the App Uses

The app can use the following SQL query to return a prioritized list of orders. This query assumes you have a table named order_predictions keyed by order_id with columns late_delivery_probability, predicted_late_delivery, and prediction_timestamp.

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
      JOIN customers c
        ON c.customer_id = o.customer_id
      JOIN order_predictions p
        ON p.order_id = o.order_id
      WHERE o.fulfilled = 0
      ORDER BY
        p.late_delivery_probability DESC,
        o.order_timestamp ASC
      LIMIT 50;
      

Operationally, this becomes the “next orders to pull” list. The only thing the UI must do is run this query and render the result in a table.
Using Cursor to Build the UI Feature

You will use Cursor (Education) to generate most of the application scaffolding. Your job is to provide the AI agent with clear requirements and a stable database contract. Use one of the three stacks below, based on your prior coding experience.

    If you have little or no web development background, use the JavaScript stack (Next.js) for the most guided path.

    If you are strongest in Python, use the Python stack (FastAPI) to keep everything in one language.

    If you have C# experience, use the ASP.NET stack (minimal APIs or MVC) for a professional enterprise-style pattern.

AI Prompts Students Can Paste

Pick one prompt below and paste it into Cursor (or Claude Code). After the agent generates code, you will run the app, validate the priority page loads, and confirm it returns the same rows as the SQL query above.

Option A: JavaScript (Next.js) Prompt

      You are building a small student project web app using Next.js (App Router) and a SQLite database named "shop.db".
      Requirements:
      1. Create a page at /warehouse/priority that displays a "Late Delivery Priority Queue" table.
      2. The page must run this SQL query against shop.db and render the results:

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

      3. Use a lightweight SQLite library for Node (better-sqlite3 preferred).
      4. Create a simple layout with a header, a short explanatory paragraph, and a table (sortable columns optional).
      5. Include minimal styling (clean, readable). No authentication required.

      Deliverables:
      - All code changes needed in the Next.js project
      - Any install commands (npm) and how to run
      - A short note explaining where shop.db should be located in the repo
      

Option B: Python (FastAPI) Prompt

      You are building a small student project web app using Python FastAPI and Jinja2 templates with a SQLite database named "shop.db".
      Requirements:
      1. Create a route GET /warehouse/priority that renders an HTML page titled "Late Delivery Priority Queue".
      2. The route must run this SQL query against shop.db and render the results in an HTML table:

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

      3. Use the built-in sqlite3 module (no ORM).
      4. Provide minimal styling and a clean table layout.
      5. Include instructions to run with uvicorn.

      Deliverables:
      - Project structure (main.py, templates, static if needed)
      - pip install commands
      - How to run and where to place shop.db
      

Option C: ASP.NET/C# Prompt

      You are building a small student project web app using ASP.NET Core (minimal API or MVC) and SQLite database "shop.db".
      Requirements:
      1. Create an endpoint /warehouse/priority that returns an HTML page titled "Late Delivery Priority Queue".
      2. The endpoint must run this SQL query against shop.db and render results in a table:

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

      3. Use Microsoft.Data.Sqlite to query (no Entity Framework required).
      4. Provide minimal CSS styling and clear layout.
      5. Provide commands to run locally (dotnet run) and where shop.db should live.

      Deliverables:
      - Full code changes (Program.cs plus any views/templates if used)
      - NuGet package install commands
      - Run instructions
      

What to Check

    The page loads without errors and the table renders.

    The top rows have the highest late_delivery_probability.

    The result matches running the same SQL directly in a SQLite browser.

In the next section, you will run inference on new orders and write predictions into order_predictions so the app can display this priority queue.
Copyright © 2026 MyEducator. All rights reserved.




Skip to main content
Skip to book tools
MyEducator Home Page

    Course
    Skyler Smith 

Title Page

    17.1: Introduction
    17.2: Deployment Architecture
    17.3: End-to-End Pipeline
    17.4: ETL
    17.5: Training
    17.6: Inference
    17.7: Scheduled Jobs
    17.8: Vibe Code Priority Queue
    17.9: Vibe Code App
    17.10: Practice
    17.11: Assignment

Previous Page
Next Page
17.9 Vibe Code App
Goal

In this chapter, you built a realistic ML pipeline that reads from a live operational database, creates an analytical “warehouse” table for modeling, trains a model, saves a model artifact, generates predictions, and writes those predictions back to the operational database.

In this section, you will vibe code a complete (but simple) web app on top of that database. You will use an AI coding agent (Cursor or Claude Code) to generate most of the application scaffolding. Your job is to (1) provide clear requirements, (2) keep the database contract stable, and (3) test the application until it matches expected behavior.

To keep scope manageable, this app intentionally ignores authentication. Instead, it lets the user select an existing customer to “act as” during testing.
What Your App Must Do

    Use an existing SQLite database file named shop.db (operational DB).

    Provide a “Select Customer” screen (no signup/login).

    Allow placing a new order for the selected customer.

    Save the order + line items into shop.db.

    Show an order history page for that customer.

    Show the warehouse “Late Delivery Priority Queue” page (top 50).

    Provide a “Run Scoring” button that triggers the inference job and then refreshes the priority queue.

You will build the app in one of three stacks. The recommended default is JavaScript (Next.js) because it is widely supported by AI coding agents and has a straightforward developer experience.
Database Contract

Your AI agent must not invent new tables. It should only use the operational database tables you already have (for example, customers, orders, order_items, products, and order_predictions). If your database uses different table or column names, update the prompts below to match your schema.

The pipeline writes predictions into order_predictions keyed by order_id. The application should treat that table like any other application table.
Recommended Stack

For students with limited background, use: Next.js + SQLite for the web app, and a separate Python inference script that writes predictions into the database.

The rest of this section provides a complete sequence of copy/paste prompts. Paste them into Cursor (or Claude Code) in order. After each step, run the app and verify behavior before moving on.
Prompt 0: Project Setup (Next.js)

      You are generating a complete student project web app using Next.js (App Router) and SQLite.
      Constraints:
      - No authentication. Users select an existing customer to "act as".
      - Use a SQLite file named "shop.db" located at the project root (or /data/shop.db if you prefer).
      - Use better-sqlite3 for DB access.
      - Keep UI simple and clean.

      Tasks:
      1. Create a new Next.js app (App Router).
      2. Add a server-side DB helper module that opens shop.db and exposes helpers for SELECT and INSERT/UPDATE using prepared statements.
      3. Create a shared layout with navigation links:
        - Select Customer
        - Customer Dashboard
        - Place Order
        - Order History
        - Warehouse Priority Queue
        - Run Scoring
      4. Provide install/run instructions (npm) and any required scripts.

      Return:
      - All files to create/modify
      - Any commands to run
      

Prompt 0.5: Inspect the Database Schema

      Add a developer-only page at /debug/schema that prints:
      - All table names in shop.db
      - For each table, the column names and types (PRAGMA table_info)

      Purpose: Students can verify the real schema and adjust prompts if needed.
      Keep it simple and readable.
      

Prompt 1: Select Customer Screen

      Add a "Select Customer" page at /select-customer.

      Requirements:
      1. Query the database for customers:
        - customer_id
        - first_name
        - last_name
        - email
      2. Render a searchable dropdown or simple list. When a customer is selected, store customer_id in a cookie.
      3. Redirect to /dashboard after selection.
      4. Add a small banner showing the currently selected customer on every page (if set).

      Deliver:
      - Any new routes/components
      - DB query code using better-sqlite3
      - Notes on where customer_id is stored
      

Prompt 2: Customer Dashboard

      Create a /dashboard page that shows a summary for the selected customer.

      Requirements:
      1. If no customer is selected, redirect to /select-customer.
      2. Show:
        - Customer name and email
        - Total number of orders for the customer
        - Total spend across all orders (sum total_value)
        - A small table of the 5 most recent orders (order_id, order_timestamp, fulfilled, total_value)
      3. All data must come from shop.db.

      Deliver:
      - SQL queries used
      - Page UI implementation
      

Prompt 3: Place Order Page

      Create a /place-order page that allows creating a new order for the selected customer.

      Requirements:
      1. If no customer selected, redirect to /select-customer.
      2. Query products (product_id, product_name, price) and let the user add 1+ line items:
        - product
        - quantity
      3. On submit:
        - Insert a row into orders for this customer with fulfilled = 0 and order_timestamp = current time
        - Insert corresponding rows into order_items
        - Compute and store total_value in orders (sum price*quantity)
      4. After placing, redirect to /orders and show a success message.

      Constraints:
      - Use a transaction for inserts.
      - Keep the UI minimal (a table of line items is fine).

      Deliver:
      - SQL inserts
      - Next.js route handlers (server actions or API routes)
      - Any validation rules
      

Prompt 4: Order History Page

      Create a /orders page that shows order history for the selected customer.

      Requirements:
      1. If no customer selected, redirect to /select-customer.
      2. Render a table of the customer's orders:
        - order_id, order_timestamp, fulfilled, total_value
      3. Clicking an order shows /orders/[order_id] with line items:
        - product_name, quantity, unit_price, line_total
      4. Keep it clean and readable.

      Deliver:
      - The two pages
      - SQL queries
      

Prompt 5: Warehouse Priority Queue Page

      Create /warehouse/priority page that shows the "Late Delivery Priority Queue".

      Use this SQL query exactly (adjust table/column names only if they differ in shop.db):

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

      Requirements:
      - Render the results in a table.
      - Add a short explanation paragraph describing why this queue exists.

      Deliver:
      - Page code
      

Prompt 6: Run Scoring Button (Triggers Python Inference Job)

To keep the application simple, the web app will not run ML code. Instead, it triggers a Python inference script that writes predictions into order_predictions. The app then reloads the priority queue.

      Add a /scoring page with a "Run Scoring" button.

      Behavior:
      1. When clicked, the server runs:
        python jobs/run_inference.py
      2. The Python script writes predictions into order_predictions keyed by order_id.
      3. The UI shows:
        - Success/failure status
        - How many orders were scored (parse stdout if available)
        - Timestamp

      Constraints:
      - Provide safe execution: timeouts and capture stdout/stderr.
      - The app should not crash if Python fails; show an error message.
      - Do not require Docker.

      Deliver:
      - Next.js route/handler for triggering scoring
      - Implementation details for running Python from Node
      - Any UI components needed
      

Prompt 7: Polishing and Testing Checklist

      Polish the app for student usability and add a testing checklist.

      Tasks:
      1. Add a banner showing which customer is currently selected.
      2. Add basic form validation on /place-order.
      3. Add error handling for missing DB, missing tables, or empty results.
      4. Provide a manual QA checklist:
        - Select customer
        - Place order
        - View orders
        - Run scoring
        - View priority queue with the new order appearing (after scoring)

      Deliver:
      - Final code changes
      - A README.md with setup and run steps
      

Alternative Stack Prompts

If you prefer Python or C#, you can use the prompts below instead. These prompts generate the same app features but with different frameworks.

Option B: Python (FastAPI) Full-App Prompt

      Build a complete student web app using Python FastAPI, Jinja2 templates, and SQLite shop.db (at project root).
      No authentication: users select an existing customer to "act as".

      Pages:
      - GET /select-customer: list/search customers and store customer_id in a cookie
      - GET /dashboard: summary stats for selected customer
      - GET/POST /place-order: select products + quantities and insert orders + order_items
      - GET /orders: order history
      - GET /orders/{order_id}: order details with line items
      - GET /warehouse/priority: priority queue table using order_predictions
      - POST /scoring/run: runs python jobs/run_inference.py and then redirects to /warehouse/priority

      Constraints:
      - Use sqlite3 (no ORM).
      - Use transactions for writes.
      - Provide minimal CSS.
      - Include a README with setup and run instructions (uvicorn).

      Deliver all code files and commands.
      

Option C: ASP.NET/C# Full-App Prompt

      Build a complete student web app using ASP.NET Core and SQLite shop.db (at project root).
      No authentication: users select an existing customer to "act as" and store customer_id in a cookie.

      Pages/Endpoints:
      - /select-customer (GET + POST): choose customer
      - /dashboard (GET): customer summary + recent orders
      - /place-order (GET + POST): create an order and order_items using a DB transaction
      - /orders (GET): order history
      - /orders/{orderId} (GET): order detail with line items
      - /warehouse/priority (GET): late delivery priority queue (join orders/customers/order_predictions)
      - /scoring/run (POST): execute python jobs/run_inference.py and return status

      Constraints:
      - Use Microsoft.Data.Sqlite (no EF required).
      - Render simple HTML (Razor Pages or MVC ok).
      - Provide commands to run (dotnet run) and setup instructions.

      Deliver all code files, NuGet packages, and commands.
      

Key Idea

This app is intentionally simple, but it demonstrates a complete end-to-end pattern: operational data → analytics pipeline → trained model file → automated scoring → operational workflow improvement.
Copyright © 2026 MyEducator. All rights reserved.


Part 1: Deploy a Web App with Vercel

Follow the steps in Chapter 17 (Sections 17.1–17.9) to build and deploy a complete web application backed by the shop.db operational database. Your deployed app should include:

    A “Select Customer” screen (no signup/login required)
    A customer dashboard showing order summaries
    The ability to place a new order and save it to the database
    An order history page for the selected customer
    A “Late Delivery Priority Queue” warehouse page (top 50 orders by predicted late-delivery probability)
    A “Run Scoring” button that triggers the ML inference job and refreshes the priority queue

You may use any of the three recommended stacks (Next.js, FastAPI, or ASP.NET). Use Cursor or another AI coding tool to help you scaffold the application following the prompts in Sections 17.8–17.9. Deploy your finished project to Vercel (or equivalent) and submit the live URL below.
Part 2: CRISP-DM Jupyter Notebook — Predicting is_fraud

Using the provided shop.db database, build a complete ML pipeline in a Jupyter notebook that predicts the is_fraud column in the orders table. Your notebook should demonstrate the full CRISP-DM process and apply the skills you have learned throughout Chapters 1–16 of the course, including:

    Business Understanding — Define the fraud-detection problem and success criteria
    Data Understanding — Load data from the SQLite database, perform feature-level exploration (Ch. 6), and discover relationships (Ch. 8)
    Data Preparation — Wrangle and clean data (Ch. 2–4), build automated preparation pipelines (Ch. 7), and engineer features
    Modeling — Train classification models (Ch. 13) using ensemble methods (Ch. 14) or other algorithms
    Evaluation — Evaluate, select, and tune models (Ch. 15); perform feature selection (Ch. 16)
    Deployment — Serialize the trained model and demonstrate how it integrates into the pipeline (Ch. 17)

Upload your completed .ipynb notebook file below.
Part 3: AI Chat Logs (Optional)

Share links to AI chat conversations (e.g., ChatGPT, Claude, Cursor chats) that show how you used AI tools to complete this project. You do not need to fill all 8 slots—submit only as many as you have. Even 1–2 links are fine.