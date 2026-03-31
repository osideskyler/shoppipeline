"""Shared paths and environment for pipeline scripts."""

from __future__ import annotations

import os
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]

ARTIFACTS_DIR = Path(os.environ.get("ARTIFACTS_DIR", str(REPO_ROOT / "artifacts")))
ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)

MODEL_PATH = ARTIFACTS_DIR / "late_delivery_model.sav"
MODEL_METADATA_PATH = ARTIFACTS_DIR / "model_metadata.json"
METRICS_PATH = ARTIFACTS_DIR / "metrics.json"

MODEL_VERSION = "1.0.0"

# Quality gates (override via env for small dev datasets)
# Lower this for dev seeds; set 50+ in production CI via env.
MIN_TRAINING_ROWS = int(os.environ.get("MIN_TRAINING_ROWS", "8"))
MIN_ROC_AUC = float(os.environ.get("MIN_ROC_AUC", "0.55"))
ENFORCE_METRIC_FLOOR = os.environ.get("ENFORCE_METRIC_FLOOR", "").lower() in (
    "1",
    "true",
    "yes",
)

CLASS_IMBALANCE_WARN_PCT = float(os.environ.get("CLASS_IMBALANCE_WARN_PCT", "5.0"))
