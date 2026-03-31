"""Postgres connectivity for Supabase (DATABASE_URL with SSL)."""

from __future__ import annotations

import logging
import os
from collections.abc import Generator
from contextlib import contextmanager

import psycopg

logger = logging.getLogger(__name__)


def _require_database_url() -> str:
    url = os.environ.get("DATABASE_URL")
    if not url:
        raise RuntimeError("DATABASE_URL is not set")
    return url


@contextmanager
def db_conn() -> Generator[psycopg.Connection, None, None]:
    """Connection with commit on success, rollback on error."""
    url = _require_database_url()
    conn = psycopg.connect(url, connect_timeout=30)
    try:
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def log_connection_target() -> None:
    """Log host/database only — never the password."""
    url = _require_database_url()
    try:
        # postgresql://user:pass@host:5432/db
        rest = url.split("@", 1)[-1] if "@" in url else url
        logger.info("Database target: %s", rest.split("?", 1)[0])
    except Exception:
        logger.info("Database URL configured (details omitted)")
