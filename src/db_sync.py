"""
AegisLake™ – db_sync.py
MySQL 8.0 (aegislake_db) batch sync via executemany().

Graceful fallback to SQLite (then JSON) if MySQL is offline.
This ensures tests never break due to missing MySQL service.

Tables synced:
  - fsm_audit_ledger       : per-transition FSM events
  - system_watermark_registry : high-water mark history
  - credit_transactions    : ingested data rows
"""

from __future__ import annotations

import json
import logging
import os
import sqlite3
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

import pandas as pd

logger = logging.getLogger(__name__)

# ─────────────────────────── Config ────────────────────────────────────────

MYSQL_CONFIG = {
    "host":     os.getenv("MYSQL_HOST",     "127.0.0.1"),
    "port":     int(os.getenv("MYSQL_PORT", "3306")),
    "user":     os.getenv("MYSQL_USER",     "aegislake"),
    "password": os.getenv("MYSQL_PASSWORD", "aegislake_pw"),
    "database": os.getenv("MYSQL_DATABASE", "aegislake_db"),
    "connection_timeout": 5,
    "autocommit": True,
}

SQLITE_PATH = Path(__file__).parent.parent / "data" / "aegislake_fallback.db"
AUDIT_JSON_PATH = Path(__file__).parent.parent / "logs" / "audit_fallback.json"


# ─────────────────────────── DB Sync Manager ───────────────────────────────


class DBSync:
    """
    Responsible for syncing ingested rows and FSM audit events to
    MySQL 8.0 (primary) with graceful degradation to SQLite → JSON.
    Thread-safe via internal lock.
    """

    def __init__(self):
        self._lock = threading.Lock()
        self._backend: str = "none"  # "mysql" | "sqlite" | "json"
        self._mysql_conn = None
        self._sqlite_conn: Optional[sqlite3.Connection] = None
        self._init_backend()

    # ── Backend Init ───────────────────────────────────────────────────────

    def _init_backend(self) -> None:
        """Try MySQL → SQLite → JSON in order."""
        # 1. Try MySQL
        try:
            import mysql.connector  # type: ignore
            conn = mysql.connector.connect(**MYSQL_CONFIG)
            conn.ping(reconnect=False)
            self._mysql_conn = conn
            self._backend = "mysql"
            logger.info("DBSync: MySQL backend active (%s)", MYSQL_CONFIG["host"])
            return
        except Exception as exc:
            logger.warning("MySQL unavailable (%s), trying SQLite...", exc)

        # 2. Try SQLite
        try:
            SQLITE_PATH.parent.mkdir(parents=True, exist_ok=True)
            self._sqlite_conn = sqlite3.connect(
                str(SQLITE_PATH), check_same_thread=False
            )
            self._init_sqlite_schema()
            self._backend = "sqlite"
            logger.info("DBSync: SQLite fallback active (%s)", SQLITE_PATH)
            return
        except Exception as exc:
            logger.warning("SQLite init failed (%s), falling back to JSON", exc)

        # 3. JSON fallback
        AUDIT_JSON_PATH.parent.mkdir(parents=True, exist_ok=True)
        self._backend = "json"
        logger.info("DBSync: JSON append-only fallback active (%s)", AUDIT_JSON_PATH)

    def _init_sqlite_schema(self) -> None:
        cur = self._sqlite_conn.cursor()
        cur.executescript(
            """
            CREATE TABLE IF NOT EXISTS credit_transactions (
                id              INTEGER PRIMARY KEY AUTOINCREMENT,
                source_id       TEXT,
                event_timestamp REAL,
                amount          REAL,
                label           INTEGER,
                ingested_at     TEXT DEFAULT (datetime('now'))
            );
            CREATE TABLE IF NOT EXISTS fsm_audit_ledger (
                id          INTEGER PRIMARY KEY AUTOINCREMENT,
                from_state  TEXT,
                to_state    TEXT,
                event       TEXT,
                ts          TEXT,
                fault_flags TEXT
            );
            CREATE TABLE IF NOT EXISTS system_watermark_registry (
                id          INTEGER PRIMARY KEY AUTOINCREMENT,
                watermark   REAL,
                recorded_at TEXT DEFAULT (datetime('now'))
            );
            """
        )
        self._sqlite_conn.commit()

    # ── Public API ─────────────────────────────────────────────────────────

    @property
    def backend(self) -> str:
        return self._backend

    def batch_sync(self, df: pd.DataFrame) -> int:
        """
        Sync a DataFrame of ingested rows to the active backend.
        Returns the number of rows written.
        """
        if df.empty:
            return 0
        with self._lock:
            if self._backend == "mysql":
                return self._mysql_batch_insert(df)
            elif self._backend == "sqlite":
                return self._sqlite_batch_insert(df)
            else:
                return self._json_batch_insert(df, "credit_transactions")

    def log_fsm_event(self, from_state: str, to_state: str, event: str, fault_flags: dict) -> None:
        """Append a single FSM transition to the audit ledger."""
        ts = datetime.now(timezone.utc).isoformat()
        with self._lock:
            if self._backend == "mysql":
                self._mysql_exec_one(
                    "INSERT INTO fsm_audit_ledger (from_state, to_state, event, ts, fault_flags) VALUES (%s,%s,%s,%s,%s)",
                    (from_state, to_state, event, ts, json.dumps(fault_flags)),
                )
            elif self._backend == "sqlite":
                self._sqlite_conn.execute(
                    "INSERT INTO fsm_audit_ledger (from_state, to_state, event, ts, fault_flags) VALUES (?,?,?,?,?)",
                    (from_state, to_state, event, ts, json.dumps(fault_flags)),
                )
                self._sqlite_conn.commit()
            else:
                self._json_batch_insert(
                    pd.DataFrame([{
                        "from_state": from_state, "to_state": to_state,
                        "event": event, "ts": ts, "fault_flags": fault_flags
                    }]),
                    "fsm_audit_ledger",
                )

    def log_watermark(self, watermark: float) -> None:
        """Record high-water mark update."""
        with self._lock:
            if self._backend == "mysql":
                self._mysql_exec_one(
                    "INSERT INTO system_watermark_registry (watermark) VALUES (%s)",
                    (watermark,),
                )
            elif self._backend == "sqlite":
                self._sqlite_conn.execute(
                    "INSERT INTO system_watermark_registry (watermark) VALUES (?)",
                    (watermark,),
                )
                self._sqlite_conn.commit()

    def get_latest_watermark(self) -> Optional[float]:
        """Read the most recently recorded watermark."""
        with self._lock:
            if self._backend == "mysql":
                cur = self._mysql_conn.cursor()
                cur.execute("SELECT watermark FROM system_watermark_registry ORDER BY id DESC LIMIT 1")
                row = cur.fetchone()
                return row[0] if row else None
            elif self._backend == "sqlite":
                cur = self._sqlite_conn.execute(
                    "SELECT watermark FROM system_watermark_registry ORDER BY id DESC LIMIT 1"
                )
                row = cur.fetchone()
                return row[0] if row else None
            return None

    def total_rows(self) -> int:
        """Count total rows in credit_transactions table."""
        with self._lock:
            if self._backend == "mysql":
                cur = self._mysql_conn.cursor()
                cur.execute("SELECT COUNT(*) FROM credit_transactions")
                return cur.fetchone()[0]
            elif self._backend == "sqlite":
                cur = self._sqlite_conn.execute("SELECT COUNT(*) FROM credit_transactions")
                return cur.fetchone()[0]
            return 0

    # ── MySQL Helpers ──────────────────────────────────────────────────────

    def _mysql_batch_insert(self, df: pd.DataFrame) -> int:
        rows = _df_to_rows(df)
        if not rows:
            return 0
        cur = self._mysql_conn.cursor()
        cur.executemany(
            "INSERT INTO credit_transactions (source_id, event_timestamp, amount, label) "
            "VALUES (%s, %s, %s, %s)",
            rows,
        )
        return len(rows)

    def _mysql_exec_one(self, sql: str, params: tuple) -> None:
        try:
            cur = self._mysql_conn.cursor()
            cur.execute(sql, params)
        except Exception as exc:
            logger.warning("MySQL exec failed: %s", exc)

    # ── SQLite Helpers ─────────────────────────────────────────────────────

    def _sqlite_batch_insert(self, df: pd.DataFrame) -> int:
        rows = _df_to_rows(df)
        if not rows:
            return 0
        self._sqlite_conn.executemany(
            "INSERT INTO credit_transactions (source_id, event_timestamp, amount, label) "
            "VALUES (?,?,?,?)",
            rows,
        )
        self._sqlite_conn.commit()
        return len(rows)

    # ── JSON Helpers ───────────────────────────────────────────────────────

    def _json_batch_insert(self, df: pd.DataFrame, table: str) -> int:
        records = df.to_dict(orient="records")
        if not records:
            return 0
        entry = {
            "table": table,
            "count": len(records),
            "ts": datetime.now(timezone.utc).isoformat(),
            "rows": records,
        }
        with open(AUDIT_JSON_PATH, "a") as f:
            f.write(json.dumps(entry, default=str) + "\n")
        return len(records)

    def close(self) -> None:
        with self._lock:
            if self._mysql_conn:
                try:
                    self._mysql_conn.close()
                except Exception:
                    pass
            if self._sqlite_conn:
                try:
                    self._sqlite_conn.close()
                except Exception:
                    pass


# ── Helpers ─────────────────────────────────────────────────────────────────

def _df_to_rows(df: pd.DataFrame) -> List[tuple]:
    rows = []
    for _, r in df.iterrows():
        rows.append(
            (
                str(r.get("source_id", "")),
                float(r.get("event_timestamp", 0.0)) if pd.notna(r.get("event_timestamp")) else 0.0,
                float(r.get("amount", 0.0)) if pd.notna(r.get("amount")) else 0.0,
                int(r.get("label", 0)) if pd.notna(r.get("label")) else 0,
            )
        )
    return rows

