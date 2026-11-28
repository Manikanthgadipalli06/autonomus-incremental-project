"""
AegisLake™ – storage_engine.py
DuckDB-backed vectorised storage with:
  - QUALIFY ROW_NUMBER() upsert (dedup)
  - Atomic .tmp.parquet commits via os.replace()
  - Physical quarantine/ isolation for corrupt partitions
  - Replay capability from quarantine
"""

from __future__ import annotations

import logging
import os
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Optional

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

logger = logging.getLogger(__name__)

PARQUET_SCHEMA = pa.schema(
    [
        pa.field("source_id", pa.string()),
        pa.field("event_timestamp", pa.float64()),
        pa.field("amount", pa.float64()),
        pa.field("label", pa.int64()),
    ]
)


class StorageEngine:
    """
    DuckDB + PyArrow vectorised lakehouse engine.
    All writes are atomic: data lands in <name>.tmp.parquet, then os.replace()
    swaps it in-place, ensuring no partial reads.
    """

    def __init__(
        self,
        data_dir: Path = None,
        quarantine_dir: Path = None,
        table_name: str = "aegislake_events",
    ):
        try:
            import duckdb
            self._duckdb = duckdb
        except ImportError:
            self._duckdb = None
            logger.warning("DuckDB not available; falling back to Pandas-only mode")

        base = Path(__file__).parent.parent
        self.data_dir = data_dir or (base / "data")
        self.quarantine_dir = quarantine_dir or (base / "quarantine")
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self.quarantine_dir.mkdir(parents=True, exist_ok=True)

        self.table_name = table_name
        self.parquet_path = self.data_dir / f"{table_name}.parquet"
        self._conn = None
        self._init_duckdb()
        logger.info(
            "StorageEngine ready | data=%s | quarantine=%s",
            self.data_dir,
            self.quarantine_dir,
        )

    # ── DuckDB Init ────────────────────────────────────────────────────────

    def _init_duckdb(self) -> None:
        if self._duckdb is None:
            return
        try:
            self._conn = self._duckdb.connect(
                str(self.data_dir / "aegislake.duckdb")
            )
            self._conn.execute(
                f"""
                CREATE TABLE IF NOT EXISTS {self.table_name} (
                    source_id       VARCHAR,
                    event_timestamp DOUBLE,
                    amount          DOUBLE,
                    label           BIGINT,
                    ingested_at     TIMESTAMP DEFAULT current_timestamp
                )
                """
            )
            logger.debug("DuckDB table '%s' initialised", self.table_name)
        except Exception as exc:
            logger.warning("DuckDB init failed: %s", exc)
            self._conn = None

    # ── Probe ──────────────────────────────────────────────────────────────

    def probe(self) -> bool:
        """Check storage readiness."""
        try:
            if self._conn:
                self._conn.execute("SELECT 1").fetchone()
            return True
        except Exception as exc:
            logger.error("Storage probe failed: %s", exc)
            return False

    # ── Atomic Write ───────────────────────────────────────────────────────

    def atomic_write(self, df: pd.DataFrame) -> Path:
        """
        Write DataFrame to Parquet using atomic tmp-then-replace pattern.
        1. Write to <table>.tmp.parquet
        2. Merge with existing data (upsert via DuckDB QUALIFY ROW_NUMBER())
        3. os.replace() – atomic on POSIX & Windows (same volume)
        """
        if df.empty:
            return self.parquet_path

        # Merge with existing
        merged = self._upsert_duckdb(df)

        # Atomic write
        tmp_path = self.parquet_path.with_suffix(".tmp.parquet")
        table = pa.Table.from_pandas(merged, schema=_coerce_schema(merged))
        pq.write_table(table, tmp_path, compression="snappy")
        os.replace(tmp_path, self.parquet_path)
        logger.info(
            "Atomic write complete: %d rows → %s", len(merged), self.parquet_path
        )
        return self.parquet_path

    # ── DuckDB QUALIFY ROW_NUMBER() Upsert ─────────────────────────────────

    def _upsert_duckdb(self, new_df: pd.DataFrame) -> pd.DataFrame:
        """
        Merge new_df with existing parquet using DuckDB's QUALIFY ROW_NUMBER()
        to deduplicate on (source_id, event_timestamp), keeping latest ingest.
        """
        if self._conn is None:
            # Fallback: Pandas dedup
            return self._pandas_upsert(new_df)

        try:
            existing = self._load_existing()
            combined = pd.concat([existing, new_df], ignore_index=True)
            # Add explicit ordering column (DuckDB in-memory views don't expose rowid)
            combined["_row_idx"] = range(len(combined))
            self._conn.register("combined_view", combined)
            result = self._conn.execute(
                """
                SELECT source_id, event_timestamp, amount, label
                FROM (
                    SELECT *,
                           ROW_NUMBER() OVER (
                               PARTITION BY source_id, event_timestamp
                               ORDER BY _row_idx DESC
                           ) AS rn
                    FROM combined_view
                ) sub
                WHERE rn = 1
                ORDER BY event_timestamp ASC
                """
            ).df()
            result = result.drop(columns=["_row_idx"], errors="ignore")
            return result
        except Exception as exc:
            logger.warning("DuckDB upsert failed, using pandas fallback: %s", exc)
            return self._pandas_upsert(new_df)

    def _pandas_upsert(self, new_df: pd.DataFrame) -> pd.DataFrame:
        existing = self._load_existing()
        combined = pd.concat([existing, new_df], ignore_index=True)
        if "source_id" in combined.columns and "event_timestamp" in combined.columns:
            combined = combined.drop_duplicates(
                subset=["source_id", "event_timestamp"], keep="last"
            )
        return combined.sort_values("event_timestamp").reset_index(drop=True)

    def _load_existing(self) -> pd.DataFrame:
        if self.parquet_path.exists():
            try:
                return pq.read_table(self.parquet_path).to_pandas()
            except Exception as exc:
                logger.warning("Could not read existing parquet: %s", exc)
        return pd.DataFrame(columns=["source_id", "event_timestamp", "amount", "label"])

    # ── Quarantine ─────────────────────────────────────────────────────────

    def quarantine(self, df: pd.DataFrame) -> Path:
        """Isolate corrupt rows into quarantine/ with a UUID-stamped filename."""
        if df.empty:
            return None
        qid = uuid.uuid4().hex[:8]
        ts  = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        q_path = self.quarantine_dir / f"quarantine_{ts}_{qid}.parquet"
        table = pa.Table.from_pandas(df)
        pq.write_table(table, q_path)
        logger.warning("Quarantined %d rows → %s", len(df), q_path)
        return q_path

    def replay_quarantine(self) -> pd.DataFrame:
        """
        Re-read all quarantine files, strip NaN timestamps, and return
        recoverable rows for re-ingestion.
        """
        frames = []
        for f in sorted(self.quarantine_dir.glob("quarantine_*.parquet")):
            try:
                df = pq.read_table(f).to_pandas()
                df = df[df["event_timestamp"].notna()]
                if not df.empty:
                    frames.append(df)
            except Exception as exc:
                logger.warning("Cannot replay %s: %s", f, exc)
        return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()

    # ── Row Count ──────────────────────────────────────────────────────────

    def row_count(self) -> int:
        if self.parquet_path.exists():
            try:
                return len(pq.read_table(self.parquet_path))
            except Exception:
                pass
        return 0

    # ── High-Water Mark ────────────────────────────────────────────────────

    def get_high_water_mark(self) -> Optional[float]:
        if self._conn:
            try:
                res = self._conn.execute(
                    f"SELECT MAX(event_timestamp) FROM {self.table_name}"
                ).fetchone()
                return res[0] if res else None
            except Exception:
                pass
        # Pandas fallback
        df = self._load_existing()
        if df.empty or "event_timestamp" not in df.columns:
            return None
        val = df["event_timestamp"].max()
        return float(val) if pd.notna(val) else None

    def stats(self) -> Dict[str, Any]:
        return {
            "row_count": self.row_count(),
            "parquet_path": str(self.parquet_path),
            "quarantine_files": len(list(self.quarantine_dir.glob("quarantine_*.parquet"))),
            "high_water_mark": self.get_high_water_mark(),
            "duckdb_available": self._conn is not None,
        }


# ── Schema Coercion ────────────────────────────────────────────────────────

def _coerce_schema(df: pd.DataFrame) -> pa.Schema:
    """
    Build a PyArrow schema tolerating whatever columns are present,
    defaulting to the canonical PARQUET_SCHEMA columns when available.
    """
    fields = []
    col_types = {
        "source_id": pa.string(),
        "event_timestamp": pa.float64(),
        "amount": pa.float64(),
        "label": pa.int64(),
    }
    for col in df.columns:
        if col in col_types:
            fields.append(pa.field(col, col_types[col]))
        else:
            fields.append(pa.field(col, pa.string()))
    return pa.schema(fields)
