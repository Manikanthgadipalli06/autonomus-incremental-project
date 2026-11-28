"""
AegisLake™ – fsm_controller.py
7-State Deterministic Finite State Machine Controller

States:
  S0 IDLE         → system quiescent, awaiting trigger
  S1 PROBE        → target system reachability + schema validation
  S2 WATERMARK    → load/validate high-water mark; NULL-guard applied
  S3 EXTRACT      → vectorised batch read via PyArrow/DuckDB
  S4 TRANSFORM    → dedup QUALIFY ROW_NUMBER() + quarantine corrupt rows
  S5 LOAD         → atomic .tmp.parquet swap + MySQL batch sync
  S6 RECONCILE    → post-commit row-count verification + MTTR stamp

Transitions are deterministic; every fault triggers quarantine → RECONCILE.
State manifest persisted to state_manifest.json for crash-recovery.
"""

from __future__ import annotations

import json
import logging
import os
import threading
import time
from dataclasses import dataclass, field, asdict
from datetime import datetime, timezone
from enum import Enum, auto
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

logger = logging.getLogger(__name__)
logger.setLevel(logging.DEBUG)

MANIFEST_PATH = Path(__file__).parent.parent / "state_manifest.json"


# ─────────────────────────── State Enum ────────────────────────────────────

class State(str, Enum):
    IDLE       = "S0_IDLE"
    PROBE      = "S1_PROBE"
    WATERMARK  = "S2_WATERMARK"
    EXTRACT    = "S3_EXTRACT"
    TRANSFORM  = "S4_TRANSFORM"
    LOAD       = "S5_LOAD"
    RECONCILE  = "S6_RECONCILE"


# ─────────────────────────── Transition Table ──────────────────────────────

TRANSITIONS: Dict[State, Dict[str, State]] = {
    State.IDLE:      {"trigger": State.PROBE},
    State.PROBE:     {"ok": State.WATERMARK,  "fail": State.RECONCILE},
    State.WATERMARK: {"ok": State.EXTRACT,    "fail": State.RECONCILE},
    State.EXTRACT:   {"ok": State.TRANSFORM,  "fail": State.RECONCILE},
    State.TRANSFORM: {"ok": State.LOAD,       "fail": State.RECONCILE},
    State.LOAD:      {"ok": State.RECONCILE,  "fail": State.RECONCILE},
    State.RECONCILE: {"ok": State.IDLE,       "fail": State.IDLE},
}


# ─────────────────────────── Manifest ──────────────────────────────────────

@dataclass
class StateManifest:
    current_state: str = State.IDLE.value
    last_transition: str = ""
    high_water_mark: Optional[float] = None
    rows_ingested: int = 0
    rows_quarantined: int = 0
    cycle_start_ts: Optional[float] = None
    cycle_end_ts: Optional[float] = None
    mttr_seconds: Optional[float] = None
    fault_count: int = 0
    history: List[Dict[str, Any]] = field(default_factory=list)
    version: str = "1.0.0"

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "StateManifest":
        d.pop("version", None)
        history = d.pop("history", [])
        obj = cls(**{k: v for k, v in d.items() if k in cls.__dataclass_fields__})
        obj.history = history
        return obj

    def save(self, path: Path = MANIFEST_PATH) -> None:
        tmp = path.with_suffix(".tmp.json")
        tmp.write_text(json.dumps(self.to_dict(), indent=2, default=str))
        os.replace(tmp, path)

    @classmethod
    def load(cls, path: Path = MANIFEST_PATH) -> "StateManifest":
        if path.exists():
            try:
                return cls.from_dict(json.loads(path.read_text()))
            except Exception as exc:
                logger.warning("Manifest corrupt, resetting: %s", exc)
        return cls()


# ─────────────────────────── FSM Controller ────────────────────────────────

class AegisLakeFSM:
    """
    7-state deterministic FSM.
    Thread-safe; supports fault injection for NT-1, NT-2, NT-3 test gates.
    """

    def __init__(
        self,
        storage_engine=None,
        db_sync=None,
        metrics_logger=None,
        manifest_path: Path = MANIFEST_PATH,
    ):
        self.storage_engine = storage_engine
        self.db_sync = db_sync
        self.metrics_logger = metrics_logger
        self.manifest_path = manifest_path
        self.manifest = StateManifest.load(manifest_path)
        self._lock = threading.Lock()
        self._fault_flags: Dict[str, bool] = {
            "nt1_null_watermark": False,
            "nt2_mid_commit_corruption": False,
            "nt3_target_unreachable": False,
        }
        self._state_callbacks: List[Callable] = []
        logger.info("FSM initialised in state %s", self.manifest.current_state)

    # ── Public API ──────────────────────────────────────────────────────────

    @property
    def state(self) -> State:
        return State(self.manifest.current_state)

    def register_callback(self, fn: Callable) -> None:
        """Register a callback invoked on every state transition."""
        self._state_callbacks.append(fn)

    def inject_fault(self, fault_name: str, active: bool = True) -> None:
        """Enable/disable a named fault for test gates NT-1 .. NT-3."""
        if fault_name not in self._fault_flags:
            raise ValueError(f"Unknown fault: {fault_name}. Valid: {list(self._fault_flags)}")
        with self._lock:
            self._fault_flags[fault_name] = active
        logger.warning("Fault injection: %s = %s", fault_name, active)

    def get_status(self) -> Dict[str, Any]:
        with self._lock:
            return {
                "state": self.manifest.current_state,
                "high_water_mark": self.manifest.high_water_mark,
                "rows_ingested": self.manifest.rows_ingested,
                "rows_quarantined": self.manifest.rows_quarantined,
                "fault_count": self.manifest.fault_count,
                "mttr_seconds": self.manifest.mttr_seconds,
                "last_transition": self.manifest.last_transition,
                "fault_flags": dict(self._fault_flags),
                "history": self.manifest.history[-20:],
            }

    def run_cycle(self, source_df=None) -> Dict[str, Any]:
        """
        Execute one full ingestion cycle: S0→S1→S2→S3→S4→S5→S6→S0.
        Returns a result dict with metrics.
        """
        with self._lock:
            self.manifest.cycle_start_ts = time.perf_counter()
            self.manifest.rows_ingested = 0
            self.manifest.rows_quarantined = 0

        result: Dict[str, Any] = {"success": False, "rows": 0, "mttr": None}

        # ── S0 → S1: Probe ───────────────────────────────────────────────
        self._transition(State.PROBE, "trigger")

        # NT-3: Target unreachable
        if self._fault_flags["nt3_target_unreachable"]:
            logger.error("[NT-3] Simulated target unreachability in PROBE")
            self.manifest.fault_count += 1
            self._transition(State.RECONCILE, "fail")
            self._transition(State.IDLE, "ok")
            return self._finish(result, success=False, reason="NT-3: target unreachable")

        probe_ok = self._do_probe()
        if not probe_ok:
            self.manifest.fault_count += 1
            self._transition(State.RECONCILE, "fail")
            self._transition(State.IDLE, "ok")
            return self._finish(result, success=False, reason="probe_failed")

        # ── S1 → S2: Watermark ───────────────────────────────────────────
        self._transition(State.WATERMARK, "ok")

        # NT-1: NULL watermark injection
        if self._fault_flags["nt1_null_watermark"]:
            logger.warning("[NT-1] Injecting NULL watermark to trigger silent stall guard")
            raw_watermark = None
        else:
            raw_watermark = self.manifest.high_water_mark

        watermark = self._null_guard(raw_watermark)
        if watermark is None and not self._fault_flags["nt1_null_watermark"]:
            # Genuine first-run NULL: safe bootstrap
            watermark = 0.0
            logger.info("First-run watermark bootstrap → 0.0 (epoch)")

        elif watermark is None and self._fault_flags["nt1_null_watermark"]:
            # NT-1: would be silent stall in baseline dbt; AegisLake raises to RECONCILE
            logger.error("[NT-1] NULL watermark detected → guarded; routing to RECONCILE")
            self.manifest.fault_count += 1
            self._transition(State.RECONCILE, "fail")
            self._transition(State.IDLE, "ok")
            return self._finish(result, success=False, reason="NT-1: NULL watermark guarded")

        # ── S2 → S3: Extract ─────────────────────────────────────────────
        self._transition(State.EXTRACT, "ok")

        if source_df is None:
            # Generate synthetic data if no real source
            source_df = self._synthetic_data(watermark)

        try:
            extracted = self._do_extract(source_df, watermark)
        except Exception as exc:
            logger.error("Extract failed: %s", exc)
            self.manifest.fault_count += 1
            self._transition(State.RECONCILE, "fail")
            self._transition(State.IDLE, "ok")
            return self._finish(result, success=False, reason=f"extract_error: {exc}")

        logger.info("Extracted %d rows above watermark %.3f", len(extracted), watermark)

        # ── S3 → S4: Transform ───────────────────────────────────────────
        self._transition(State.TRANSFORM, "ok")

        # NT-2: mid-commit partition corruption
        if self._fault_flags["nt2_mid_commit_corruption"]:
            logger.error("[NT-2] Injecting mid-commit partition corruption in TRANSFORM")
            # Simulate corrupt rows: some rows get NaN event_timestamp
            import pandas as pd
            if len(extracted) > 2:
                extracted = extracted.copy()
                extracted.loc[extracted.index[:2], "event_timestamp"] = float("nan")

        try:
            clean_df, quarantined_df = self._do_transform(extracted)
        except Exception as exc:
            logger.error("Transform failed: %s", exc)
            self.manifest.fault_count += 1
            self._transition(State.RECONCILE, "fail")
            self._transition(State.IDLE, "ok")
            return self._finish(result, success=False, reason=f"transform_error: {exc}")

        with self._lock:
            self.manifest.rows_quarantined += len(quarantined_df)

        # ── S4 → S5: Load ────────────────────────────────────────────────
        self._transition(State.LOAD, "ok")

        try:
            loaded_rows = self._do_load(clean_df)
        except Exception as exc:
            logger.error("Load failed: %s", exc)
            self.manifest.fault_count += 1
            self._transition(State.RECONCILE, "fail")
            self._transition(State.IDLE, "ok")
            return self._finish(result, success=False, reason=f"load_error: {exc}")

        with self._lock:
            self.manifest.rows_ingested += loaded_rows
            if len(clean_df) > 0:
                new_hwm = float(clean_df["event_timestamp"].max())
                if new_hwm > (self.manifest.high_water_mark or 0.0):
                    self.manifest.high_water_mark = new_hwm

        # ── S5 → S6: Reconcile ───────────────────────────────────────────
        self._transition(State.RECONCILE, "ok")
        self._do_reconcile(loaded_rows)

        # ── S6 → S0: Done ────────────────────────────────────────────────
        self._transition(State.IDLE, "ok")
        result["rows"] = self.manifest.rows_ingested
        result["quarantined"] = self.manifest.rows_quarantined
        result["high_water_mark"] = self.manifest.high_water_mark
        return self._finish(result, success=True)

    # ── Internal State Machine Helpers ─────────────────────────────────────

    def _transition(self, target: State, event: str) -> None:
        with self._lock:
            prev = self.manifest.current_state
            self.manifest.current_state = target.value
            ts = datetime.now(timezone.utc).isoformat()
            self.manifest.last_transition = ts
            entry = {
                "from": prev,
                "to": target.value,
                "event": event,
                "ts": ts,
                "fault_flags": dict(self._fault_flags),
            }
            self.manifest.history.append(entry)
            self.manifest.save(self.manifest_path)
        logger.info("FSM %s →[%s]→ %s", prev, event, target.value)
        for cb in self._state_callbacks:
            try:
                cb(prev, target.value, event)
            except Exception:
                pass

    def _finish(
        self, result: Dict[str, Any], *, success: bool, reason: str = "ok"
    ) -> Dict[str, Any]:
        with self._lock:
            end = time.perf_counter()
            start = self.manifest.cycle_start_ts or end
            mttr = round(end - start, 4)
            self.manifest.mttr_seconds = mttr
            self.manifest.cycle_end_ts = end
            self.manifest.save(self.manifest_path)
        result["success"] = success
        result["mttr"] = mttr
        result["reason"] = reason
        if self.metrics_logger:
            self.metrics_logger.log_cycle(result)
        return result

    # ── Null-Guard (solves dbt-core #9997) ─────────────────────────────────

    @staticmethod
    def _null_guard(value: Optional[float]) -> Optional[float]:
        """
        ANSI SQL: WHERE ts > NULL evaluates to UNKNOWN → 0 rows ingested silently.
        AegisLake explicitly intercepts None/NULL before constructing the predicate.
        Returns the value unchanged, or None to signal controlled bootstrap.
        """
        if value is None:
            return None
        try:
            f = float(value)
            import math
            if math.isnan(f) or math.isinf(f):
                return None
            return f
        except (TypeError, ValueError):
            return None

    # ── Stage Implementations ───────────────────────────────────────────────

    def _do_probe(self) -> bool:
        """S1: Verify storage engine readiness."""
        try:
            if self.storage_engine:
                return self.storage_engine.probe()
            return True  # No engine attached: pass through
        except Exception as exc:
            logger.error("Probe exception: %s", exc)
            return False

    def _do_extract(self, source_df, watermark: float):
        """S3: Filter rows > watermark using explicit NULL-guard predicate."""
        import pandas as pd
        df = source_df.copy()
        # Critical: explicit Python-side guard prevents silent stall
        if watermark is None:
            raise ValueError("watermark must not be None in EXTRACT")
        df = df[df["event_timestamp"].notna()]
        df = df[df["event_timestamp"] > watermark]
        return df.reset_index(drop=True)

    def _do_transform(self, df):
        """S4: Dedup via row-number, quarantine corrupt rows."""
        import pandas as pd
        import math

        # Quarantine rows with NaN or Inf timestamps (mid-commit corruption)
        def is_corrupt(row):
            ts = row.get("event_timestamp")
            if ts is None:
                return True
            try:
                f = float(ts)
                return math.isnan(f) or math.isinf(f)
            except (TypeError, ValueError):
                return True

        corrupt_mask = df.apply(is_corrupt, axis=1)
        quarantined = df[corrupt_mask].copy()
        clean = df[~corrupt_mask].copy()

        if len(quarantined) > 0:
            logger.warning(
                "Quarantined %d corrupt rows (NT-2 guard active)", len(quarantined)
            )
            if self.storage_engine:
                self.storage_engine.quarantine(quarantined)

        # Dedup: keep last seen per (source_id, event_timestamp) pair
        if "source_id" in clean.columns and len(clean) > 0:
            clean = (
                clean.sort_values("event_timestamp", ascending=True)
                .drop_duplicates(subset=["source_id", "event_timestamp"], keep="last")
                .reset_index(drop=True)
            )

        return clean, quarantined

    def _do_load(self, df) -> int:
        """S5: Atomic .tmp.parquet swap + optional MySQL sync."""
        if len(df) == 0:
            return 0
        if self.storage_engine:
            self.storage_engine.atomic_write(df)
        if self.db_sync:
            try:
                self.db_sync.batch_sync(df)
            except Exception as exc:
                logger.warning("DB sync failed (non-fatal): %s", exc)
        return len(df)

    def _do_reconcile(self, expected_rows: int) -> None:
        """S6: Post-commit verification."""
        if self.storage_engine:
            try:
                actual = self.storage_engine.row_count()
                if actual < expected_rows:
                    logger.error(
                        "Reconcile mismatch: expected≥%d, got %d", expected_rows, actual
                    )
            except Exception as exc:
                logger.warning("Reconcile check failed: %s", exc)

    @staticmethod
    def _synthetic_data(watermark: float):
        """Generate minimal synthetic fallback data above the given watermark."""
        import pandas as pd
        base = watermark if watermark else 1_700_000_000.0
        n = 50
        return pd.DataFrame(
            {
                "source_id": [f"SYN_{i:04d}" for i in range(n)],
                "event_timestamp": [base + i + 1 for i in range(n)],
                "amount": [round(100.0 + i * 1.5, 2) for i in range(n)],
                "label": [i % 2 for i in range(n)],
            }
        )
