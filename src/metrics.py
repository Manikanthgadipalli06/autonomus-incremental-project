"""
AegisLake™ – metrics.py
Append-only JSON audit logger + psutil RSS & perf_counter latency tracker.

Design principles:
  - Every write is append-only (never mutates previous records)
  - Thread-safe via lock
  - psutil tracks peak RSS memory per pipeline stage
  - perf_counter() gives sub-millisecond wall-clock latency
  - Provides get_summary() for FastAPI /state endpoint
"""

from __future__ import annotations

import json
import logging
import os
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

logger = logging.getLogger(__name__)

AUDIT_LOG_PATH = Path(__file__).parent.parent / "logs" / "audit_log.json"


# ─────────────────────────── Latency Context Manager ───────────────────────

class LatencyTimer:
    """Context manager that measures wall-clock duration with perf_counter."""

    def __init__(self, label: str):
        self.label = label
        self.elapsed: float = 0.0
        self._start: float = 0.0

    def __enter__(self) -> "LatencyTimer":
        self._start = time.perf_counter()
        return self

    def __exit__(self, *_) -> None:
        self.elapsed = time.perf_counter() - self._start
        logger.debug("⏱  %s: %.4fs", self.label, self.elapsed)


# ─────────────────────────── Metrics Logger ────────────────────────────────

class MetricsLogger:
    """
    Append-only JSON metrics logger.
    Each record is a single JSON object on its own line (NDJSON / JSON-Lines).
    """

    def __init__(self, log_path: Path = AUDIT_LOG_PATH):
        self.log_path = log_path
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._records: List[Dict[str, Any]] = []  # In-memory ring buffer (last 1000)
        self._ring_size = 1000

        # psutil: optional, graceful fallback
        try:
            import psutil
            self._proc = psutil.Process(os.getpid())
            self._psutil_ok = True
        except ImportError:
            self._psutil_ok = False
            logger.warning("psutil not available; RSS tracking disabled")

        logger.info("MetricsLogger initialised → %s", self.log_path)

    # ── Public API ──────────────────────────────────────────────────────────

    def log_cycle(self, cycle_result: Dict[str, Any]) -> None:
        """Log a completed ingestion cycle result."""
        self._append({
            "type": "cycle",
            "ts": _now_iso(),
            "rss_mb": self._rss_mb(),
            **cycle_result,
        })

    def log_state_transition(
        self,
        from_state: str,
        to_state: str,
        event: str,
        latency_s: Optional[float] = None,
    ) -> None:
        """Log a FSM state transition with optional latency."""
        self._append({
            "type": "transition",
            "ts": _now_iso(),
            "from_state": from_state,
            "to_state": to_state,
            "event": event,
            "latency_s": latency_s,
            "rss_mb": self._rss_mb(),
        })

    def log_fault(self, fault_name: str, detail: str = "") -> None:
        """Log a fault injection or fault event."""
        self._append({
            "type": "fault",
            "ts": _now_iso(),
            "fault_name": fault_name,
            "detail": detail,
            "rss_mb": self._rss_mb(),
        })

    def log_ml_eval(self, eval_result: Dict[str, Any]) -> None:
        """Log an ML evaluation result."""
        self._append({
            "type": "ml_eval",
            "ts": _now_iso(),
            "rss_mb": self._rss_mb(),
            **eval_result,
        })

    def log_benchmark(self, benchmark_result: Dict[str, Any]) -> None:
        """Log a benchmark run result."""
        self._append({
            "type": "benchmark",
            "ts": _now_iso(),
            **benchmark_result,
        })

    def get_recent(self, n: int = 50) -> List[Dict[str, Any]]:
        """Return the n most recent records from the in-memory ring buffer."""
        with self._lock:
            return list(self._records[-n:])

    def get_summary(self) -> Dict[str, Any]:
        """Return aggregate summary for the /state endpoint."""
        with self._lock:
            records = list(self._records)

        cycles     = [r for r in records if r.get("type") == "cycle"]
        faults     = [r for r in records if r.get("type") == "fault"]
        ml_evals   = [r for r in records if r.get("type") == "ml_eval"]

        total_rows = sum(r.get("rows", 0) for r in cycles if r.get("success"))
        mttr_vals  = [r["mttr"] for r in cycles if r.get("mttr") is not None]

        return {
            "total_cycles":     len(cycles),
            "successful_cycles": sum(1 for c in cycles if c.get("success")),
            "total_rows_ingested": total_rows,
            "total_faults":     len(faults),
            "avg_mttr_s":       round(sum(mttr_vals) / len(mttr_vals), 4) if mttr_vals else None,
            "peak_rss_mb":      max((r.get("rss_mb", 0) for r in records), default=0),
            "last_ml_prauc":    ml_evals[-1].get("acceptance_prauc") if ml_evals else None,
            "log_path":         str(self.log_path),
            "record_count":     len(records),
        }

    def tail(self, n: int = 20) -> List[Dict[str, Any]]:
        """Read the last n lines from the on-disk log file."""
        if not self.log_path.exists():
            return []
        lines = []
        try:
            with open(self.log_path) as f:
                for line in f:
                    line = line.strip()
                    if line:
                        lines.append(json.loads(line))
        except Exception as exc:
            logger.warning("Cannot read log: %s", exc)
        return lines[-n:]

    # ── Internal ────────────────────────────────────────────────────────────

    def _append(self, record: Dict[str, Any]) -> None:
        with self._lock:
            # In-memory ring buffer
            self._records.append(record)
            if len(self._records) > self._ring_size:
                self._records.pop(0)
            # Append to disk
            try:
                with open(self.log_path, "a") as f:
                    f.write(json.dumps(record, default=str) + "\n")
            except Exception as exc:
                logger.error("Failed to write audit log: %s", exc)

    def _rss_mb(self) -> float:
        if self._psutil_ok:
            try:
                return round(self._proc.memory_info().rss / 1_048_576, 2)
            except Exception:
                pass
        return 0.0


# ─────────────────────────── Helpers ───────────────────────────────────────

def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


# ─────────────────────────── Module-Level Singleton ────────────────────────

_default_logger: Optional[MetricsLogger] = None


def get_default_logger() -> MetricsLogger:
    """Return (or create) the module-level singleton MetricsLogger."""
    global _default_logger
    if _default_logger is None:
        _default_logger = MetricsLogger()
    return _default_logger

