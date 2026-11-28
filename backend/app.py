"""
AegisLake™ – backend/app.py
FastAPI application exposing the 7-state FSM over HTTP.

Endpoints:
  GET  /                  → Serve frontend/index.html
  GET  /state             → Current FSM state + KPIs
  POST /ingest            → Run one ingestion cycle
  POST /reconcile         → Force jump to RECONCILE state
  POST /simulate-fault    → Inject NT-1 / NT-2 / NT-3 fault
  GET  /metrics           → Recent audit log entries
  GET  /benchmark         → Side-by-side baseline vs AegisLake comparison
  GET  /health            → Liveness probe

OpenAPI 3.1 compliant via FastAPI defaults.
"""

from __future__ import annotations

import logging
import sys
import os
from pathlib import Path
from typing import Any, Dict, Optional

# ── Path setup ──────────────────────────────────────────────────────────────
ROOT = Path(__file__).parent.parent
SRC  = ROOT / "src"
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(SRC))

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, JSONResponse
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

# ── AegisLake imports ───────────────────────────────────────────────────────
from fsm_controller import AegisLakeFSM, State
from storage_engine import StorageEngine
from db_sync import DBSync
from metrics import MetricsLogger, get_default_logger
from baseline_dbt_sim import run_comparison
from ml_evaluator import MLEvaluator

logger = logging.getLogger(__name__)
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s – %(message)s",
)

# ── Application factory ─────────────────────────────────────────────────────

app = FastAPI(
    title="AegisLake™ API",
    description=(
        "Autonomous Incremental Ingestion via 7-State Deterministic FSM. "
        "Mitigates silent watermark stalls (dbt-core #9997) and mid-commit partition corruption. "
        "Team ID: DEAI-09"
    ),
    version="1.0.0",
    openapi_url="/openapi.json",
    docs_url="/docs",
    redoc_url="/redoc",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# ── Shared singletons ───────────────────────────────────────────────────────

_storage = StorageEngine()
_db_sync  = DBSync()
_metrics  = get_default_logger()
_ml_eval  = MLEvaluator()
_last_ml_eval: Optional[Dict[str, Any]] = None
_fsm      = AegisLakeFSM(
    storage_engine=_storage,
    db_sync=_db_sync,
    metrics_logger=_metrics,
)

# Register FSM → DB sync callback
def _on_transition(from_state: str, to_state: str, event: str) -> None:
    _db_sync.log_fsm_event(from_state, to_state, event, {})
    _metrics.log_state_transition(from_state, to_state, event)

_fsm.register_callback(_on_transition)

FRONTEND_PATH = ROOT / "frontend" / "index.html"


# ── Pydantic Models ─────────────────────────────────────────────────────────

class IngestRequest(BaseModel):
    n_rows: int = Field(default=100, ge=1, le=10_000, description="Number of synthetic rows to generate")
    seed: int   = Field(default=42, description="RNG seed for synthetic data")


class FaultRequest(BaseModel):
    fault: str  = Field(
        description="One of: nt1_null_watermark | nt2_mid_commit_corruption | nt3_target_unreachable"
    )
    active: bool = Field(default=True, description="True to inject; False to clear")


class IngestResponse(BaseModel):
    success: bool
    state: str
    rows_ingested: int
    rows_quarantined: int
    high_water_mark: Optional[float]
    mttr_seconds: Optional[float]
    reason: str


# ── Endpoints ───────────────────────────────────────────────────────────────

@app.get("/", include_in_schema=False)
async def serve_dashboard():
    """Serve the interactive HTML5 dashboard."""
    if FRONTEND_PATH.exists():
        return FileResponse(str(FRONTEND_PATH), media_type="text/html")
    return JSONResponse(
        {"message": "Dashboard not found. Place index.html in frontend/"},
        status_code=404,
    )


@app.get("/health", tags=["Ops"])
async def health() -> Dict[str, Any]:
    return {
        "status": "healthy",
        "fsm_state": _fsm.state.value,
        "db_backend": _db_sync.backend,
        "storage_ok": _storage.probe(),
        "version": "1.0.0",
        "team_id": "DEAI-09",
    }


@app.get("/state", tags=["FSM"])
async def get_state() -> Dict[str, Any]:
    """Return current FSM state, KPIs, storage, quarantine, ML eval, and recent transition history."""
    status = _fsm.get_status()
    summary = _metrics.get_summary()
    storage = _storage.stats()
    q_files = sorted(_storage.quarantine_dir.glob("quarantine_*.parquet"))
    return {
        "fsm": status,
        "metrics_summary": summary,
        "storage": storage,
        "quarantine_files": [f.name for f in q_files[-10:]],
        "ml_eval": _last_ml_eval,
        "db_backend": _db_sync.backend,
    }


@app.post("/ingest", response_model=IngestResponse, tags=["FSM"])
async def ingest(req: IngestRequest):
    """
    Trigger one full 7-state ingestion cycle (S0→S6→S0).
    Uses synthetic data generated from req.n_rows + req.seed.
    """
    if _fsm.state != State.IDLE:
        raise HTTPException(
            status_code=409,
            detail=f"FSM is not IDLE (current: {_fsm.state.value}). Wait for cycle to complete.",
        )

    # Generate synthetic source data
    from data_loader import load_and_split
    splits = load_and_split(n_synthetic=req.n_rows, seed=req.seed)
    source_df = splits["full"]

    result = _fsm.run_cycle(source_df=source_df)

    # Run downstream ML continuity validator
    global _last_ml_eval
    try:
        ml_res = _ml_eval.evaluate(splits["reference"], splits["acceptance"])
        _last_ml_eval = ml_res.to_dict()
        _metrics.log_ml_eval(_last_ml_eval)
    except Exception as exc:
        logger.warning("ML eval failed (non-fatal): %s", exc)

    # Optionally sync watermark
    if result.get("high_water_mark"):
        try:
            _db_sync.log_watermark(result["high_water_mark"])
        except Exception:
            pass

    return IngestResponse(
        success=result.get("success", False),
        state=_fsm.state.value,
        rows_ingested=result.get("rows", 0),
        rows_quarantined=result.get("quarantined", 0),
        high_water_mark=result.get("high_water_mark"),
        mttr_seconds=result.get("mttr"),
        reason=result.get("reason", "ok"),
    )


@app.post("/reconcile", tags=["FSM"])
async def force_reconcile() -> Dict[str, Any]:
    """Force the FSM into RECONCILE state (administrative override)."""
    prev = _fsm.state.value
    _fsm._transition(State.RECONCILE, "admin_override")
    _fsm._transition(State.IDLE, "ok")
    return {
        "previous_state": prev,
        "current_state": _fsm.state.value,
        "message": "Forced RECONCILE cycle complete",
    }


@app.post("/simulate-fault", tags=["Testing"])
async def simulate_fault(req: FaultRequest) -> Dict[str, Any]:
    """
    Inject (or clear) a named fault for NT-1 / NT-2 / NT-3 test gates.

    Fault names:
      - nt1_null_watermark          → triggers silent stall guard
      - nt2_mid_commit_corruption   → injects NaN timestamps mid-transform
      - nt3_target_unreachable      → simulates target system offline
    """
    try:
        _fsm.inject_fault(req.fault, req.active)
        _metrics.log_fault(req.fault, detail=f"active={req.active}")
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    return {
        "fault": req.fault,
        "active": req.active,
        "fault_flags": _fsm._fault_flags,
        "message": f"Fault '{req.fault}' {'injected' if req.active else 'cleared'}",
    }


@app.get("/metrics", tags=["Observability"])
async def get_metrics(n: int = 50) -> Dict[str, Any]:
    """Return the last n audit log records + summary statistics."""
    return {
        "summary": _metrics.get_summary(),
        "recent_records": _metrics.get_recent(n),
    }


@app.get("/benchmark", tags=["Research"])
async def run_benchmark() -> Dict[str, Any]:
    """
    Run the side-by-side baseline dbt vs AegisLake comparison.
    Demonstrates the fix for dbt-core #9997.
    """
    return run_comparison()


@app.get("/storage/stats", tags=["Observability"])
async def storage_stats() -> Dict[str, Any]:
    return _storage.stats()


@app.get("/quarantine/list", tags=["Observability"])
async def quarantine_list() -> Dict[str, Any]:
    q_dir = _storage.quarantine_dir
    files = sorted(q_dir.glob("quarantine_*.parquet"))
    return {
        "quarantine_dir": str(q_dir),
        "file_count": len(files),
        "files": [f.name for f in files],
    }


@app.post("/quarantine/replay", tags=["Ops"])
async def replay_quarantine() -> Dict[str, Any]:
    """Re-ingest recoverable rows from quarantine/."""
    replay_df = _storage.replay_quarantine()
    if replay_df.empty:
        return {"message": "No recoverable rows in quarantine", "rows_recovered": 0}
    result = _fsm.run_cycle(source_df=replay_df)
    return {
        "rows_recovered": result.get("rows", 0),
        "success": result.get("success"),
        "mttr": result.get("mttr"),
    }


# ── Entry point ─────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(
        "app:app",
        host="0.0.0.0",
        port=8000,
        reload=True,
        log_level="info",
    )

