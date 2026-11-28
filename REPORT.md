# AegisLake™ — Capstone Project Report

**Title:** AegisLake™: Autonomous Incremental Ingestion via a 7-State Deterministic Finite State Machine for Mitigating Silent Watermark Stalls in Lakehouses  
**Team ID:** DEAI-09

---

## 1. Problem Statement
In incremental lakehouse pipelines (notably **dbt-core Issue #9997**), incremental models filter source data using:
```sql
WHERE event_timestamp > (SELECT MAX(event_timestamp) FROM target)
```
When the target table is empty or its watermark is `NULL`, ANSI SQL three-valued logic evaluates `event_timestamp > NULL` to `UNKNOWN`, silently ingesting **0 rows** with no error raised and unbounded Mean Time to Recovery (MTTR). Additionally, partial or corrupt writes during commit can corrupt target partitions and degrade downstream ML models.

---

## 2. Solution Architecture
AegisLake™ decouples **control-plane state arbitration** from **data-plane vectorised execution**:

- **Control Plane (`src/fsm_controller.py`):** A 7-state deterministic FSM (`S0_IDLE → S1_PROBE → S2_WATERMARK → S3_EXTRACT → S4_TRANSFORM → S5_LOAD → S6_RECONCILE → S0_IDLE`) persisted atomically to `state_manifest.json`.
  - **NULL-Guard (`_null_guard`):** Intercepts `None`, `NaN`, and `Inf` before predicate construction—bootstrapping initial empty runs to `0.0` and routing unexpected NULL watermarks to `S6_RECONCILE` instead of stalling silently.
- **Data Plane (`src/storage_engine.py`):** DuckDB + PyArrow vectorised processing with `ROW_NUMBER()` deduplication, atomic `.tmp.parquet` writes swapped via `os.replace()`, and physical `quarantine/` isolation (with replay support) for corrupt rows.
- **Persistence & Audit (`src/db_sync.py`, `src/metrics.py`):** MySQL 8.0 (`aegislake_db`) batch sync with graceful SQLite/JSON fallback, plus append-only NDJSON audit logs tracking `psutil` RSS memory and `perf_counter()` MTTR.
- **ML Continuity (`src/ml_evaluator.py`):** Chronological 60/20/20 split (`src/data_loader.py`) with a Random Forest PR-AUC continuity validator and cold-start guard.
- **API & Dashboard (`backend/app.py`, `frontend/index.html`):** FastAPI REST API (OpenAPI 3.1) serving a live single-page HTML5 FSM visualizer, KPI cards, benchmark view, and 1-click NT-1/NT-2/NT-3 fault-injection controls.

---

## 3. Verification & Observed Results

### Automated Test Suite (`tests/test_pipeline_gates.py`)
- **Result:** `62 passed` (covers Baseline stall reproduction, NT-1 NULL watermark guard, NT-2 mid-commit corruption quarantine, NT-3 target unreachable fault handling, `data_loader`, `metrics`, `storage_engine`, FSM happy path, `_null_guard` edge cases, and `StateManifest` persistence).

### Benchmark Comparison (`run_benchmark.py --rows 300 --runs 5`)
| Metric | Baseline dbt SQL (Issue #9997) | AegisLake™ 7-State FSM |
|---|---:|---:|
| Runs | 5 | 5 |
| Total Rows Ingested | 0 | 300 |
| Stall Count | 5 | 0 |
| Stall Rate | 100.0% | 0.0% |
| Avg Latency (s) | 0.000209 | 0.04596 |
| **dbt-core #9997 Fix Verified** | — | **True** |

---

## 4. How to Run
```cmd
cd /d c:\Users\haric\Downloads\project\aegislake
python -m uvicorn backend.app:app --host 127.0.0.1 --port 8000 --reload
```
- **Dashboard:** `http://127.0.0.1:8000`
- **API Docs:** `http://127.0.0.1:8000/docs`
- **Tests:** `python -m pytest tests\test_pipeline_gates.py -v`
- **Benchmark:** `python run_benchmark.py --rows 300 --runs 5`
