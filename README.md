# AegisLake™ — README.md
**Team ID: DEAI-09** | *Autonomous Incremental Ingestion via a 7-State Deterministic Finite State Machine for Mitigating Silent Watermark Stalls in Lakehouses*

---

## Problem Statement

**dbt-core Issue #9997 — Silent Watermark Stall**

In dbt incremental models, the generated SQL is:

```sql
SELECT * FROM source
WHERE event_timestamp > (SELECT MAX(event_timestamp) FROM target)
```

When `target` is **empty**, `MAX(event_timestamp)` returns `NULL`. Under ANSI SQL three-valued logic:

```
WHERE event_timestamp > NULL   →   UNKNOWN   →   row excluded
```

Result: **0 rows ingested, no error raised, unbounded MTTR.** The pipeline appears healthy but is completely stalled. This is the "silent watermark stall."

A second vulnerability: mid-commit partition corruption (NaN timestamps written during a partial write) also silently corrupts downstream ML models.

---

## AegisLake™ Solution

AegisLake decouples **control-plane state arbitration** from **data-plane vectorised execution** using a 7-state deterministic FSM. The NULL-guard intercepts `None`/`NaN`/`Inf` watermarks *before* predicate construction, eliminating the silent stall.

```
WHERE ts > NULL        ← dbt-core #9997 (SILENT STALL)
WHERE ts > 0.0         ← AegisLake bootstrap (first-run NULL-guard)
WHERE ts > <hwm>       ← AegisLake incremental (normal operation)
```

---

## 7-State FSM

```
S0 IDLE → S1 PROBE → S2 WATERMARK → S3 EXTRACT → S4 TRANSFORM → S5 LOAD → S6 RECONCILE → S0 IDLE
                              ↑ NULL-guard applied here
                      Any fault → S6 RECONCILE (never silent)
```

| State | Code | Responsibility |
|-------|------|----------------|
| IDLE | S0 | Quiescent; awaiting trigger |
| PROBE | S1 | Target reachability + schema validation |
| WATERMARK | S2 | Load/validate HWM; NULL-guard applied |
| EXTRACT | S3 | Vectorised batch read (DuckDB/PyArrow) |
| TRANSFORM | S4 | QUALIFY ROW_NUMBER() dedup + quarantine |
| LOAD | S5 | Atomic `.tmp.parquet` swap + MySQL sync |
| RECONCILE | S6 | Post-commit row-count verification + MTTR stamp |

---

## Repository Structure

```
aegislake/
├── src/
│   ├── __init__.py
│   ├── fsm_controller.py      # 7-state FSM, state_manifest.json persistence
│   ├── storage_engine.py      # DuckDB QUALIFY dedup, atomic .tmp.parquet, quarantine
│   ├── baseline_dbt_sim.py    # Reproduces dbt-core #9997 stall
│   ├── data_loader.py         # Chronological sort + 60/20/20 split + synthetic gen
│   ├── db_sync.py             # MySQL 8.0 batch sync (SQLite/JSON fallback)
│   ├── ml_evaluator.py        # Random Forest PR-AUC continuity validator
│   └── metrics.py             # Append-only JSON audit logger + psutil RSS tracker
├── backend/
│   ├── app.py                 # FastAPI REST API (OpenAPI 3.1)
│   └── schema.sql             # MySQL DDL (aegislake_db)
├── frontend/
│   └── index.html             # Interactive HTML5 FSM dashboard
├── tests/
│   ├── __init__.py
│   └── test_pipeline_gates.py # pytest suite (BASELINE + NT-1/2/3 + DATA + FSM)
├── run_benchmark.py           # Side-by-side benchmark CLI
├── requirements.txt
└── README.md
```

---

## Quick Start

### 1. Install Dependencies

```bash
cd aegislake
pip install -r requirements.txt
```

### 2. (Optional) Start MySQL

```bash
# If MySQL 8.0 is running:
mysql -u root -p < backend/schema.sql
export MYSQL_USER=aegislake
export MYSQL_PASSWORD=aegislake_pw
# Falls back to SQLite automatically if MySQL is offline
```

### 3. Start the API Server

```bash
cd backend
python app.py
# OR
uvicorn backend.app:app --host 0.0.0.0 --port 8000 --reload
```

### 4. Open the Dashboard

Navigate to [http://localhost:8000](http://localhost:8000)

### 5. Run Tests

```bash
cd aegislake
pytest tests/ -v --cov=src --cov-report=term-missing --cov-branch
```

### 6. Run the Benchmark

```bash
python run_benchmark.py --rows 300 --runs 5
```

---

## Test Gates

| Gate | Test Class | Validates |
|------|-----------|-----------|
| BASELINE | `TestBaseline` | dbt-core #9997 stall reproduced (0 rows) |
| NT-1 | `TestNT1NullWatermark` | NULL watermark detected → RECONCILE |
| NT-2 | `TestNT2MidCommitCorruption` | Corrupt rows quarantined; clean rows loaded |
| NT-3 | `TestNT3TargetUnreachable` | Unreachable target → RECONCILE, no hang |
| DATA | `TestDataLoader` | 60/20/20 split, chronological sort, determinism |
| METRICS | `TestMetrics` | Append-only log, ring buffer, summary counts |
| STORAGE | `TestStorageEngine` | Atomic write, dedup, quarantine, replay |
| FSM | `TestFSMHappyPath` | Full 7-state cycle, watermark advance, manifest |
| NULL_GUARD | `TestNullGuard` | Parametric edge-case table (NaN/Inf/None/0) |
| MANIFEST | `TestStateManifest` | Save/load roundtrip, corrupt-manifest reset |

---

## API Endpoints

| Method | Path | Description |
|--------|------|-------------|
| `GET` | `/` | Interactive HTML5 dashboard |
| `GET` | `/health` | Liveness probe |
| `GET` | `/state` | FSM state + KPIs |
| `POST` | `/ingest` | Run one ingestion cycle |
| `POST` | `/reconcile` | Force RECONCILE |
| `POST` | `/simulate-fault` | Inject NT-1/NT-2/NT-3 |
| `GET` | `/metrics` | Audit log records |
| `GET` | `/benchmark` | Baseline vs AegisLake comparison |
| `GET` | `/storage/stats` | Parquet + DuckDB stats |
| `GET` | `/quarantine/list` | Quarantined files |
| `POST` | `/quarantine/replay` | Re-ingest recoverable quarantine rows |

Full OpenAPI spec: [http://localhost:8000/docs](http://localhost:8000/docs)

---

## Tech Stack

| Component | Technology |
|-----------|-----------|
| Language | Python 3.11+ |
| Data Engine | DuckDB, PyArrow, Pandas, Parquet |
| State Persistence | JSON (state_manifest.json) |
| Audit Ledger | MySQL 8.0 / SQLite fallback / JSON fallback |
| Backend API | FastAPI + Uvicorn (OpenAPI 3.1) |
| Frontend | HTML5 / Vanilla JS / CSS (no build step) |
| ML Validator | scikit-learn Random Forest (PR-AUC) |
| Observability | psutil (RSS), perf_counter, append-only NDJSON |
| Testing | pytest, pytest-cov (≥90% target) |

---

## NT Fault Injection

| Fault Name | API Parameter | Effect |
|-----------|--------------|--------|
| NT-1 NULL Watermark | `nt1_null_watermark` | Forces watermark to NULL; FSM detects and routes to RECONCILE |
| NT-2 Mid-Commit Corruption | `nt2_mid_commit_corruption` | Injects NaN timestamps into 2 rows mid-transform; they are quarantined |
| NT-3 Target Unreachable | `nt3_target_unreachable` | Simulates PROBE failure; FSM immediately routes to RECONCILE |

---

## Key Engineering Decisions

1. **Explicit Python-side NULL-guard** (not SQL-side): Intercepts `None`/`NaN`/`Inf` before constructing any predicate, eliminating the three-valued-logic vulnerability entirely.

2. **Atomic `.tmp.parquet` writes**: Data lands in `<name>.tmp.parquet`, fully written, then `os.replace()` swaps it in one syscall. No partial reads possible.

3. **Physical quarantine isolation**: Corrupt rows go to `quarantine/<timestamp>_<uuid>.parquet` — never merged into the main table. Replay capability included.

4. **State manifest persistence**: `state_manifest.json` is written atomically after every transition. Crash recovery resumes from the last known good state.

5. **Graceful DB degradation**: MySQL 8.0 → SQLite → append-only JSON. Tests never break due to missing MySQL service.

6. **Separation of concerns**: FSM (control plane) knows nothing about SQL predicates; StorageEngine (data plane) knows nothing about state transitions.

---

## Authors

**Team DEAI-09** — AegisLake™ Capstone Project  
*Production-grade implementation | Python 3.11+ | FastAPI | DuckDB | PyArrow | MySQL 8.0*

"# autonomus-incremetal" 
