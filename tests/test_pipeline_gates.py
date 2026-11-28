"""
AegisLake™ – tests/test_pipeline_gates.py
Automated pytest suite (≥90% line & branch coverage target)

Test Gates:
  BASELINE  – Verify dbt-core #9997 silent stall reproduced
  NT-1      – NULL watermark detected & routed to RECONCILE (not silent)
  NT-2      – Mid-commit partition corruption quarantined, clean rows loaded
  NT-3      – Target unreachable fault → RECONCILE, no data loss
  DATA      – data_loader chronological sort, 60/20/20 split fractions
  METRICS   – MetricsLogger append-only write, ring-buffer, summary
  STORAGE   – StorageEngine atomic write, quarantine, row_count
  ML        – MLEvaluator cold-start guard & PR-AUC continuity
  FSM       – Full 7-state happy-path cycle
  NULL_GUARD– _null_guard() edge-case table (NaN, Inf, None, 0)
"""

from __future__ import annotations

import json
import os
import sys
import shutil
import tempfile
from pathlib import Path

import pandas as pd
import numpy as np
import pytest

# ── Path bootstrap ──────────────────────────────────────────────────────────
ROOT = Path(__file__).parent.parent
SRC  = ROOT / "src"
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(SRC))

from fsm_controller import AegisLakeFSM, State, StateManifest
from storage_engine import StorageEngine
from baseline_dbt_sim import (
    baseline_dbt_incremental,
    aegislake_incremental,
    measure_stall_rows,
    measure_aegislake_rows,
    run_comparison,
    build_source_df,
)
from data_loader import load_and_split, get_feature_label_arrays, cold_start_guard
from metrics import MetricsLogger


# ══════════════════════════════════════════════════════════════════════════════
# Fixtures
# ══════════════════════════════════════════════════════════════════════════════

@pytest.fixture()
def tmp_dirs():
    """Provide fresh temp directories for each test; clean up after."""
    d = Path(tempfile.mkdtemp(prefix="aegislake_test_"))
    yield d
    shutil.rmtree(d, ignore_errors=True)


@pytest.fixture()
def storage(tmp_dirs):
    return StorageEngine(
        data_dir=tmp_dirs / "data",
        quarantine_dir=tmp_dirs / "quarantine",
    )


@pytest.fixture()
def metrics_logger(tmp_dirs):
    return MetricsLogger(tmp_dirs / "test_audit.json")


@pytest.fixture()
def fsm(storage, metrics_logger, tmp_dirs):
    return AegisLakeFSM(
        storage_engine=storage,
        metrics_logger=metrics_logger,
        manifest_path=tmp_dirs / "state_manifest.json",
    )


@pytest.fixture()
def source_df():
    return build_source_df(100)


# ══════════════════════════════════════════════════════════════════════════════
# BASELINE – dbt-core #9997 Silent Stall
# ══════════════════════════════════════════════════════════════════════════════

class TestBaseline:
    """Reproduce the silent watermark stall exactly as in dbt-core #9997."""

    def test_empty_target_produces_null_watermark(self, source_df):
        """MAX(event_timestamp) on empty table returns NULL."""
        rows, watermark, diagnosis = baseline_dbt_incremental(source_df, None)
        assert watermark is None, "Expected NULL watermark from empty target"

    def test_null_watermark_causes_zero_rows(self, source_df):
        """WHERE ts > NULL → UNKNOWN → 0 rows (ANSI three-valued logic)."""
        rows, _, _ = baseline_dbt_incremental(source_df, None)
        assert rows == 0, f"Expected 0 rows from silent stall, got {rows}"

    def test_measure_stall_rows_returns_zero(self):
        assert measure_stall_rows(empty_target=True) == 0

    def test_non_empty_target_works(self, source_df):
        """Non-empty target produces valid watermark and positive row count."""
        target = source_df.head(50)
        rows, watermark, _ = baseline_dbt_incremental(source_df, target)
        assert watermark is not None
        assert rows == 50  # 100 source - 50 in target

    def test_run_comparison_fix_verified(self):
        result = run_comparison()
        assert result["fix_verified"] is True
        assert result["baseline"]["stall_detected"] is True
        assert result["aegislake"]["stall_detected"] is False


# ══════════════════════════════════════════════════════════════════════════════
# NT-1 – NULL Watermark Guard
# ══════════════════════════════════════════════════════════════════════════════

class TestNT1NullWatermark:
    """AegisLake must detect NULL watermark and NOT ingest 0 rows silently."""

    def test_aegislake_ingests_rows_on_empty_target(self, source_df):
        rows, wm, diag = aegislake_incremental(source_df, None)
        assert rows > 0, "AegisLake should ingest >0 rows even with empty target"
        assert wm is not None

    def test_measure_aegislake_rows_positive(self):
        assert measure_aegislake_rows(empty_target=True) > 0

    def test_fsm_nt1_fault_routes_to_reconcile(self, fsm, source_df):
        """FSM with NT-1 injected must transition through RECONCILE."""
        fsm.inject_fault("nt1_null_watermark", True)
        result = fsm.run_cycle(source_df=source_df)
        # Cycle must complete (not hang)
        assert result is not None
        assert result.get("success") is False
        assert "NT-1" in result.get("reason", "")
        # FSM must be back at IDLE after RECONCILE
        assert fsm.state == State.IDLE

    def test_fsm_nt1_fault_clears(self, fsm, source_df):
        """After clearing NT-1, next cycle succeeds."""
        fsm.inject_fault("nt1_null_watermark", True)
        fsm.run_cycle(source_df=source_df)
        fsm.inject_fault("nt1_null_watermark", False)
        result = fsm.run_cycle(source_df=source_df)
        assert result.get("success") is True

    def test_null_guard_static(self):
        assert AegisLakeFSM._null_guard(None)      is None
        assert AegisLakeFSM._null_guard(float("nan")) is None
        assert AegisLakeFSM._null_guard(float("inf")) is None
        assert AegisLakeFSM._null_guard(0.0)      == 0.0
        assert AegisLakeFSM._null_guard(1234.56)  == pytest.approx(1234.56)
        assert AegisLakeFSM._null_guard("bad")    is None


# ══════════════════════════════════════════════════════════════════════════════
# NT-2 – Mid-Commit Partition Corruption
# ══════════════════════════════════════════════════════════════════════════════

class TestNT2MidCommitCorruption:
    """Mid-commit NaN rows must be quarantined; clean rows must load."""

    def test_corrupt_rows_quarantined(self, fsm, source_df):
        fsm.inject_fault("nt2_mid_commit_corruption", True)
        result = fsm.run_cycle(source_df=source_df)
        assert result.get("quarantined", 0) > 0, "Corrupt rows should be quarantined"

    def test_clean_rows_still_load(self, fsm, source_df):
        """Even under NT-2, clean rows must still reach storage."""
        fsm.inject_fault("nt2_mid_commit_corruption", True)
        result = fsm.run_cycle(source_df=source_df)
        assert result.get("rows", 0) > 0, "Clean rows should still be loaded despite NT-2"

    def test_cycle_completes_under_nt2(self, fsm, source_df):
        """NT-2 fault does not stall the FSM; cycle must finish."""
        fsm.inject_fault("nt2_mid_commit_corruption", True)
        result = fsm.run_cycle(source_df=source_df)
        assert fsm.state == State.IDLE

    def test_quarantine_files_created(self, fsm, storage, source_df):
        fsm.inject_fault("nt2_mid_commit_corruption", True)
        fsm.run_cycle(source_df=source_df)
        q_files = list(storage.quarantine_dir.glob("quarantine_*.parquet"))
        assert len(q_files) > 0, "Quarantine file should be created for corrupt rows"


# ══════════════════════════════════════════════════════════════════════════════
# NT-3 – Target Unreachable
# ══════════════════════════════════════════════════════════════════════════════

class TestNT3TargetUnreachable:
    """Target system offline → FSM routes to RECONCILE, no hang, no data loss."""

    def test_fsm_routes_to_reconcile_on_nt3(self, fsm, source_df):
        fsm.inject_fault("nt3_target_unreachable", True)
        result = fsm.run_cycle(source_df=source_df)
        assert result.get("success") is False
        assert "NT-3" in result.get("reason", "")

    def test_fsm_returns_to_idle_after_nt3(self, fsm, source_df):
        fsm.inject_fault("nt3_target_unreachable", True)
        fsm.run_cycle(source_df=source_df)
        assert fsm.state == State.IDLE

    def test_fault_count_increments(self, fsm, source_df):
        initial = fsm.manifest.fault_count
        fsm.inject_fault("nt3_target_unreachable", True)
        fsm.run_cycle(source_df=source_df)
        assert fsm.manifest.fault_count > initial

    def test_clear_nt3_allows_success(self, fsm, source_df):
        fsm.inject_fault("nt3_target_unreachable", True)
        fsm.run_cycle(source_df=source_df)
        fsm.inject_fault("nt3_target_unreachable", False)
        result = fsm.run_cycle(source_df=source_df)
        assert result.get("success") is True


# ══════════════════════════════════════════════════════════════════════════════
# Data Loader Tests
# ══════════════════════════════════════════════════════════════════════════════

class TestDataLoader:
    """Chronological sort, 60/20/20 fractions, cold-start guard."""

    def test_splits_sum_to_100_percent(self):
        splits = load_and_split(n_synthetic=300)
        total = len(splits["full"])
        ref   = len(splits["reference"])
        tune  = len(splits["tuning"])
        acc   = len(splits["acceptance"])
        assert ref + tune + acc == total

    def test_reference_is_60_percent(self):
        splits = load_and_split(n_synthetic=300)
        ratio = len(splits["reference"]) / len(splits["full"])
        assert abs(ratio - 0.60) < 0.02

    def test_tuning_is_20_percent(self):
        splits = load_and_split(n_synthetic=300)
        ratio = len(splits["tuning"]) / len(splits["full"])
        assert abs(ratio - 0.20) < 0.02

    def test_acceptance_is_20_percent(self):
        splits = load_and_split(n_synthetic=300)
        ratio = len(splits["acceptance"]) / len(splits["full"])
        assert abs(ratio - 0.20) < 0.02

    def test_chronological_sort(self):
        splits = load_and_split(n_synthetic=200)
        ts = splits["full"]["event_timestamp"].tolist()
        assert ts == sorted(ts), "Data must be sorted ascending by event_timestamp"

    def test_cold_start_guard_pass(self):
        df = pd.DataFrame({"event_timestamp": range(20), "label": [0] * 20})
        assert cold_start_guard(df, min_rows=10) is True

    def test_cold_start_guard_fail(self):
        df = pd.DataFrame({"event_timestamp": range(5), "label": [0] * 5})
        assert cold_start_guard(df, min_rows=10) is False

    def test_feature_label_arrays_shape(self):
        splits = load_and_split(n_synthetic=100)
        X, y = get_feature_label_arrays(splits["reference"])
        assert X.ndim == 2
        assert y.ndim == 1
        assert len(X) == len(y)

    def test_synthetic_determinism(self):
        s1 = load_and_split(n_synthetic=100, seed=7, use_real=False)
        s2 = load_and_split(n_synthetic=100, seed=7, use_real=False)
        pd.testing.assert_frame_equal(s1["full"], s2["full"])

    def test_different_seeds_differ(self):
        s1 = load_and_split(n_synthetic=100, seed=7, use_real=False)
        s2 = load_and_split(n_synthetic=100, seed=99, use_real=False)
        assert not s1["full"]["event_timestamp"].equals(s2["full"]["event_timestamp"])

    def test_credit_card_transactions_schema_mapping(self, tmp_dirs, monkeypatch):
        import data_loader
        monkeypatch.setattr(data_loader, "DATA_DIR", tmp_dirs)
        raw = pd.DataFrame({
            "trans_num": ["tx1", "tx2", "tx3", "tx4", "tx5"],
            "unix_time": [1325376044, 1325376018, 1325376090, 1325376050, 1325376100],
            "amt": [107.23, 4.97, 55.00, 12.34, 99.99],
            "is_fraud": [0, 0, 1, 0, 1],
        })
        raw.to_csv(tmp_dirs / "credit_card_transactions.csv", index=False)
        splits = data_loader.load_and_split(n_synthetic=5)
        full = splits["full"]
        assert list(full.columns) == ["source_id", "event_timestamp", "amount", "label"]
        assert full["event_timestamp"].tolist() == sorted(full["event_timestamp"].tolist())
        assert len(full) == 5


# ══════════════════════════════════════════════════════════════════════════════
# Metrics Tests
# ══════════════════════════════════════════════════════════════════════════════

class TestMetrics:
    """Append-only audit logger correctness and thread safety."""

    def test_log_cycle_appends_to_disk(self, metrics_logger):
        metrics_logger.log_cycle({"success": True, "rows": 10, "mttr": 0.1})
        content = metrics_logger.log_path.read_text()
        records = [json.loads(l) for l in content.splitlines() if l.strip()]
        assert any(r["type"] == "cycle" for r in records)

    def test_log_entries_are_append_only(self, metrics_logger):
        for i in range(5):
            metrics_logger.log_cycle({"success": True, "rows": i, "mttr": 0.01})
        records = metrics_logger.tail(10)
        assert len(records) == 5

    def test_summary_counts(self, metrics_logger):
        for _ in range(3):
            metrics_logger.log_cycle({"success": True, "rows": 20, "mttr": 0.05})
        metrics_logger.log_fault("nt1_null_watermark")
        s = metrics_logger.get_summary()
        assert s["total_cycles"] == 3
        assert s["total_faults"] == 1
        assert s["total_rows_ingested"] == 60

    def test_get_recent_returns_n_records(self, metrics_logger):
        for i in range(10):
            metrics_logger.log_cycle({"success": True, "rows": i, "mttr": 0.0})
        recent = metrics_logger.get_recent(5)
        assert len(recent) == 5

    def test_state_transition_logged(self, metrics_logger):
        metrics_logger.log_state_transition("S0_IDLE", "S1_PROBE", "trigger", 0.001)
        records = metrics_logger.get_recent(5)
        transitions = [r for r in records if r.get("type") == "transition"]
        assert len(transitions) == 1


# ══════════════════════════════════════════════════════════════════════════════
# Storage Engine Tests
# ══════════════════════════════════════════════════════════════════════════════

class TestStorageEngine:
    """Atomic writes, quarantine, row counts, parquet correctness."""

    def _make_df(self, n: int = 10, offset: float = 0.0) -> pd.DataFrame:
        base = 1_700_000_000.0 + offset
        return pd.DataFrame({
            "source_id":       [f"ID_{i:04d}" for i in range(n)],
            "event_timestamp": [base + i for i in range(n)],
            "amount":          [float(i * 10) for i in range(n)],
            "label":           [i % 2 for i in range(n)],
        })

    def test_probe_returns_true(self, storage):
        assert storage.probe() is True

    def test_atomic_write_creates_parquet(self, storage):
        df = self._make_df(5)
        storage.atomic_write(df)
        assert storage.parquet_path.exists()

    def test_no_tmp_file_left_after_write(self, storage):
        df = self._make_df(5)
        storage.atomic_write(df)
        tmp = storage.parquet_path.with_suffix(".tmp.parquet")
        assert not tmp.exists(), ".tmp.parquet should be removed after atomic swap"

    def test_row_count_correct(self, storage):
        df = self._make_df(7)
        storage.atomic_write(df)
        assert storage.row_count() == 7

    def test_upsert_deduplicates(self, storage):
        df1 = self._make_df(5)
        df2 = self._make_df(5)  # exact same rows
        storage.atomic_write(df1)
        storage.atomic_write(df2)
        # Should still be 5, not 10
        assert storage.row_count() == 5

    def test_quarantine_creates_file(self, storage):
        corrupt = self._make_df(3)
        q_path = storage.quarantine(corrupt)
        assert q_path is not None
        assert q_path.exists()

    def test_quarantine_replay_returns_df(self, storage):
        df = self._make_df(3)
        storage.quarantine(df)
        replayed = storage.replay_quarantine()
        assert len(replayed) == 3

    def test_stats_dict_keys(self, storage):
        s = storage.stats()
        for key in ("row_count", "parquet_path", "quarantine_files", "high_water_mark"):
            assert key in s


# ══════════════════════════════════════════════════════════════════════════════
# FSM Happy-Path Tests
# ══════════════════════════════════════════════════════════════════════════════

class TestFSMHappyPath:
    """Full 7-state cycle succeeds, watermark advances, history recorded."""

    def test_cycle_returns_success(self, fsm, source_df):
        result = fsm.run_cycle(source_df=source_df)
        assert result["success"] is True

    def test_rows_ingested_positive(self, fsm, source_df):
        result = fsm.run_cycle(source_df=source_df)
        assert result["rows"] > 0

    def test_state_returns_to_idle(self, fsm, source_df):
        fsm.run_cycle(source_df=source_df)
        assert fsm.state == State.IDLE

    def test_watermark_advances(self, fsm, source_df):
        result = fsm.run_cycle(source_df=source_df)
        assert result["high_water_mark"] is not None
        assert result["high_water_mark"] > 0

    def test_history_recorded(self, fsm, source_df):
        fsm.run_cycle(source_df=source_df)
        assert len(fsm.manifest.history) >= 7  # at least 7 transitions

    def test_manifest_persisted(self, fsm, source_df, tmp_dirs):
        fsm.run_cycle(source_df=source_df)
        manifest_path = tmp_dirs / "state_manifest.json"
        assert manifest_path.exists()
        manifest = json.loads(manifest_path.read_text())
        assert manifest["current_state"] == State.IDLE.value

    def test_mttr_measured(self, fsm, source_df):
        result = fsm.run_cycle(source_df=source_df)
        assert result.get("mttr") is not None
        assert result["mttr"] > 0

    def test_second_cycle_uses_watermark(self, fsm, source_df):
        """Second cycle must have fewer new rows (watermark advanced)."""
        r1 = fsm.run_cycle(source_df=source_df)
        # Same data again: all rows are ≤ watermark, so 0 new rows expected
        r2 = fsm.run_cycle(source_df=source_df)
        assert r1["rows"] > r2["rows"]

    def test_invalid_fault_raises(self, fsm):
        with pytest.raises(ValueError, match="Unknown fault"):
            fsm.inject_fault("bad_fault_name")

    def test_get_status_has_required_keys(self, fsm):
        status = fsm.get_status()
        for key in ("state", "high_water_mark", "rows_ingested", "fault_count", "history"):
            assert key in status


# ══════════════════════════════════════════════════════════════════════════════
# NULL Guard Edge-Case Table
# ══════════════════════════════════════════════════════════════════════════════

class TestNullGuard:
    @pytest.mark.parametrize("inp,expected", [
        (None,            None),
        (float("nan"),    None),
        (float("inf"),    None),
        (float("-inf"),   None),
        ("bad",           None),
        (0.0,             0.0),
        (1.0,             1.0),
        (1_700_000_000.0, 1_700_000_000.0),
        (-1.0,            -1.0),
    ])
    def test_null_guard_cases(self, inp, expected):
        result = AegisLakeFSM._null_guard(inp)
        if expected is None:
            assert result is None
        else:
            assert result == pytest.approx(expected)


# ══════════════════════════════════════════════════════════════════════════════
# State Manifest Persistence
# ══════════════════════════════════════════════════════════════════════════════

class TestStateManifest:
    def test_save_and_load_roundtrip(self, tmp_dirs):
        path = tmp_dirs / "manifest.json"
        m = StateManifest(
            current_state=State.IDLE.value,
            high_water_mark=12345.6,
            rows_ingested=99,
        )
        m.save(path)
        m2 = StateManifest.load(path)
        assert m2.current_state == State.IDLE.value
        assert m2.high_water_mark == pytest.approx(12345.6)
        assert m2.rows_ingested == 99

    def test_corrupt_manifest_resets(self, tmp_dirs):
        path = tmp_dirs / "manifest.json"
        path.write_text("{bad json!!!")
        m = StateManifest.load(path)
        assert m.current_state == State.IDLE.value  # Reset to defaults


# ══════════════════════════════════════════════════════════════════════════════
# ML Evaluator Tests
# ══════════════════════════════════════════════════════════════════════════════

class TestMLEvaluator:
    """Random Forest PR-AUC continuity validator & cold-start guard."""

    def test_evaluate_happy_path(self):
        from ml_evaluator import MLEvaluator
        splits = load_and_split(n_synthetic=200, seed=42, use_real=False)
        ev = MLEvaluator(n_estimators=10, max_depth=4)
        res = ev.evaluate(splits["reference"], splits["acceptance"])
        assert res.trained is True
        assert res.cold_start is False
        assert 0.0 <= res.reference_prauc <= 1.0
        assert 0.0 <= res.acceptance_prauc <= 1.0
        assert ev.get_reference_prauc() == pytest.approx(res.reference_prauc, abs=1e-4)
        d = res.to_dict()
        assert "acceptance_prauc" in d

    def test_cold_start_guard_skips_training(self):
        from ml_evaluator import MLEvaluator
        ev = MLEvaluator()
        small = pd.DataFrame({
            "source_id": ["A", "B"],
            "event_timestamp": [1.0, 2.0],
            "amount": [10.0, 20.0],
            "label": [0, 1],
        })
        res = ev.evaluate(small, small)
        assert res.trained is False
        assert res.cold_start is True
        assert res.continuity_ok is True

    def test_single_class_skips_prauc(self):
        from ml_evaluator import MLEvaluator
        ev = MLEvaluator()
        df = pd.DataFrame({
            "source_id": [f"S{i}" for i in range(20)],
            "event_timestamp": [float(i) for i in range(20)],
            "amount": [10.0 * i for i in range(20)],
            "label": [0] * 20,
        })
        res = ev.evaluate(df, df)
        assert res.trained is False
        assert res.cold_start is False
        assert res.continuity_ok is True

    def test_missing_numeric_features_returns_error(self):
        from ml_evaluator import MLEvaluator
        ev = MLEvaluator()
        bad_df = pd.DataFrame({
            "source_id": [f"S{i}" for i in range(15)],
            "label": [i % 2 for i in range(15)],
        })
        res = ev.evaluate(bad_df, bad_df)
        assert res.trained is False
        assert "error:" in res.message

    def test_prauc_drop_exceeds_tolerance(self):
        from ml_evaluator import MLEvaluator
        splits = load_and_split(n_synthetic=200, seed=42, use_real=False)
        ev = MLEvaluator(n_estimators=10, prauc_tolerance=-0.1)
        res = ev.evaluate(splits["reference"], splits["acceptance"])
        assert res.trained is True
        assert res.continuity_ok is False
        assert "exceeds tolerance" in res.message


# ══════════════════════════════════════════════════════════════════════════════
# DB Sync Tests (MySQL mock / SQLite fallback / JSON fallback)
# ══════════════════════════════════════════════════════════════════════════════

class TestDBSync:
    """DBSync 3-tier fallback: MySQL -> SQLite -> JSON."""

    def _sample_df(self):
        return pd.DataFrame({
            "source_id": ["T1", "T2"],
            "event_timestamp": [1700000001.0, 1700000002.0],
            "amount": [50.0, 75.5],
            "label": [0, 1],
        })

    def test_sqlite_fallback_full_lifecycle(self, tmp_dirs, monkeypatch):
        import db_sync
        import mysql.connector

        monkeypatch.setattr(db_sync, "SQLITE_PATH", tmp_dirs / "fb.db")
        monkeypatch.setattr(mysql.connector, "connect", lambda **kw: (_ for _ in ()).throw(RuntimeError("no mysql")))

        sync = db_sync.DBSync()
        assert sync.backend == "sqlite"
        assert sync.batch_sync(pd.DataFrame()) == 0
        assert sync.batch_sync(self._sample_df()) == 2
        sync.log_fsm_event("S0_IDLE", "S1_PROBE", "trigger", {"nt1": False})
        sync.log_watermark(1700000002.0)
        assert sync.get_latest_watermark() == pytest.approx(1700000002.0)
        assert sync.total_rows() == 2
        sync.close()

    def test_json_fallback_full_lifecycle(self, tmp_dirs, monkeypatch):
        import db_sync
        import mysql.connector
        import sqlite3

        json_path = tmp_dirs / "audit_fb.json"
        monkeypatch.setattr(db_sync, "AUDIT_JSON_PATH", json_path)
        monkeypatch.setattr(mysql.connector, "connect", lambda **kw: (_ for _ in ()).throw(RuntimeError("no mysql")))
        monkeypatch.setattr(sqlite3, "connect", lambda *a, **kw: (_ for _ in ()).throw(RuntimeError("no sqlite")))

        sync = db_sync.DBSync()
        assert sync.backend == "json"
        assert sync.batch_sync(self._sample_df()) == 2
        sync.log_fsm_event("S0_IDLE", "S1_PROBE", "trigger", {})
        sync.log_watermark(123.4)
        assert sync.get_latest_watermark() is None
        assert sync.total_rows() == 0
        assert json_path.exists()
        sync.close()

    def test_mysql_mock_lifecycle(self, monkeypatch):
        import db_sync
        import mysql.connector

        class FakeCursor:
            def __init__(self):
                self.row = (1700000099.0,)
            def executemany(self, sql, rows):
                self.last_rows = rows
            def execute(self, sql, params=None):
                if "COUNT" in sql:
                    self.row = (5,)
                elif "watermark" in sql:
                    self.row = (1700000099.0,)
            def fetchone(self):
                return self.row

        class FakeConn:
            def __init__(self):
                self.cur = FakeCursor()
            def ping(self, reconnect=False):
                return True
            def cursor(self):
                return self.cur
            def close(self):
                pass

        monkeypatch.setattr(mysql.connector, "connect", lambda **kw: FakeConn())
        sync = db_sync.DBSync()
        assert sync.backend == "mysql"
        assert sync.batch_sync(self._sample_df()) == 2
        sync.log_fsm_event("S0_IDLE", "S1_PROBE", "trigger", {})
        sync.log_watermark(1700000099.0)
        assert sync.get_latest_watermark() == pytest.approx(1700000099.0)
        assert sync.total_rows() == 5
        sync.close()


# ══════════════════════════════════════════════════════════════════════════════
# Extended Coverage: DataLoader, Metrics, Storage, FSM, Baseline, FastAPI
# ══════════════════════════════════════════════════════════════════════════════

class TestExtendedCoverage:
    """Cover remaining edge cases, fallbacks, and API endpoints."""

    def test_data_loader_real_csv_and_parquet(self, tmp_dirs, monkeypatch):
        import data_loader
        monkeypatch.setattr(data_loader, "DATA_DIR", tmp_dirs)

        # Skip own output file + load real csv
        (tmp_dirs / "aegislake_events.parquet").write_text("skip")
        df = pd.DataFrame({
            "source_id": ["A", "B", "C", "D", "E"],
            "event_timestamp": [5.0, 1.0, 3.0, 2.0, 4.0],
            "amount": [10.0, 20.0, 30.0, 40.0, 50.0],
            "label": [0, 1, 0, 1, 0],
        })
        df.to_csv(tmp_dirs / "sample.csv", index=False)
        splits = data_loader.load_and_split()
        assert len(splits["full"]) == 5
        assert splits["full"]["event_timestamp"].tolist() == [1.0, 2.0, 3.0, 4.0, 5.0]

        # Test parquet loading + corrupt file warning
        (tmp_dirs / "sample.csv").unlink()
        (tmp_dirs / "bad.parquet").write_text("not parquet")
        df.to_parquet(tmp_dirs / "good.parquet", index=False)
        splits2 = data_loader.load_and_split()
        assert len(splits2["full"]) == 5

        # Test non-existent DATA_DIR
        monkeypatch.setattr(data_loader, "DATA_DIR", tmp_dirs / "missing")
        assert data_loader._try_load_real() is None

        # Test no numeric columns error
        with pytest.raises(ValueError, match="No numeric feature columns"):
            data_loader.get_feature_label_arrays(pd.DataFrame({"source_id": ["A"], "label": [0]}))

        # Test _sort_chronologically without event_timestamp
        unsorted = pd.DataFrame({"x": [2, 1]})
        assert len(data_loader._sort_chronologically(unsorted)) == 2

    def test_metrics_timer_ring_and_tail(self, tmp_dirs):
        from metrics import LatencyTimer, MetricsLogger, get_default_logger
        with LatencyTimer("op") as t:
            _ = sum(range(100))
        assert t.elapsed >= 0.0

        ml = MetricsLogger(tmp_dirs / "m.json")
        assert ml.tail(5) == []
        ml.log_ml_eval({"acceptance_prauc": 0.91})
        ml.log_benchmark({"fix_verified": True})
        assert ml.get_summary()["last_ml_prauc"] == 0.91

        # Ring buffer overflow
        ml._ring_size = 3
        for i in range(5):
            ml.log_cycle({"success": True, "rows": i, "mttr": 0.01})
        assert len(ml.get_recent(10)) == 3
        assert get_default_logger() is not None

    def test_storage_edge_cases(self, tmp_dirs):
        s = StorageEngine(data_dir=tmp_dirs / "d", quarantine_dir=tmp_dirs / "q")
        assert s.quarantine(pd.DataFrame()) is None
        s.atomic_write(pd.DataFrame())
        assert s.get_high_water_mark() is None

        # Pandas fallback path
        s._conn = None
        assert s.probe() is True
        df = pd.DataFrame({
            "source_id": ["X1", "X1"],
            "event_timestamp": [100.0, 100.0],
            "amount": [1.0, 2.0],
            "label": [0, 1],
            "extra": ["a", "b"],
        })
        s.atomic_write(df)
        assert s.row_count() == 1
        assert s.get_high_water_mark() == pytest.approx(100.0)

    def test_fsm_callbacks_synthetic_and_errors(self, tmp_dirs):
        s = StorageEngine(data_dir=tmp_dirs / "d", quarantine_dir=tmp_dirs / "q")
        ml = MetricsLogger(tmp_dirs / "m.json")
        fsm = AegisLakeFSM(
            storage_engine=s,
            metrics_logger=ml,
            manifest_path=tmp_dirs / "manifest.json",
        )
        seen = []
        fsm.register_callback(lambda f, t, e: seen.append((f, t, e)))
        fsm.register_callback(lambda f, t, e: (_ for _ in ()).throw(RuntimeError("cb err")))

        # Run without source_df -> uses _synthetic_data
        res = fsm.run_cycle(source_df=None)
        assert res["success"] is True
        assert len(seen) >= 7

        # Baseline edge cases
        nan_target = pd.DataFrame({"event_timestamp": [float("nan")]})
        rows, wm, _ = baseline_dbt_incremental(build_source_df(10), nan_target)
        assert rows == 0 and wm is None
        rows2, wm2, _ = aegislake_incremental(build_source_df(20), build_source_df(10))
        assert rows2 == 10 and wm2 is not None
        rows3, wm3, _ = aegislake_incremental(build_source_df(20), nan_target)
        assert rows3 == 20 and wm3 == 0.0

    def test_fsm_error_branches_and_no_engine(self, tmp_dirs):
        # 1. FSM with no storage_engine / metrics_logger
        fsm_bare = AegisLakeFSM(manifest_path=tmp_dirs / "m_bare.json")
        res = fsm_bare.run_cycle(source_df=build_source_df(10))
        assert res["success"] is True

        # 2. Probe returns False
        class BadProbeStorage:
            def probe(self): return False
        fsm_p = AegisLakeFSM(storage_engine=BadProbeStorage(), manifest_path=tmp_dirs / "m_p.json")
        assert fsm_p.run_cycle(source_df=build_source_df(5))["reason"] == "probe_failed"

        # 3. Probe raises exception
        class ErrProbeStorage:
            def probe(self): raise RuntimeError("probe boom")
        fsm_pe = AegisLakeFSM(storage_engine=ErrProbeStorage(), manifest_path=tmp_dirs / "m_pe.json")
        assert fsm_pe.run_cycle(source_df=build_source_df(5))["reason"] == "probe_failed"

        # 4. Extract error (missing event_timestamp)
        bad_df = pd.DataFrame({"source_id": ["A"], "amount": [1.0]})
        assert "extract_error" in fsm_bare.run_cycle(source_df=bad_df)["reason"]

        # 5. Transform error
        fsm_t = AegisLakeFSM(manifest_path=tmp_dirs / "m_t.json")
        fsm_t._do_transform = lambda df: (_ for _ in ()).throw(RuntimeError("tx boom"))
        assert "transform_error" in fsm_t.run_cycle(source_df=build_source_df(5))["reason"]

        # 6. Load error & db_sync error & reconcile mismatch
        class BadLoadStorage:
            def probe(self): return True
            def atomic_write(self, df): raise RuntimeError("disk full")
        fsm_l = AegisLakeFSM(storage_engine=BadLoadStorage(), manifest_path=tmp_dirs / "m_l.json")
        assert "load_error" in fsm_l.run_cycle(source_df=build_source_df(5))["reason"]

        class BadDBSync:
            def batch_sync(self, df): raise RuntimeError("db down")
        class MismatchStorage:
            def probe(self): return True
            def atomic_write(self, df): pass
            def row_count(self): return 0
        fsm_db = AegisLakeFSM(
            storage_engine=MismatchStorage(),
            db_sync=BadDBSync(),
            manifest_path=tmp_dirs / "m_db.json",
        )
        assert fsm_db.run_cycle(source_df=build_source_df(5))["success"] is True

        # 7. _do_extract with None watermark & is_corrupt edge cases
        with pytest.raises(ValueError, match="watermark must not be None"):
            fsm_bare._do_extract(build_source_df(5), None)
        corrupt_df = pd.DataFrame({
            "source_id": ["A", "B"],
            "event_timestamp": [None, "not_a_num"],
            "amount": [1.0, 2.0],
            "label": [0, 1],
        })
        clean, quar = fsm_bare._do_transform(corrupt_df)
        assert len(clean) == 0 and len(quar) == 2

    def test_fastapi_endpoints(self):
        from fastapi.testclient import TestClient
        from backend.app import app

        client = TestClient(app)
        assert client.get("/").status_code == 200
        assert client.get("/health").status_code == 200
        assert client.get("/state").status_code == 200
        assert client.get("/metrics").status_code == 200
        assert client.get("/benchmark").status_code == 200
        assert client.get("/storage/stats").status_code == 200
        assert client.get("/quarantine/list").status_code == 200
        assert client.post("/ingest", json={"n_rows": 30, "seed": 3}).status_code == 200
        assert client.post("/simulate-fault", json={"fault": "invalid_fault", "active": True}).status_code == 400
        assert client.post("/reconcile").status_code == 200
        assert client.post("/quarantine/replay").status_code == 200


