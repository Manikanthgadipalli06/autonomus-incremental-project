"""
AegisLake™ – run_benchmark.py
Side-by-side benchmark: Baseline SQL (dbt-core #9997 stall) vs Autonomous FSM.

Usage:
    python run_benchmark.py
    python run_benchmark.py --rows 500 --seed 123 --runs 3

Output:
  - Console table with Δ-rows, latency, MTTR
  - logs/benchmark_results.json (append-only)
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from pathlib import Path

ROOT = Path(__file__).parent
sys.path.insert(0, str(ROOT / "src"))

from baseline_dbt_sim import baseline_dbt_incremental, aegislake_incremental, build_source_df
from fsm_controller import AegisLakeFSM
from storage_engine import StorageEngine
from data_loader import load_and_split
from metrics import MetricsLogger

logging.basicConfig(
    level=logging.WARNING,
    format="%(levelname)s %(message)s",
)
logger = logging.getLogger("benchmark")

RESULTS_PATH = ROOT / "logs" / "benchmark_results.json"
RESULTS_PATH.parent.mkdir(parents=True, exist_ok=True)

# ─────────────────────────── Banner ────────────────────────────────────────

BANNER = r"""
╔══════════════════════════════════════════════════════════════════════════╗
║          AegisLake™ – Benchmark Runner          Team ID: DEAI-09        ║
║   Baseline SQL (dbt-core #9997) vs Autonomous 7-State FSM               ║
╚══════════════════════════════════════════════════════════════════════════╝
"""

# ─────────────────────────── Baseline Benchmark ────────────────────────────

def run_baseline_benchmark(source_df, n_runs: int) -> dict:
    """
    Simulate n_runs of the baseline dbt incremental model.
    First run always has empty target → silent stall.
    """
    timings = []
    stall_count = 0
    total_rows = 0

    target_df = None  # Empty on first run
    for i in range(n_runs):
        t0 = time.perf_counter()
        rows, wm, diagnosis = baseline_dbt_incremental(source_df, target_df)
        elapsed = time.perf_counter() - t0
        timings.append(elapsed)
        total_rows += rows
        if rows == 0 and wm is None:
            stall_count += 1
        # Feed output back as next target (simulate cumulative state)
        import pandas as pd
        target_df = source_df.head(min(rows, len(source_df))) if rows > 0 else pd.DataFrame()

    return {
        "mode": "Baseline dbt SQL (issue #9997)",
        "n_runs": n_runs,
        "total_rows_ingested": total_rows,
        "stall_count": stall_count,
        "avg_latency_s": round(sum(timings) / len(timings), 6),
        "total_latency_s": round(sum(timings), 6),
        "stall_rate": f"{stall_count / n_runs * 100:.1f}%",
    }


# ─────────────────────────── AegisLake FSM Benchmark ──────────────────────

def run_aegislake_benchmark(n_rows: int, seed: int, n_runs: int) -> dict:
    """
    Run n_runs of the AegisLake FSM ingestion cycle.
    Uses a fresh StorageEngine per benchmark so state is clean.
    """
    import tempfile, shutil
    tmp_dir = Path(tempfile.mkdtemp(prefix="aegislake_bench_"))
    try:
        storage = StorageEngine(
            data_dir=tmp_dir / "data",
            quarantine_dir=tmp_dir / "quarantine",
        )
        metrics = MetricsLogger(tmp_dir / "bench_log.json")
        fsm = AegisLakeFSM(
            storage_engine=storage,
            metrics_logger=metrics,
            manifest_path=tmp_dir / "state_manifest.json",
        )

        total_rows = 0
        stall_count = 0
        mttrs = []

        splits = load_and_split(n_synthetic=n_rows, seed=seed)

        for i in range(n_runs):
            # Give each run a fresh slice to simulate new arrivals
            import pandas as pd
            slice_size = max(10, n_rows // n_runs)
            start_idx = (i * slice_size) % len(splits["full"])
            end_idx = min(start_idx + slice_size, len(splits["full"]))
            chunk = splits["full"].iloc[start_idx:end_idx].copy()

            # Offset timestamps so each run has genuinely new rows
            ts_offset = i * 1_000_000.0
            chunk["event_timestamp"] = chunk["event_timestamp"] + ts_offset

            result = fsm.run_cycle(source_df=chunk)
            rows = result.get("rows", 0)
            total_rows += rows
            if not result.get("success"):
                stall_count += 1
            if result.get("mttr") is not None:
                mttrs.append(result["mttr"])

        return {
            "mode": "AegisLake™ 7-State FSM (DEAI-09)",
            "n_runs": n_runs,
            "total_rows_ingested": total_rows,
            "stall_count": stall_count,
            "avg_latency_s": round(sum(mttrs) / len(mttrs), 6) if mttrs else 0,
            "total_latency_s": round(sum(mttrs), 6),
            "stall_rate": f"{stall_count / n_runs * 100:.1f}%",
            "avg_mttr_s": round(sum(mttrs) / len(mttrs), 6) if mttrs else 0,
        }
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


# ─────────────────────────── Report ────────────────────────────────────────

def print_report(baseline: dict, aegislake: dict) -> None:
    fix = baseline["stall_count"] > 0 and aegislake["stall_count"] == 0

    print(BANNER)
    print(f"{'Metric':<30} {'Baseline SQL':>20} {'AegisLake FSM':>20}")
    print("─" * 72)

    metrics_map = [
        ("Mode", "mode"),
        ("Runs", "n_runs"),
        ("Total rows ingested", "total_rows_ingested"),
        ("Stall count", "stall_count"),
        ("Stall rate", "stall_rate"),
        ("Avg latency (s)", "avg_latency_s"),
        ("Total latency (s)", "total_latency_s"),
    ]
    for label, key in metrics_map:
        b = str(baseline.get(key, "N/A"))
        a = str(aegislake.get(key, "N/A"))
        print(f"{label:<30} {b:>20} {a:>20}")

    print("─" * 72)
    print(f"\n{'dbt-core #9997 FIX VERIFIED':<30} {'':>20} {str(fix):>20}")
    print()
    if fix:
        print("✅  AegisLake eliminated the silent watermark stall.")
        print("    Baseline ingested 0 rows on first run; AegisLake ingested >0.")
    else:
        print("⚠️  Fix not verified – check baseline / FSM configuration.")
    print()


# ─────────────────────────── Main ──────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="AegisLake™ Benchmark Runner (DEAI-09)")
    parser.add_argument("--rows",  type=int, default=200,  help="Synthetic rows per run")
    parser.add_argument("--seed",  type=int, default=42,   help="RNG seed")
    parser.add_argument("--runs",  type=int, default=3,    help="Number of ingestion cycles")
    args = parser.parse_args()

    source_df = build_source_df(args.rows)

    print(f"Running {args.runs} cycles | {args.rows} rows | seed={args.seed}")

    baseline_result = run_baseline_benchmark(source_df, args.runs)
    aegislake_result = run_aegislake_benchmark(args.rows, args.seed, args.runs)

    print_report(baseline_result, aegislake_result)

    # Persist results
    combined = {
        "baseline":  baseline_result,
        "aegislake": aegislake_result,
        "fix_verified": baseline_result["stall_count"] > 0 and aegislake_result["stall_count"] == 0,
    }
    with open(RESULTS_PATH, "a") as f:
        f.write(json.dumps(combined, default=str) + "\n")
    print(f"Results appended to {RESULTS_PATH}")


if __name__ == "__main__":
    main()

