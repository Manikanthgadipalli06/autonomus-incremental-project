"""
AegisLake™ – data_loader.py
Chronological unix_time-sorted data loader with deterministic 60/20/20 split.

Responsibilities:
  1. Load real data from CSV/Parquet if available in data/
  2. Synthetic fallback generator when no real source exists
  3. Sort ascending on event_timestamp (unix float)
  4. Slice into Reference (60%), Tuning (20%), Acceptance (20%) splits
  5. Provide cold-start guard so the ML evaluator can handle <10 rows
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Dict, Tuple

import pandas as pd
import numpy as np

logger = logging.getLogger(__name__)

DATA_DIR = Path(__file__).parent.parent / "data"

# ─────────────────────────── Split Ratios ──────────────────────────────────

REFERENCE_FRAC = 0.60
TUNING_FRAC    = 0.20
ACCEPTANCE_FRAC = 0.20

# ─────────────────────────── Public API ────────────────────────────────────


def load_and_split(
    n_synthetic: int = 500,
    seed: int = 42,
    use_real: bool = True,
) -> Dict[str, pd.DataFrame]:
    """
    Load data (real or synthetic), sort chronologically, split 60/20/20.

    Returns:
        {
          "reference":   DataFrame (60%)
          "tuning":      DataFrame (20%)
          "acceptance":  DataFrame (20%)
          "full":        DataFrame (100%)
        }
    """
    df = _try_load_real(max_rows=n_synthetic) if use_real else None
    if df is None:
        df = _generate_synthetic(n_synthetic, seed)
    df = _sort_chronologically(df)
    splits = _split(df)
    logger.info(
        "DataLoader | total=%d reference=%d tuning=%d acceptance=%d",
        len(df),
        len(splits["reference"]),
        len(splits["tuning"]),
        len(splits["acceptance"]),
    )
    return splits


def get_feature_label_arrays(
    df: pd.DataFrame,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Extract feature matrix X and label vector y from DataFrame.
    Features: event_timestamp, amount (and any numeric column except label).
    Label: 'label' column (binary int).
    """
    exclude = {"source_id", "label"}
    feature_cols = [
        c for c in df.columns if c not in exclude and pd.api.types.is_numeric_dtype(df[c])
    ]
    if not feature_cols:
        raise ValueError("No numeric feature columns found in DataFrame")
    X = df[feature_cols].fillna(0.0).values.astype(np.float64)
    y = df["label"].fillna(0).values.astype(int) if "label" in df.columns else np.zeros(len(df), dtype=int)
    return X, y


def cold_start_guard(df: pd.DataFrame, min_rows: int = 10) -> bool:
    """Return True if DataFrame has sufficient rows for ML training."""
    return len(df) >= min_rows


# ─────────────────────────── Internal Helpers ──────────────────────────────


def _normalize_schema(df: pd.DataFrame) -> pd.DataFrame | None:
    """Normalize canonical or credit_card_transactions.csv columns."""
    if "event_timestamp" in df.columns:
        return df
    if {"unix_time", "amt", "is_fraud"}.issubset(df.columns):
        source_ids = (
            df["trans_num"].astype(str)
            if "trans_num" in df.columns
            else [f"TXN_{i:06d}" for i in range(len(df))]
        )
        return pd.DataFrame(
            {
                "source_id": source_ids,
                "event_timestamp": pd.to_numeric(df["unix_time"], errors="coerce").astype(float),
                "amount": pd.to_numeric(df["amt"], errors="coerce").astype(float),
                "label": pd.to_numeric(df["is_fraud"], errors="coerce").fillna(0).astype(int),
            }
        )
    return None


def _try_load_real(max_rows: int | None = None) -> pd.DataFrame | None:
    """
    Attempt to load real data from data/ directory.
    Accepts: CSV, Parquet (including credit_card_transactions*.csv). Returns None if nothing found.
    """
    if not DATA_DIR.exists():
        return None

    for pattern in ("*.parquet", "*.csv"):
        files = sorted(DATA_DIR.glob(pattern))
        for f in files:
            if "aegislake_events" in f.name:
                continue  # Skip our own output file
            try:
                if f.suffix == ".parquet":
                    df = pd.read_parquet(f)
                    if max_rows is not None and len(df) > max_rows:
                        df = df.head(max_rows)
                else:
                    df = pd.read_csv(f, nrows=max_rows)
                norm = _normalize_schema(df)
                if norm is not None:
                    logger.info("Loaded real data from %s (%d rows)", f, len(norm))
                    return norm
            except Exception as exc:
                logger.warning("Could not load %s: %s", f, exc)
    return None


def _generate_synthetic(n: int, seed: int) -> pd.DataFrame:
    """
    Generate synthetic credit-transaction-like data with:
    - Chronologically ordered unix timestamps
    - Skewed class distribution (70% negative, 30% positive)
    - Normally distributed amounts with outliers
    """
    rng = np.random.default_rng(seed)
    base_ts = 1_700_000_000.0  # 2023-11-15 ~00:00 UTC

    # Timestamps: monotonically increasing with jitter
    deltas = rng.exponential(scale=60.0, size=n)  # avg 1 minute between events
    timestamps = base_ts + np.cumsum(deltas)

    # Amounts: log-normal, some negatives for reversals
    amounts = rng.lognormal(mean=4.0, sigma=1.2, size=n).round(2)
    reversal_mask = rng.random(n) < 0.08
    amounts[reversal_mask] *= -1.0

    # Labels: 30% fraud
    labels = (rng.random(n) < 0.30).astype(int)

    # Source IDs
    source_ids = [f"TXN_{i:06d}" for i in range(n)]

    df = pd.DataFrame(
        {
            "source_id": source_ids,
            "event_timestamp": timestamps,
            "amount": amounts,
            "label": labels,
        }
    )
    logger.info("Generated synthetic dataset: %d rows, seed=%d", n, seed)
    return df


def _sort_chronologically(df: pd.DataFrame) -> pd.DataFrame:
    """Sort ascending on event_timestamp (unix float)."""
    if "event_timestamp" not in df.columns:
        logger.warning("No event_timestamp column; returning unsorted")
        return df
    return df.sort_values("event_timestamp", ascending=True).reset_index(drop=True)


def _split(df: pd.DataFrame) -> Dict[str, pd.DataFrame]:
    """
    Deterministic time-ordered 60/20/20 split.
    No shuffling: preserves temporal ordering to prevent data leakage.
    """
    n = len(df)
    ref_end  = int(n * REFERENCE_FRAC)
    tune_end = ref_end + int(n * TUNING_FRAC)

    reference  = df.iloc[:ref_end].copy()
    tuning     = df.iloc[ref_end:tune_end].copy()
    acceptance = df.iloc[tune_end:].copy()

    return {
        "reference":  reference,
        "tuning":     tuning,
        "acceptance": acceptance,
        "full":       df,
    }


if __name__ == "__main__":
    import json
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    splits = load_and_split(n_synthetic=300)
    summary = {k: len(v) for k, v in splits.items()}
    print("Split sizes:", json.dumps(summary, indent=2))
    X, y = get_feature_label_arrays(splits["reference"])
    print(f"Feature matrix: {X.shape}, label distribution: {dict(zip(*np.unique(y, return_counts=True)))}")

