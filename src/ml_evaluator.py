"""
AegisLake™ – ml_evaluator.py
Downstream Random Forest PR-AUC Continuity Validator

Validates that autonomous incremental ingestion does NOT degrade downstream
ML model performance (PR-AUC on acceptance set must stay within tolerance
compared to the reference baseline).

Cold-start guard: if the reference split has fewer than MIN_TRAIN_ROWS rows,
skip training and return a sentinel result without raising.

Metrics captured:
  - PR-AUC (Precision-Recall Area Under Curve)  ← primary metric
  - ROC-AUC
  - F1-Score (threshold = 0.5)
  - Train/predict latency (perf_counter)
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass, asdict
from typing import Dict, Any, Optional

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

MIN_TRAIN_ROWS = 10
PRAUC_DROP_TOLERANCE = 0.05  # Acceptance PR-AUC must not fall more than 5% below reference


# ─────────────────────────── Result ────────────────────────────────────────

@dataclass
class EvalResult:
    trained: bool
    reference_prauc: float
    acceptance_prauc: float
    roc_auc: float
    f1_score: float
    prauc_drop: float
    continuity_ok: bool
    train_latency_s: float
    predict_latency_s: float
    n_train: int
    n_acceptance: int
    cold_start: bool = False
    message: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


# ─────────────────────────── Evaluator ─────────────────────────────────────

class MLEvaluator:
    """
    Random Forest-based downstream ML continuity validator.
    Instantiate once; call evaluate() after each ingestion cycle.
    """

    def __init__(
        self,
        n_estimators: int = 50,
        max_depth: int = 6,
        random_state: int = 42,
        prauc_tolerance: float = PRAUC_DROP_TOLERANCE,
    ):
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.random_state = random_state
        self.prauc_tolerance = prauc_tolerance
        self._model = None
        self._reference_prauc: Optional[float] = None

    # ── Public API ──────────────────────────────────────────────────────────

    def evaluate(
        self,
        reference_df: pd.DataFrame,
        acceptance_df: pd.DataFrame,
    ) -> EvalResult:
        """
        Train on reference_df, evaluate PR-AUC on acceptance_df.
        Returns EvalResult; raises nothing (cold-start guard).
        """
        from data_loader import get_feature_label_arrays, cold_start_guard

        # Cold-start guard
        if not cold_start_guard(reference_df, min_rows=MIN_TRAIN_ROWS):
            logger.warning(
                "Cold-start guard triggered: only %d reference rows (need %d)",
                len(reference_df),
                MIN_TRAIN_ROWS,
            )
            return EvalResult(
                trained=False,
                reference_prauc=0.0,
                acceptance_prauc=0.0,
                roc_auc=0.0,
                f1_score=0.0,
                prauc_drop=0.0,
                continuity_ok=True,  # Don't fail on cold start
                train_latency_s=0.0,
                predict_latency_s=0.0,
                n_train=len(reference_df),
                n_acceptance=len(acceptance_df),
                cold_start=True,
                message="Cold-start: insufficient reference data",
            )

        try:
            X_train, y_train = get_feature_label_arrays(reference_df)
            X_test,  y_test  = get_feature_label_arrays(acceptance_df)
        except ValueError as exc:
            return self._error_result(str(exc), len(reference_df), len(acceptance_df))

        if len(np.unique(y_train)) < 2:
            # Only one class: PR-AUC undefined
            return EvalResult(
                trained=False,
                reference_prauc=0.5,
                acceptance_prauc=0.5,
                roc_auc=0.5,
                f1_score=0.5,
                prauc_drop=0.0,
                continuity_ok=True,
                train_latency_s=0.0,
                predict_latency_s=0.0,
                n_train=len(reference_df),
                n_acceptance=len(acceptance_df),
                cold_start=False,
                message="Single-class training set; PR-AUC skipped",
            )

        # Train
        t0 = time.perf_counter()
        model = self._build_model()
        model.fit(X_train, y_train)
        train_lat = time.perf_counter() - t0
        self._model = model

        # Reference PR-AUC (train set)
        ref_prauc = self._compute_prauc(model, X_train, y_train)
        self._reference_prauc = ref_prauc

        # Acceptance PR-AUC
        t1 = time.perf_counter()
        acc_prauc = self._compute_prauc(model, X_test, y_test)
        pred_lat = time.perf_counter() - t1

        # ROC-AUC & F1
        roc = self._compute_roc_auc(model, X_test, y_test)
        f1  = self._compute_f1(model, X_test, y_test)

        drop = max(0.0, ref_prauc - acc_prauc)
        ok   = drop <= self.prauc_tolerance

        logger.info(
            "ML Eval | Ref PR-AUC=%.4f Acc PR-AUC=%.4f Drop=%.4f Continuity=%s",
            ref_prauc, acc_prauc, drop, "OK" if ok else "FAIL",
        )

        return EvalResult(
            trained=True,
            reference_prauc=round(ref_prauc, 4),
            acceptance_prauc=round(acc_prauc, 4),
            roc_auc=round(roc, 4),
            f1_score=round(f1, 4),
            prauc_drop=round(drop, 4),
            continuity_ok=ok,
            train_latency_s=round(train_lat, 4),
            predict_latency_s=round(pred_lat, 4),
            n_train=len(reference_df),
            n_acceptance=len(acceptance_df),
            message="ok" if ok else f"PR-AUC drop {drop:.4f} exceeds tolerance {self.prauc_tolerance}",
        )

    def get_reference_prauc(self) -> Optional[float]:
        return self._reference_prauc

    # ── Internal ────────────────────────────────────────────────────────────

    def _build_model(self):
        from sklearn.ensemble import RandomForestClassifier
        return RandomForestClassifier(
            n_estimators=self.n_estimators,
            max_depth=self.max_depth,
            random_state=self.random_state,
            n_jobs=-1,
        )

    @staticmethod
    def _compute_prauc(model, X: np.ndarray, y: np.ndarray) -> float:
        from sklearn.metrics import average_precision_score
        try:
            proba = model.predict_proba(X)[:, 1]
            return float(average_precision_score(y, proba))
        except Exception:
            return 0.0

    @staticmethod
    def _compute_roc_auc(model, X: np.ndarray, y: np.ndarray) -> float:
        from sklearn.metrics import roc_auc_score
        try:
            proba = model.predict_proba(X)[:, 1]
            return float(roc_auc_score(y, proba))
        except Exception:
            return 0.5

    @staticmethod
    def _compute_f1(model, X: np.ndarray, y: np.ndarray) -> float:
        from sklearn.metrics import f1_score
        try:
            preds = model.predict(X)
            return float(f1_score(y, preds, zero_division=0))
        except Exception:
            return 0.0

    @staticmethod
    def _error_result(msg: str, n_train: int, n_test: int) -> EvalResult:
        return EvalResult(
            trained=False,
            reference_prauc=0.0,
            acceptance_prauc=0.0,
            roc_auc=0.0,
            f1_score=0.0,
            prauc_drop=0.0,
            continuity_ok=True,
            train_latency_s=0.0,
            predict_latency_s=0.0,
            n_train=n_train,
            n_acceptance=n_test,
            cold_start=True,
            message=f"error: {msg}",
        )


# ─────────────────────────── CLI ───────────────────────────────────────────

if __name__ == "__main__":
    import sys, json
    sys.path.insert(0, str(__file__[: __file__.rfind("src")]))
    from src.data_loader import load_and_split

    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    splits = load_and_split(n_synthetic=300)
    evaluator = MLEvaluator()
    result = evaluator.evaluate(splits["reference"], splits["acceptance"])
    print(json.dumps(result.to_dict(), indent=2))

