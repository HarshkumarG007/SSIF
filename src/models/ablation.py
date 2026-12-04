"""
ablation.py — Generalized Leave-One-Covariate-Out (LOCO) Inference Engine
Student Success Intelligence Framework (SSIF)

Quantifies the marginal predictive value (Delta AUROC, Delta PR-AUC,
Delta Brier Score, Delta ECE) of any feature or arbitrary feature block using
paired cross-validation folds (GroupKFold when `groups` is provided per RULE-004,
otherwise StratifiedKFold).

Sign convention (Full minus Reduced / Augmented minus Baseline):
  - delta_auroc  > 0 : Feature block improves discrimination
  - delta_pr_auc > 0 : Feature block improves precision-recall under imbalance
  - delta_brier  < 0 : Feature block improves calibration (lower Brier loss)
  - delta_ece    < 0 : Feature block reduces expected calibration error

Governed by:
  - RULE-004: GroupKFold grouping by Student_ID for panel data
  - RULE-006: Baseline vs complexity empirical deltas
  - RULE-019: Null effects reported honestly without inflation
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.base import BaseEstimator, clone
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from sklearn.model_selection import GroupKFold, StratifiedKFold

from src.logger import get_module_logger
from src.models.base import (
    ClassificationMetrics,
    compute_classification_metrics,
    compute_ece,
    evaluate_grouped_model,
)
from src.reproducibility import resolve_seed

logger = get_module_logger("models.ablation")


@dataclass
class LOCOBlockResult:
    """Empirical paired cross-validation impact of removing or adding a feature block."""
    block_name: str
    block_features: list[str]
    full_metrics: ClassificationMetrics
    reduced_metrics: ClassificationMetrics
    delta_auroc: float
    delta_pr_auc: float
    delta_brier: float
    delta_ece: float
    ci_95_auroc: tuple[float, float]
    paired_t_stat: float
    p_value: float
    is_statistically_significant: bool
    fold_deltas_auroc: list[float] = field(default_factory=list)


@dataclass
class LOCOSuiteResult:
    """Consolidated Leave-One-Covariate-Out results across multiple feature blocks."""
    model_name: str
    n_samples: int
    n_splits: int
    full_metrics: ClassificationMetrics
    block_results: list[LOCOBlockResult]

    def to_dataframe(self) -> pd.DataFrame:
        rows = []
        for r in self.block_results:
            rows.append({
                "Feature Block": r.block_name,
                "N Features": len(r.block_features),
                "Full AUROC": round(r.full_metrics.auroc, 4),
                "Without-Block AUROC": round(r.reduced_metrics.auroc, 4),
                "Delta AUROC": round(r.delta_auroc, 5),
                "95% CI Lower": round(r.ci_95_auroc[0], 5),
                "95% CI Upper": round(r.ci_95_auroc[1], 5),
                "Delta PR-AUC": round(r.delta_pr_auc, 5),
                "Delta Brier": round(r.delta_brier, 5),
                "p-value": round(r.p_value, 4),
                "Significant": r.is_statistically_significant,
            })
        return pd.DataFrame(rows)


def _evaluate_cv_model(
    estimator: BaseEstimator,
    X: pd.DataFrame,
    y: pd.Series | np.ndarray,
    groups: pd.Series | np.ndarray | None,
    model_name: str,
    feature_set: str,
    n_splits: int,
    seed: int,
) -> ClassificationMetrics:
    """Uniformly evaluate an estimator under GroupKFold (if grouped) or StratifiedKFold."""
    if groups is not None:
        metrics, _ = evaluate_grouped_model(
            estimator,
            X,
            y if isinstance(y, pd.Series) else pd.Series(y),
            groups if isinstance(groups, pd.Series) else pd.Series(groups),
            model_name=model_name,
            feature_set=feature_set,
            n_splits=n_splits,
            random_state=seed,
        )
        return metrics

    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    X_mat = X.values if isinstance(X, pd.DataFrame) else np.asarray(X)
    y_arr = np.asarray(y)
    oof_probs = np.zeros(len(y_arr), dtype=float)
    fold_aurocs, fold_pr_aucs, fold_briers, fold_eces = [], [], [], []

    for train_idx, test_idx in skf.split(X_mat, y_arr):
        clf = clone(estimator)
        clf.fit(X_mat[train_idx], y_arr[train_idx])
        probs = (
            clf.predict_proba(X_mat[test_idx])[:, 1]
            if hasattr(clf, "predict_proba")
            else clf.predict(X_mat[test_idx]).astype(float)
        )
        oof_probs[test_idx] = probs
        fold_aurocs.append(float(roc_auc_score(y_arr[test_idx], probs)))
        fold_pr_aucs.append(float(average_precision_score(y_arr[test_idx], probs)))
        fold_briers.append(float(brier_score_loss(y_arr[test_idx], probs)))
        fold_eces.append(compute_ece(y_arr[test_idx], probs))

    return compute_classification_metrics(
        y_true=y_arr,
        y_prob=oof_probs,
        model_name=model_name,
        feature_set=feature_set,
        fold_aurocs=fold_aurocs,
        fold_pr_aucs=fold_pr_aucs,
        fold_briers=fold_briers,
        fold_eces=fold_eces,
    )


def compute_paired_block_stats(
    full_metrics: ClassificationMetrics,
    reduced_metrics: ClassificationMetrics,
    block_name: str,
    block_features: Sequence[str],
    alpha: float = 0.05,
    min_meaningful_delta: float = 0.005,
) -> LOCOBlockResult:
    """Compute paired fold-level deltas, confidence intervals, and hypothesis tests."""
    delta_auroc = float(full_metrics.auroc - reduced_metrics.auroc)
    delta_pr = float(full_metrics.pr_auc - reduced_metrics.pr_auc)
    delta_brier = float(full_metrics.brier_score - reduced_metrics.brier_score)
    delta_ece = float(full_metrics.ece - reduced_metrics.ece)

    fold_diffs = np.asarray(full_metrics.fold_aurocs, dtype=float) - np.asarray(
        reduced_metrics.fold_aurocs, dtype=float
    )
    k = len(fold_diffs)
    if k < 2 or float(np.std(fold_diffs, ddof=1)) < 1e-15:
        t_stat, p_val = 0.0, 1.0
        ci = (delta_auroc, delta_auroc)
    else:
        t_res = stats.ttest_1samp(fold_diffs, popmean=0.0)
        t_stat = float(t_res.statistic)
        p_val = float(t_res.pvalue)
        mean_diff = float(np.mean(fold_diffs))
        se_diff = float(np.std(fold_diffs, ddof=1) / np.sqrt(k))
        t_crit = float(stats.t.ppf(1.0 - alpha / 2.0, df=k - 1))
        ci = (mean_diff - t_crit * se_diff, mean_diff + t_crit * se_diff)

    is_sig = bool(p_val < alpha and abs(delta_auroc) >= min_meaningful_delta)

    return LOCOBlockResult(
        block_name=block_name,
        block_features=list(block_features),
        full_metrics=full_metrics,
        reduced_metrics=reduced_metrics,
        delta_auroc=delta_auroc,
        delta_pr_auc=delta_pr,
        delta_brier=delta_brier,
        delta_ece=delta_ece,
        ci_95_auroc=ci,
        paired_t_stat=t_stat,
        p_value=p_val,
        is_statistically_significant=is_sig,
        fold_deltas_auroc=fold_diffs.tolist(),
    )


def run_loco_ablation(
    estimator: BaseEstimator,
    X: pd.DataFrame,
    y: pd.Series | np.ndarray,
    feature_blocks: Mapping[str, Sequence[str]],
    groups: pd.Series | np.ndarray | None = None,
    model_name: str = "LOCO Estimator",
    n_splits: int = 5,
    random_state: int | None = None,
    alpha: float = 0.05,
    min_meaningful_delta: float = 0.005,
    full_metrics: ClassificationMetrics | None = None,
) -> LOCOSuiteResult:
    """
    Execute Leave-One-Covariate-Out inference across arbitrary named feature blocks.

    For each block B in `feature_blocks`, fits M_{-B} on `X` minus B using identical CV splits,
    comparing against the full model M_full.
    """
    seed = resolve_seed(random_state)
    all_cols = list(X.columns)

    if full_metrics is None:
        full_metrics = _evaluate_cv_model(
            estimator=estimator,
            X=X,
            y=y,
            groups=groups,
            model_name=f"{model_name} (Full)",
            feature_set=f"All Features ({len(all_cols)})",
            n_splits=n_splits,
            seed=seed,
        )

    block_results: list[LOCOBlockResult] = []
    for block_name, raw_cols in feature_blocks.items():
        present_cols = [c for c in raw_cols if c in X.columns]
        if not present_cols:
            logger.warning("[LOCO] Skipping block '%s': none of %s found in X.", block_name, list(raw_cols))
            continue

        remaining_cols = [c for c in all_cols if c not in present_cols]
        if not remaining_cols:
            raise ValueError(
                f"Cannot run LOCO for block '{block_name}': dropping all {len(all_cols)} features leaves empty matrix."
            )

        reduced_metrics = _evaluate_cv_model(
            estimator=estimator,
            X=X[remaining_cols],
            y=y,
            groups=groups,
            model_name=f"{model_name} (-{block_name})",
            feature_set=f"Without {block_name} ({len(remaining_cols)} features)",
            n_splits=n_splits,
            seed=seed,
        )
        block_res = compute_paired_block_stats(
            full_metrics=full_metrics,
            reduced_metrics=reduced_metrics,
            block_name=block_name,
            block_features=present_cols,
            alpha=alpha,
            min_meaningful_delta=min_meaningful_delta,
        )
        block_results.append(block_res)
        logger.info(
            "[LOCO] Block '%s' (%d cols): dAUROC=%+.5f, dPR-AUC=%+.5f, p=%.4f",
            block_name, len(present_cols), block_res.delta_auroc, block_res.delta_pr_auc, block_res.p_value
        )

    return LOCOSuiteResult(
        model_name=model_name,
        n_samples=len(X),
        n_splits=n_splits,
        full_metrics=full_metrics,
        block_results=block_results,
    )


def get_retention_feature_blocks(columns: Sequence[str]) -> dict[str, list[str]]:
    """Map retention columns into canonical domain feature blocks for LOCO attribution."""
    col_set = set(columns)
    blocks = {
        "DLSM_Demographics_Overlap": ["Age", "Gender_enc"],
        "Trajectory_Dynamics": [
            "n_prior_semesters", "is_single_semester", "gpa_slope", "gpa_velocity",
            "gpa_volatility", "gpa_recent_mean", "gpa_trajectory_type",
            "attendance_slope", "attendance_delta", "lms_slope", "lms_delta",
            "cumulative_failed_courses", "cumulative_advising_visits",
            "decline_index", "recovery_index",
        ],
        "Academic_Performance": ["Sem_GPA", "Failed_Courses", "Course_Load"],
        "Engagement_Telemetry": ["Attendance", "LMS_Logins", "Advising_Visits"],
        "Financial_Burden": [
            "Family_Income", "Household_Size", "Tuition_Base", "Work_Hours",
            "Emergency_Expense", "Financial_Stress", "Scholarship_enc",
            "First_Generation_enc", "Housing_Status_enc",
        ],
    }
    return {
        name: [c for c in cols if c in col_set]
        for name, cols in blocks.items()
        if any(c in col_set for c in cols)
    }
