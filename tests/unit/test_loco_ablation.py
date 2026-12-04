"""
tests/unit/test_loco_ablation.py
Unit tests for generalized Leave-One-Covariate-Out (LOCO) inference engine.
"""
import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.models.ablation import (
    LOCOSuiteResult,
    get_retention_feature_blocks,
    run_loco_ablation,
)


def test_loco_identifies_signal_vs_noise_blocks():
    rng = np.random.default_rng(42)
    n = 400
    groups = np.repeat(np.arange(100), 4)

    sig_1 = rng.normal(0, 1, size=n)
    sig_2 = rng.normal(0, 1, size=n)
    noise_1 = rng.normal(0, 1, size=n)
    noise_2 = rng.normal(0, 1, size=n)

    logits = 1.8 * sig_1 - 1.2 * sig_2
    probs = 1.0 / (1.0 + np.exp(-logits))
    y = rng.binomial(1, probs)

    X = pd.DataFrame({
        "signal_a": sig_1,
        "signal_b": sig_2,
        "noise_a": noise_1,
        "noise_b": noise_2,
    })

    estimator = Pipeline([
        ("scaler", StandardScaler()),
        ("clf", LogisticRegression(max_iter=500, random_state=42)),
    ])

    suite = run_loco_ablation(
        estimator=estimator,
        X=X,
        y=pd.Series(y),
        feature_blocks={
            "True_Signal_Block": ["signal_a", "signal_b"],
            "Pure_Noise_Block": ["noise_a", "noise_b"],
        },
        groups=pd.Series(groups),
        n_splits=4,
        random_state=42,
    )

    assert isinstance(suite, LOCOSuiteResult)
    by_name = {r.block_name: r for r in suite.block_results}

    sig_res = by_name["True_Signal_Block"]
    noise_res = by_name["Pure_Noise_Block"]

    assert sig_res.delta_auroc > 0.25
    assert sig_res.is_statistically_significant is True
    assert sig_res.delta_brier < -0.05  # Removing true signal increases Brier loss

    assert abs(noise_res.delta_auroc) < 0.05
    assert noise_res.is_statistically_significant is False

    df_summary = suite.to_dataframe()
    assert len(df_summary) == 2
    assert set(df_summary["Feature Block"]) == {"True_Signal_Block", "Pure_Noise_Block"}


def test_loco_raises_when_all_features_dropped():
    X = pd.DataFrame({"f1": [0.1, 0.2, 0.8, 0.9], "f2": [1.0, 0.0, 1.0, 0.0]})
    y = pd.Series([0, 0, 1, 1])
    clf = LogisticRegression()
    with pytest.raises(ValueError, match="leaves empty matrix"):
        run_loco_ablation(clf, X, y, feature_blocks={"All": ["f1", "f2"]}, n_splits=2)


def test_get_retention_feature_blocks_mapping():
    cols = [
        "Age", "Gender_enc", "Sem_GPA", "gpa_slope", "Attendance",
        "Work_Hours", "Financial_Stress", "Scholarship_enc",
    ]
    blocks = get_retention_feature_blocks(cols)
    assert blocks["DLSM_Demographics_Overlap"] == ["Age", "Gender_enc"]
    assert "Sem_GPA" in blocks["Academic_Performance"]
    assert "gpa_slope" in blocks["Trajectory_Dynamics"]
    assert "Attendance" in blocks["Engagement_Telemetry"]
    assert "Financial_Stress" in blocks["Financial_Burden"]
