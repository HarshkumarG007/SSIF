"""
tests/unit/test_model_registry.py
Unit tests for model registry serialization, deserialization, bootstrap CIs,
conditional salary estimation, retention calibration, and causal DML artifact lookup.
"""
import numpy as np
import pytest
import sklearn
from sklearn.linear_model import LogisticRegression

from src.explainability.recourse import StudentProfile
from src.models import registry
from src.models.registry import (
    evaluate_candidate_readiness,
    load_model,
    predict_retention_prob,
    query_causal_estimate,
    save_model,
    score_retention_profile,
    train_and_save_placement_model,
    train_and_save_retention_model,
    train_and_save_salary_model,
)


def test_save_and_load_model(tmp_path):
    clf = LogisticRegression()
    X = np.array([[1.0], [2.0], [3.0], [4.0]])
    y = np.array([0, 0, 1, 1])
    clf.fit(X, y)

    meta = {"test_metric": 0.95}
    path = save_model(clf, "test_dummy_model", metadata=meta, artifacts_dir=tmp_path)
    assert path.exists()

    loaded_model, loaded_meta = load_model("test_dummy_model", artifacts_dir=tmp_path)
    assert loaded_model is not None
    assert loaded_meta.get("test_metric") == 0.95
    assert loaded_model.predict([[2.5]])[0] in [0, 1]


def test_train_and_save_placement_and_salary_models():
    cls_path = train_and_save_placement_model()
    sal_path = train_and_save_salary_model()
    assert cls_path.exists()
    assert sal_path.exists()

    model, meta = load_model("placement_model")
    assert model is not None
    assert meta.get("epv_constrained") is True
    assert meta.get("n_bootstrap") == 200
    assert "degree_p" in meta.get("features", [])

    sal_model, sal_meta = load_model("salary_model")
    assert sal_model is not None
    assert sal_meta.get("n_placed") == 148
    assert sal_meta.get("cv_rmse", 0) > 0


def test_evaluate_candidate_readiness_ci_bounds():
    res = evaluate_candidate_readiness(
        ssc_p=70.0,
        hsc_p=72.0,
        degree_p=68.0,
        etest_p=80.0,
        mba_p=65.0,
        workex=True,
        specialisation="Mkt&Fin",
    )
    assert 0.0 <= res["placement_probability"] <= 1.0
    assert len(res["confidence_interval_95"]) == 2
    ci_low, ci_high = res["confidence_interval_95"]
    assert 0.0 <= ci_low <= res["placement_probability"] <= ci_high <= 1.0
    assert res["readiness_tier"] in [
        "High Employability",
        "Moderate Employability",
        "Needs Targeted Career Development",
    ]
    sal_low, sal_high = res["expected_salary_inr_range"]
    assert 0 <= sal_low < sal_high
    assert len(res["top_readiness_factors"]) >= 1


def test_train_and_score_calibrated_retention_model():
    ret_path = train_and_save_retention_model()
    assert ret_path.exists()

    _, meta = load_model("retention_api_model")
    assert meta.get("n_samples") == 79239
    assert meta.get("ece", 1.0) < 0.02
    assert 0.0 < meta.get("brier_score", 1.0) < 0.12

    high_risk = StudentProfile(
        gpa=2.0, gpa_slope=-0.30, financial_stress=4, work_hours=35.0,
        attendance=68.0, first_gen=True, scholarship=False, semester=3,
    )
    low_risk = StudentProfile(
        gpa=3.6, gpa_slope=0.10, financial_stress=1, work_hours=5.0,
        attendance=96.0, first_gen=False, scholarship=True, semester=4,
    )

    hi_scored = score_retention_profile(high_risk)
    lo_prob = predict_retention_prob(low_risk)
    assert hi_scored["calibrated_dropout_prob"] > lo_prob
    assert hi_scored["calibrated_dropout_prob"] > 0.25
    assert hi_scored["confidence_interval_95"][0] <= hi_scored["calibrated_dropout_prob"] <= hi_scored["confidence_interval_95"][1]
    assert hi_scored["brier_score_calibration"] < 0.12


def test_query_causal_estimate_persisted():
    schol_drop = query_causal_estimate("Scholarship", "Target_Dropout_Next_Sem")
    assert schol_drop["causal_ate"] < 0
    assert schol_drop["e_value"] > 1.0

    work_gpa = query_causal_estimate("Work_Hours_Relief", "Sem_GPA")
    assert work_gpa["causal_ate"] > 0

    with pytest.raises(KeyError):
        query_causal_estimate("Unbenchmarked_Policy", "Target_Dropout_Next_Sem")


def test_version_mismatch_triggers_transparent_rebuild(tmp_path, monkeypatch):
    """Verify artifacts built on a different scikit-learn version trigger clean auto-rebuild."""
    monkeypatch.setattr(registry, "ARTIFACTS_DIR", tmp_path)
    registry.clear_model_cache()
    try:
        clf = LogisticRegression()
        clf.fit(np.array([[1.0], [2.0], [3.0], [4.0]]), np.array([0, 0, 1, 1]))
        save_model(
            clf,
            "mismatch_probe",
            metadata={"sklearn_version": "0.0.0-stale"},
            artifacts_dir=tmp_path,
        )

        rebuilt = {"called": False}

        def _fake_train():
            rebuilt["called"] = True
            fresh = LogisticRegression()
            fresh.fit(np.array([[1.0], [2.0], [3.0], [4.0]]), np.array([0, 0, 1, 1]))
            return save_model(fresh, "mismatch_probe", artifacts_dir=tmp_path)

        model, meta = registry._get_or_train_artifact("mismatch_probe", _fake_train)
        assert rebuilt["called"] is True
        assert model is not None
        assert meta.get("sklearn_version") == sklearn.__version__
    finally:
        registry.clear_model_cache()
