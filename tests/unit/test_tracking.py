"""
tests/unit/test_tracking.py
Unit tests for reproducible experiment manifest logging and optional MLflow integration.
"""
import json

from src.models.tracking import TrackedRunRecord, log_experiment_run


def test_log_experiment_run_creates_deterministic_manifest(tmp_path):
    rec = log_experiment_run(
        experiment_name="ssif_test_exp",
        run_name="Tier 1: Logistic",
        params={"max_iter": 1000},
        metrics={"auroc": 0.8014, "brier_score": 0.0669},
        random_state=42,
        tracking_dir=tmp_path,
        use_mlflow=True,
    )
    assert isinstance(rec, TrackedRunRecord)
    assert rec.seed == 42
    assert rec.manifest_path.exists()

    payload = json.loads(rec.manifest_path.read_text(encoding="utf-8"))
    assert payload["experiment_name"] == "ssif_test_exp"
    assert payload["metrics"]["auroc"] == 0.8014
    assert payload["seed"] == 42


def test_log_experiment_run_offline_fallback(tmp_path):
    rec = log_experiment_run(
        experiment_name="ssif_offline",
        run_name="Ridge Salary",
        params={"alpha": 10.0},
        metrics={"r2": -0.04, "rmse": 95076.0},
        tracking_dir=tmp_path,
        use_mlflow=False,
    )
    assert rec.mlflow_run_id is None
    assert rec.manifest_path.exists()
