"""
tests/unit/test_dashboard_components.py
Unit tests for Streamlit Observatory figure builders, deserialized risk surface,
reliability diagram plotting, and LOCO attribution charting.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

from app.components import (
    build_loco_attribution_figure,
    build_reliability_diagram_figure,
    build_risk_surface_figure,
)
from src.models.base import compute_calibration_curve

REPO_ROOT = Path(__file__).resolve().parents[2]


def test_risk_surface_uses_deserialized_retention_model():
    fig_3d = build_risk_surface_figure(flatten_2d=False)
    assert "Deserialized GroupKFold Model" in fig_3d.layout.title.text
    z_vals = np.asarray(fig_3d.data[0].z, dtype=float)
    assert np.all((z_vals >= 0.0) & (z_vals <= 1.0))

    fig_2d = build_risk_surface_figure(flatten_2d=True)
    assert "Contour" in fig_2d.layout.title.text


def test_reliability_diagram_figure_renders_diagonal_and_models():
    rng = np.random.default_rng(42)
    y_true = rng.binomial(1, 0.1, size=200)
    y_prob = np.clip(y_true * 0.6 + rng.uniform(0.0, 0.2, size=200), 0.0, 1.0)
    curve = compute_calibration_curve(y_true, y_prob, n_bins=5)

    fig = build_reliability_diagram_figure({"Calibrated Logistic": curve})
    assert len(fig.data) >= 2
    assert "Perfect Calibration" in fig.data[0].name
    assert "Calibrated Logistic" in fig.data[1].name


def test_loco_attribution_figure_from_report():
    json_path = REPO_ROOT / "reports" / "dlsm" / "loco_ablation_report.json"
    assert json_path.exists(), "loco_ablation_report.json must exist"
    data = json.loads(json_path.read_text(encoding="utf-8"))
    df = pd.DataFrame(data["blocks"])

    fig = build_loco_attribution_figure(df)
    assert len(fig.data) == 1
    assert "LOCO" in fig.layout.title.text


def test_dashboard_source_has_no_legacy_simulator_stub():
    main_src = (REPO_ROOT / "app" / "main.py").read_text(encoding="utf-8")
    assert "score_retention_profile" in main_src
    assert "predictor=predict_retention_prob" in main_src
    assert "evaluate_candidate_readiness" in main_src
    assert "Model Brier Score: 0.1768" not in main_src
    compile(main_src, "app/main.py", "exec")


def test_streamlit_observatory_headless_pages_render_without_exceptions():
    """Verify live Streamlit execution via AppTest across all 9 Observatory views."""
    from streamlit.testing.v1 import AppTest

    at = AppTest.from_file(str(REPO_ROOT / "app" / "main.py"), default_timeout=45)
    at.run()
    assert not at.exception, f"Page 1 exception: {at.exception}"
    assert len(at.metric) == 5

    remaining_pages = [
        "🔍 Data Audit & Missingness Observatory",
        "📈 Academic Retention & Trajectory Intelligence",
        "⏱️ Survival Analysis & Hazard Observatory",
        "💼 Career Placement & Salary Diagnostics",
        "🔬 Explainable AI & SHAP Risk Drivers",
        "🌉 DLSM Compatibility & Construct Bridge",
        "🧬 Deep Empirical Pattern Lab & Synthesis Pipeline",
        "⚗️ Research Experiments Lab",
    ]
    for page_name in remaining_pages:
        at.sidebar.radio[0].set_value(page_name).run()
        assert not at.exception, f"Page '{page_name}' exception: {at.exception}"

