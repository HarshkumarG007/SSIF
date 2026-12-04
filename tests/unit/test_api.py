"""
tests/unit/test_api.py
Synchronous & asynchronous (pytest-asyncio) test suite for SSIF FastAPI microservice,
verifying deserialized ML endpoints, API key authentication, fail-closed production guards,
zero proxy divergence, and event-loop concurrency.
"""
import asyncio
import inspect

import pytest

fastapi = pytest.importorskip("fastapi")
httpx = pytest.importorskip("httpx")

from fastapi.testclient import TestClient

from api.main import app

client = TestClient(app)


def test_health_endpoint():
    """Verify system diagnostics and regulatory framework listing."""
    resp = client.get("/health")
    assert resp.status_code == 200
    data = resp.json()
    assert data["status"] == "healthy"
    assert "2.0.0" in data["version"]
    assert "auth_mode" in data
    assert any("EU AI Act" in f for f in data["regulatory_frameworks"])
    assert "X-Request-ID" in resp.headers
    assert "X-Process-Time-Ms" in resp.headers


def test_retention_risk_prediction():
    """Verify real-time calibrated SIS/LMS risk scoring endpoint uses deserialized model."""
    payload = {
        "student_id": "STU_TEST_01",
        "gpa": 2.2,
        "gpa_slope": -0.25,
        "financial_stress": 4,
        "work_hours": 30.0,
        "attendance": 70.0,
        "first_gen": True,
        "scholarship": False,
        "semester": 3,
    }
    resp = client.post("/v1/retention/predict", json=payload)
    assert resp.status_code == 200
    data = resp.json()
    assert data["student_id"] == "STU_TEST_01"
    # Base prevalence is 8.73%; severe risk profile exceeds 3x institutional base rate (>0.30)
    assert data["calibrated_dropout_prob"] > 0.30
    assert data["brier_score_calibration"] < 0.12
    assert "Risk" in data["risk_level"]
    ci = data["confidence_interval_95"]
    assert len(ci) == 2 and ci[0] <= data["calibrated_dropout_prob"] <= ci[1]
    assert len(data["primary_risk_drivers"]) >= 2
    assert "EU AI Act" in data["regulatory_notice"]


def test_retention_validation_error():
    """Verify 422 Unprocessable Entity when GPA exceeds bounds (4.0)."""
    invalid_payload = {
        "gpa": 4.5,  # Out of bounds [0.0, 4.0]
        "gpa_slope": 0.0,
        "financial_stress": 2,
        "work_hours": 10.0,
        "attendance": 90.0,
        "first_gen": False,
        "scholarship": True,
    }
    resp = client.post("/v1/retention/predict", json=invalid_payload)
    assert resp.status_code == 422


def test_recourse_solver_aligns_with_retention_predictor():
    """Verify counterfactual recourse matches retention model (zero proxy divergence)."""
    student = {
        "gpa": 2.2,
        "gpa_slope": -0.25,
        "financial_stress": 4,
        "work_hours": 30.0,
        "attendance": 70.0,
        "first_gen": True,
        "scholarship": False,
        "semester": 3,
    }
    ret_resp = client.post("/v1/retention/predict", json=student)
    assert ret_resp.status_code == 200
    ret_prob = ret_resp.json()["calibrated_dropout_prob"]

    rec_resp = client.post("/v1/recourse/solve", json={"student": student, "target_risk": 0.20})
    assert rec_resp.status_code == 200
    data = rec_resp.json()
    assert pytest.approx(data["original_risk"], abs=1e-4) == ret_prob
    assert data["is_feasible"] is True
    assert data["counterfactual_risk"] <= 0.20
    assert len(data["action_plan"]) >= 1
    assert "PREDICTIVE COUNTERFACTUAL WARNING" in data["disclaimer"]
    assert "EU AI Act" in data["disclaimer"]


def test_placement_evaluation_endpoint():
    """Verify employability readiness evaluation endpoint with bootstrap CIs & Ridge salary."""
    payload = {
        "ssc_p": 72.0,
        "hsc_p": 75.0,
        "degree_p": 68.0,
        "etest_p": 80.0,
        "mba_p": 65.0,
        "workex": True,
        "specialisation": "Mkt&Fin",
    }
    resp = client.post("/v1/placement/evaluate", json=payload)
    assert resp.status_code == 200
    data = resp.json()
    assert 0.0 <= data["placement_probability"] <= 1.0
    assert "confidence_interval_95" in data
    assert len(data["confidence_interval_95"]) == 2
    assert 0.0 <= data["confidence_interval_95"][0] <= data["placement_probability"] <= data["confidence_interval_95"][1] <= 1.0
    assert "Employability" in data["readiness_tier"]
    assert len(data["expected_salary_inr_range"]) == 2
    assert data["expected_salary_inr_range"][0] < data["expected_salary_inr_range"][1]
    assert any("work experience" in factor.lower() for factor in data["top_readiness_factors"])


def test_causal_inquiry_endpoint_persisted_and_404_on_unknown():
    """Verify Double ML causal endpoint serves persisted reports and rejects unbenchmarked interventions."""
    resp = client.post(
        "/v1/causal/estimate",
        json={"intervention": "Scholarship", "outcome": "Target_Dropout_Next_Sem"},
    )
    assert resp.status_code == 200
    data = resp.json()
    assert data["causal_ate"] < 0
    assert data["p_value"] < 0.001
    assert data["e_value"] > 1.0
    assert "causes" not in data["interpretation"].lower()

    work_resp = client.post(
        "/v1/causal/estimate",
        json={"intervention": "Work_Hours_Relief", "outcome": "Sem_GPA"},
    )
    assert work_resp.status_code == 200
    assert work_resp.json()["causal_ate"] > 0

    unknown_resp = client.post(
        "/v1/causal/estimate",
        json={"intervention": "Nonexistent_Treatment", "outcome": "Sem_GPA"},
    )
    assert unknown_resp.status_code == 404


def test_api_key_authentication_enforcement(monkeypatch):
    """Verify X-API-Key validation when configured and fail-closed production behavior."""
    monkeypatch.setenv("SSIF_API_KEY", "test-secret-ssif-key-2026")

    # /health stays accessible for probes
    assert client.get("/health").status_code == 200

    # Missing header -> 401
    resp_missing = client.post("/v1/causal/estimate", json={"intervention": "Scholarship", "outcome": "Sem_GPA"})
    assert resp_missing.status_code == 401

    # Invalid key -> 403
    resp_wrong = client.post(
        "/v1/causal/estimate",
        json={"intervention": "Scholarship", "outcome": "Sem_GPA"},
        headers={"X-API-Key": "wrong-key"},
    )
    assert resp_wrong.status_code == 403

    # Valid key -> 200
    resp_ok = client.post(
        "/v1/causal/estimate",
        json={"intervention": "Scholarship", "outcome": "Sem_GPA"},
        headers={"X-API-Key": "test-secret-ssif-key-2026"},
    )
    assert resp_ok.status_code == 200
    assert resp_ok.headers.get("X-Auth-Mode") == "api-key-enforced"


def test_api_fail_closed_in_production_without_key(monkeypatch):
    """Verify SSIF_ENV=production fails closed (503) if SSIF_API_KEY is unset."""
    monkeypatch.delenv("SSIF_API_KEY", raising=False)
    monkeypatch.delenv("SSIF_API_KEYS", raising=False)
    monkeypatch.setenv("SSIF_ENV", "production")

    resp = client.post("/v1/causal/estimate", json={"intervention": "Scholarship", "outcome": "Sem_GPA"})
    assert resp.status_code == 503


@pytest.mark.asyncio
async def test_async_concurrent_api_requests(monkeypatch):
    """Verify FastAPI async event-loop concurrency under parallel httpx.AsyncClient load."""
    monkeypatch.setenv("SSIF_API_KEY", "async-test-key")
    headers = {"X-API-Key": "async-test-key"}
    transport = httpx.ASGITransport(app=app)

    async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as ac:
        ret_payload = {
            "gpa": 2.4, "gpa_slope": -0.15, "financial_stress": 3,
            "work_hours": 25.0, "attendance": 78.0, "first_gen": True,
            "scholarship": False, "semester": 3,
        }
        plc_payload = {
            "ssc_p": 70.0, "hsc_p": 74.0, "degree_p": 67.0,
            "etest_p": 78.0, "mba_p": 64.0, "workex": True,
            "specialisation": "Mkt&Fin",
        }
        responses = await asyncio.gather(
            ac.get("/health"),
            ac.post("/v1/retention/predict", json=ret_payload, headers=headers),
            ac.post("/v1/recourse/solve", json={"student": ret_payload, "target_risk": 0.20}, headers=headers),
            ac.post("/v1/placement/evaluate", json=plc_payload, headers=headers),
            ac.post("/v1/causal/estimate", json={"intervention": "Scholarship", "outcome": "Sem_GPA"}, headers=headers),
        )

    assert all(r.status_code == 200 for r in responses)
    req_ids = [r.headers["X-Request-ID"] for r in responses]
    assert len(set(req_ids)) == 5


def test_fastapi_telemetry_guard_when_supported():
    """Verify experimental FastAPI native telemetry is disabled to avoid opentelemetry-api>=1.46 clashes."""
    if "telemetry" in inspect.signature(fastapi.FastAPI.__init__).parameters:
        assert app._telemetry["logs"] is False
        assert app._telemetry["tracing"] is False
        assert app._telemetry["metrics"] is False
        assert app._telemetry["auto_configure"] is False
        assert app._native_telemetry.enabled() is False
