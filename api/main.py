"""
main.py — Production FastAPI Microservice for Student Success Intelligence Framework (SSIF)
Student Success Intelligence Framework (SSIF)

Provides institutional REST endpoints for real-time SIS/LMS risk ingestion,
algorithmic counterfactual recourse optimization, employability diagnostics,
and Double Machine Learning causal inquiries.

All inference endpoints load serialized trained scikit-learn pipelines and
persisted Double ML causal artifacts via `src.models.registry`.
"""
from __future__ import annotations

import inspect
import time
import uuid
from typing import Any

from fastapi import Depends, FastAPI, HTTPException, Request, status
from fastapi.middleware.cors import CORSMiddleware

from api.auth import get_allowed_origins, get_auth_mode, verify_api_key
from api.schemas import (
    CausalInquiryRequest,
    CausalInquiryResponse,
    HealthResponse,
    PlacementEvaluationInput,
    PlacementEvaluationResponse,
    RecourseRequest,
    RecourseResponse,
    RiskPredictionResponse,
    StudentProfileInput,
)
from src.explainability.recourse import (
    StudentProfile,
    find_counterfactual_recourse,
)
from src.models.registry import (
    evaluate_candidate_readiness,
    predict_retention_prob,
    query_causal_estimate,
    score_retention_profile,
)

# Disable experimental FastAPI native telemetry by default when running on FastAPI >= 0.165
# to prevent upstream TypeError between FastAPI._asgi (_logs.get_logger 3 positional args)
# and opentelemetry-api >= 1.46 (ProxyLoggerProvider module move + keyword-only get_logger).
_fastapi_extra_kwargs: dict[str, Any] = {}
if "telemetry" in inspect.signature(FastAPI.__init__).parameters:
    _fastapi_extra_kwargs["telemetry"] = {
        "tracing": False,
        "metrics": False,
        "logs": False,
        "auto_configure": False,
    }

app = FastAPI(
    title="Student Success Intelligence Framework (SSIF) API",
    description=(
        "Enterprise Decision-Support REST API for Longitudinal Academic Persistence, "
        "Algorithmic Counterfactual Recourse, Employability Diagnostics, and Double Machine Learning. "
        "Governed by EU AI Act Annex III (High-Risk AI Systems / Art. 14 Human-in-the-Loop) and FERPA."
    ),
    version="2.0.0",
    docs_url="/docs",
    redoc_url="/redoc",
    **_fastapi_extra_kwargs,
)

# Enforce explicit CORS allowlist (never allow "*")
app.add_middleware(
    CORSMiddleware,
    allow_origins=get_allowed_origins(),
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.middleware("http")
async def add_process_time_and_request_id(request: Request, call_next: Any) -> Any:
    """Attaches X-Request-ID, X-Process-Time-Ms, and X-Auth-Mode headers for auditability."""
    req_id = str(uuid.uuid4())
    start_time = time.perf_counter()
    response = await call_next(request)
    duration_ms = (time.perf_counter() - start_time) * 1000.0
    response.headers["X-Request-ID"] = req_id
    response.headers["X-Process-Time-Ms"] = f"{duration_ms:.2f}"
    if hasattr(request.state, "auth_mode"):
        response.headers["X-Auth-Mode"] = request.state.auth_mode
    return response


def _to_student_profile(profile: StudentProfileInput) -> StudentProfile:
    """Convert Pydantic SIS input payload into internal StudentProfile dataclass."""
    return StudentProfile(
        gpa=profile.gpa,
        gpa_slope=profile.gpa_slope,
        financial_stress=profile.financial_stress,
        work_hours=profile.work_hours,
        attendance=profile.attendance,
        first_gen=profile.first_gen,
        scholarship=profile.scholarship,
        semester=profile.semester,
    )


def _extract_risk_drivers(profile: StudentProfileInput) -> list[str]:
    """Identify interpretable behavioral and structural risk drivers."""
    drivers = []
    if profile.gpa_slope < -0.10:
        drivers.append(f"Accelerating GPA decline ({profile.gpa_slope:+.2f}/sem)")
    if profile.attendance < 80.0:
        drivers.append(f"Sub-optimal class attendance ({profile.attendance:.1f}%)")
    if profile.financial_stress >= 4:
        drivers.append(f"Severe self-reported financial stress (level {profile.financial_stress}/5)")
    if profile.work_hours > 20.0:
        drivers.append(f"High external labor commitment ({profile.work_hours:.0f} hrs/wk)")
    if profile.gpa < 2.5:
        drivers.append(f"Low absolute cumulative GPA ({profile.gpa:.2f})")
    if not drivers:
        drivers.append("Stable performance metrics across observable vectors.")
    return drivers


# ─── Endpoints ───────────────────────────────────────────────────────────────

@app.get(
    "/health",
    response_model=HealthResponse,
    tags=["System Diagnostics"],
    summary="Healthcheck and regulatory certification status",
)
async def health_check() -> HealthResponse:
    """Returns microservice operational status, authentication mode, and compliance boundaries."""
    return HealthResponse(auth_mode=get_auth_mode())


@app.post(
    "/v1/retention/predict",
    response_model=RiskPredictionResponse,
    tags=["Academic Retention & Early Warning"],
    summary="Real-time calibrated departure risk scoring",
    dependencies=[Depends(verify_api_key)],
)
async def predict_retention_risk(profile: StudentProfileInput) -> RiskPredictionResponse:
    """
    Computes calibrated prospective departure probability for an enrolled student
    using the deserialized 5-fold GroupKFold logistic pipeline with Fisher-information 95% CIs.
    """
    sp = _to_student_profile(profile)
    scored = score_retention_profile(sp)
    drivers = _extract_risk_drivers(profile)

    return RiskPredictionResponse(
        student_id=profile.student_id,
        calibrated_dropout_prob=scored["calibrated_dropout_prob"],
        risk_level=scored["risk_level"],
        confidence_interval_95=scored["confidence_interval_95"],
        primary_risk_drivers=drivers,
        brier_score_calibration=scored["brier_score_calibration"],
    )


@app.post(
    "/v1/recourse/solve",
    response_model=RecourseResponse,
    tags=["Explainability & Algorithmic Recourse"],
    summary="Compute minimal-effort counterfactual intervention policy",
    dependencies=[Depends(verify_api_key)],
)
async def solve_counterfactual_recourse(req: RecourseRequest) -> RecourseResponse:
    """
    Computes actionable, L1-minimal policy interventions evaluated directly against
    the production retention pipeline (zero proxy divergence, SEC-05).
    """
    sp = _to_student_profile(req.student)
    rec = find_counterfactual_recourse(
        sp,
        target_risk=req.target_risk,
        predictor=predict_retention_prob,
    )

    return RecourseResponse(
        original_risk=round(rec.original_risk, 4),
        target_risk=round(rec.target_risk, 4),
        counterfactual_risk=round(rec.counterfactual_risk, 4),
        risk_reduction_pct=round(rec.risk_reduction_pct, 2),
        is_feasible=rec.is_feasible,
        effort_score=round(rec.effort_score, 2),
        action_plan=rec.action_plan,
        disclaimer=rec.disclaimer,
    )


@app.post(
    "/v1/placement/evaluate",
    response_model=PlacementEvaluationResponse,
    tags=["Career Placement & Employability"],
    summary="Assess MBA candidate employability readiness and expected compensation",
    dependencies=[Depends(verify_api_key)],
)
async def evaluate_placement_readiness(candidate: PlacementEvaluationInput) -> PlacementEvaluationResponse:
    """
    Evaluates placement probability using the deserialized constrained-EPV pipeline
    with B=200 bootstrapped 95% CIs and Ridge conditional salary intervals.
    """
    res = evaluate_candidate_readiness(
        ssc_p=candidate.ssc_p,
        hsc_p=candidate.hsc_p,
        degree_p=candidate.degree_p,
        etest_p=candidate.etest_p,
        mba_p=candidate.mba_p,
        workex=candidate.workex,
        specialisation=candidate.specialisation,
    )
    return PlacementEvaluationResponse(
        placement_probability=res["placement_probability"],
        confidence_interval_95=res["confidence_interval_95"],
        readiness_tier=res["readiness_tier"],
        expected_salary_inr_range=res["expected_salary_inr_range"],
        top_readiness_factors=res["top_readiness_factors"],
    )


@app.post(
    "/v1/causal/estimate",
    response_model=CausalInquiryResponse,
    tags=["Causal Machine Learning & Policy"],
    summary="Query Double Machine Learning causal intervention estimates",
    dependencies=[Depends(verify_api_key)],
)
async def get_causal_inquiry(inquiry: CausalInquiryRequest) -> CausalInquiryResponse:
    """
    Returns persisted empirical Double ML ATE and E-value sensitivity from
    `reports/causal/double_ml_policy_report.json`. Returns HTTP 404 for unbenchmarked interventions.
    """
    try:
        res = query_causal_estimate(inquiry.intervention, inquiry.outcome)
    except KeyError as exc:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=str(exc),
        ) from exc

    return CausalInquiryResponse(**res)
