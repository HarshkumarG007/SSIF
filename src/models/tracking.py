"""
tracking.py — Deterministic Experiment Run Logging & MLflow Integration
Student Success Intelligence Framework (SSIF)

Provides lightweight reproducible experiment tracking (`log_experiment_run`):
  - Writes deterministic local JSON run manifests under `<tracking_dir>/runs/`
  - Logs parameters, metrics, tags, and artifact paths to MLflow when available
    and configured, gracefully skipping or falling back without breaking offline/cloud builds.

Closes TASK-055, TASK-084, TASK-089 with zero hard runtime dependency on external servers.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from src.logger import get_module_logger
from src.reproducibility import resolve_seed

logger = get_module_logger("models.tracking")

DEFAULT_TRACKING_DIR = Path(__file__).resolve().parent.parent.parent / "experiments" / "mlruns"


@dataclass
class TrackedRunRecord:
    """Immutable snapshot of a logged experiment benchmark run."""

    experiment_name: str
    run_name: str
    seed: int
    params: dict[str, Any]
    metrics: dict[str, float]
    tags: dict[str, str]
    manifest_path: Path
    mlflow_run_id: str | None = None


def log_experiment_run(
    experiment_name: str,
    run_name: str,
    params: dict[str, Any],
    metrics: dict[str, float],
    tags: dict[str, str] | None = None,
    artifacts: dict[str, Path | str] | None = None,
    random_state: int | None = None,
    tracking_dir: Path | None = None,
    use_mlflow: bool = True,
) -> TrackedRunRecord:
    """
    Record an experiment benchmark run deterministically to local JSON and optionally MLflow.
    """
    seed = resolve_seed(random_state)
    base_dir = Path(tracking_dir) if tracking_dir else DEFAULT_TRACKING_DIR
    manifest_dir = base_dir / "manifests" / experiment_name
    manifest_dir.mkdir(parents=True, exist_ok=True)

    clean_params = {"random_state": seed, **params}
    clean_metrics = {k: float(v) for k, v in metrics.items()}
    clean_tags = dict(tags or {})
    clean_tags.setdefault("framework", "SSIF")

    mlflow_run_id: str | None = None
    if use_mlflow:
        try:
            import mlflow

            mlflow.set_tracking_uri(base_dir.resolve().as_uri())
            mlflow.set_experiment(experiment_name)
            with mlflow.start_run(run_name=run_name) as run:
                mlflow.log_params(clean_params)
                mlflow.log_metrics(clean_metrics)
                mlflow.set_tags(clean_tags)
                if artifacts:
                    for _, path in artifacts.items():
                        p = Path(path)
                        if p.exists():
                            mlflow.log_artifact(str(p))
                mlflow_run_id = run.info.run_id
        except Exception as exc:
            logger.debug("[Tracking] Optional MLflow logging skipped: %s", exc)

    safe_name = "".join(c if c.isalnum() or c in "-_" else "_" for c in run_name)
    manifest_path = manifest_dir / f"{safe_name}.json"
    payload = {
        "experiment_name": experiment_name,
        "run_name": run_name,
        "timestamp_utc": datetime.now(UTC).isoformat(),
        "seed": seed,
        "params": clean_params,
        "metrics": clean_metrics,
        "tags": clean_tags,
        "artifacts": {k: str(v) for k, v in (artifacts or {}).items()},
        "mlflow_run_id": mlflow_run_id,
    }
    manifest_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    logger.info(
        "[Tracking] Logged '%s / %s' (seed=%d, manifest=%s)",
        experiment_name,
        run_name,
        seed,
        manifest_path.name,
    )

    return TrackedRunRecord(
        experiment_name=experiment_name,
        run_name=run_name,
        seed=seed,
        params=clean_params,
        metrics=clean_metrics,
        tags=clean_tags,
        manifest_path=manifest_path,
        mlflow_run_id=mlflow_run_id,
    )
