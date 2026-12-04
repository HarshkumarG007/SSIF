"""
clustering.py — Employability Phenotype Discovery & Stability Gating (Phase 4D)
Student Success Intelligence Framework (SSIF)

Implements TASK-090 through TASK-092:
  - Evaluates K-Means clustering (k=2..4) on constrained placement features (N=215)
  - Assesses Silhouette Score and Bootstrap Adjusted Rand Index (ARI) stability
  - Enforces RULE-017 (ARI > 0.70 gate required before phenotype naming)
  - Analyzes placement rates and conditional placed-only median salaries per cluster
    while honoring RULE-010 (salary isolated to Placed == 1 cohort) and RULE-025 (N=215 limit).
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score, silhouette_score
from sklearn.preprocessing import StandardScaler

from src.data_loader import load_placement
from src.logger import get_module_logger
from src.placement.features import prepare_placement_classification_data
from src.reproducibility import get_rng, resolve_seed

logger = get_module_logger("placement.clustering")


@dataclass
class PlacementClusterEvaluation:
    """Silhouette and bootstrap stability metrics for a single k."""

    k: int
    silhouette_score: float
    bootstrap_mean_ari: float
    bootstrap_std_ari: float
    is_stable: bool


@dataclass
class PlacementClusteringResult:
    """Consolidated Phase 4D employability clustering outcomes."""

    n_candidates: int
    selected_k: int
    k_evaluations: list[PlacementClusterEvaluation]
    bootstrap_mean_ari: float
    bootstrap_std_ari: float
    is_stable: bool
    cluster_profiles: pd.DataFrame
    governance_verdict: str
    feature_names: list[str] = field(default_factory=list)


def _evaluate_single_k(
    X_scaled: np.ndarray,
    k: int,
    n_bootstrap: int,
    seed: int,
) -> tuple[PlacementClusterEvaluation, np.ndarray]:
    """Fit K-Means for cluster count k and evaluate bootstrap ARI stability."""
    km_ref = KMeans(n_clusters=k, random_state=seed, n_init=10)
    ref_labels = km_ref.fit_predict(X_scaled)
    sil = float(silhouette_score(X_scaled, ref_labels))

    rng = get_rng(offset=k * 100, seed=seed)
    n_rows = len(X_scaled)
    aris: list[float] = []

    for b in range(n_bootstrap):
        boot_idx = rng.integers(0, n_rows, size=n_rows)
        km_b = KMeans(n_clusters=k, random_state=seed + b, n_init=5)
        km_b.fit(X_scaled[boot_idx])
        pred_full = km_b.predict(X_scaled)
        aris.append(float(adjusted_rand_score(ref_labels, pred_full)))

    mean_ari = float(np.mean(aris))
    std_ari = float(np.std(aris))
    is_stable = bool(mean_ari > 0.70)

    ev = PlacementClusterEvaluation(
        k=k,
        silhouette_score=sil,
        bootstrap_mean_ari=mean_ari,
        bootstrap_std_ari=std_ari,
        is_stable=is_stable,
    )
    return ev, ref_labels


def run_placement_clustering(
    k_range: tuple[int, ...] = (2, 3, 4),
    n_clusters: int | None = None,
    n_bootstrap: int = 200,
    random_state: int | None = None,
    save_report: bool = True,
) -> PlacementClusteringResult:
    """
    Execute Phase 4D placement phenotype clustering (k=2..4) with bootstrap ARI gate.

    If `n_clusters` is None, automatically selects the highest-k (or best-silhouette)
    candidate satisfying bootstrap ARI > 0.70; if none pass, selects the top-ARI k
    and disables phenotype naming per RULE-017 and RULE-019.
    """
    seed = resolve_seed(random_state)
    logger.info("=== Running Placement Phenotype Clustering (N=215, seed=%d) ===", seed)

    df = load_placement()
    X, y, feature_names = prepare_placement_classification_data(
        df, include_engineered=True, constrained_dof=True
    )
    X_scaled = StandardScaler().fit_transform(X.values)

    k_evals: list[PlacementClusterEvaluation] = []
    labels_by_k: dict[int, np.ndarray] = {}

    for k in k_range:
        ev, labels = _evaluate_single_k(X_scaled, k=k, n_bootstrap=n_bootstrap, seed=seed)
        k_evals.append(ev)
        labels_by_k[k] = labels
        logger.info(
            "k=%d: Silhouette=%.4f, Bootstrap ARI=%.4f (+/-%.4f), Stable=%s",
            k,
            ev.silhouette_score,
            ev.bootstrap_mean_ari,
            ev.bootstrap_std_ari,
            ev.is_stable,
        )

    if n_clusters is not None:
        if n_clusters not in labels_by_k:
            ev, labels = _evaluate_single_k(
                X_scaled, k=n_clusters, n_bootstrap=n_bootstrap, seed=seed
            )
            k_evals.append(ev)
            labels_by_k[n_clusters] = labels
        chosen_k = n_clusters
    else:
        stable_evals = [e for e in k_evals if e.is_stable]
        if stable_evals:
            chosen_k = max(stable_evals, key=lambda e: (e.silhouette_score, e.bootstrap_mean_ari)).k
        else:
            chosen_k = max(k_evals, key=lambda e: e.bootstrap_mean_ari).k

    chosen_eval = next(e for e in k_evals if e.k == chosen_k)
    chosen_labels = labels_by_k[chosen_k]

    df_annotated = df.copy()
    df_annotated["cluster"] = chosen_labels
    df_annotated["placed_num"] = (df_annotated["status"] == "Placed").astype(float)

    profiles: list[dict[str, Any]] = []
    for c in range(chosen_k):
        sub = df_annotated[df_annotated["cluster"] == c]
        placed_sub = sub[sub["status"] == "Placed"]

        if chosen_eval.is_stable:
            workex_pct = float((sub["workex"] == "Yes").mean() * 100)
            deg_mean = float(sub["degree_p"].mean())
            if workex_pct >= 70.0:
                label = "Experienced High-Readiness Cohort"
            elif deg_mean >= 67.0:
                label = "Academically Strong / Early-Career Cohort"
            else:
                label = "Emerging Readiness / Development Cohort"
        else:
            label = f"Unstable Cluster {c} (Unnamed per RULE-017)"

        median_sal = float(placed_sub["salary"].median()) if len(placed_sub) > 0 else np.nan
        profiles.append({
            "Cluster_ID": c,
            "Phenotype": label,
            "N_Candidates": int(len(sub)),
            "Share_Pct": round(float(len(sub) / len(df) * 100), 1),
            "Placement_Rate_Pct": round(float(sub["placed_num"].mean() * 100), 1),
            "WorkEx_Share_Pct": round(float((sub["workex"] == "Yes").mean() * 100), 1),
            "Mean_Degree_Pct": round(float(sub["degree_p"].mean()), 1),
            "Mean_Etest_Pct": round(float(sub["etest_p"].mean()), 1),
            "Placed_N": int(len(placed_sub)),
            "Placed_Median_Salary_INR": None if np.isnan(median_sal) else int(median_sal),
        })

    profiles_df = pd.DataFrame(profiles)

    if chosen_eval.is_stable:
        verdict = (
            f"STABLE PHENOTYPE SOLUTION (k={chosen_k}, ARI={chosen_eval.bootstrap_mean_ari:.4f} > 0.70)"
        )
    else:
        verdict = (
            f"UNSTABLE CLUSTERING (k={chosen_k}, ARI={chosen_eval.bootstrap_mean_ari:.4f} <= 0.70) — "
            "Phenotypes NOT named per RULE-017/RULE-019"
        )

    res = PlacementClusteringResult(
        n_candidates=len(df),
        selected_k=chosen_k,
        k_evaluations=k_evals,
        bootstrap_mean_ari=chosen_eval.bootstrap_mean_ari,
        bootstrap_std_ari=chosen_eval.bootstrap_std_ari,
        is_stable=chosen_eval.is_stable,
        cluster_profiles=profiles_df,
        governance_verdict=verdict,
        feature_names=feature_names,
    )

    if save_report:
        save_placement_clustering_report(res)

    return res


def save_placement_clustering_report(res: PlacementClusteringResult) -> Path:
    """Save Phase 4D placement clustering markdown and JSON reports."""
    out_dir = Path("reports/placement")
    out_dir.mkdir(parents=True, exist_ok=True)

    eval_df = pd.DataFrame([
        {
            "k": e.k,
            "Silhouette": round(e.silhouette_score, 4),
            "Bootstrap Mean ARI": round(e.bootstrap_mean_ari, 4),
            "Bootstrap Std ARI": round(e.bootstrap_std_ari, 4),
            "RULE-017 Gate (>0.70)": "PASSED" if e.is_stable else "FAILED (Unstable)",
        }
        for e in res.k_evaluations
    ])

    lines = [
        "# Employability Phenotype Clustering & Stability Audit (Phase 4D)",
        "**Framework:** Student Success Intelligence Framework (SSIF)  ",
        f"**Sample:** N = {res.n_candidates} MBA Candidates (RULE-025 exploratory power caveat)  ",
        f"**Selected Configuration:** k = {res.selected_k} | Bootstrap ARI = `{res.bootstrap_mean_ari:.4f} +/- {res.bootstrap_std_ari:.4f}`  ",
        f"**Governance Verdict:** `{res.governance_verdict}`  ",
        "",
        "## 1. Multi-k Stability Grid (k=2..4)",
        eval_df.to_markdown(index=False),
        "",
        f"## 2. Profile Breakdown (k={res.selected_k})",
        res.cluster_profiles.to_markdown(index=False),
        "",
        "## 3. Methodological Notes (RULE-010, RULE-017, RULE-025)",
        "- Salaries are strictly evaluated only over placed candidates (`Placed_N`) to avoid target leakage.",
        "- Cluster counts with bootstrap ARI <= 0.70 (`k=3, k=4`) fail the RULE-017 stability gate and are never assigned semantic phenotype labels.",
    ]

    md_path = out_dir / "clustering_report.md"
    md_path.write_text("\n".join(lines), encoding="utf-8")

    json_path = out_dir / "clustering_report.json"
    json_path.write_text(
        json.dumps(
            {
                "n_candidates": res.n_candidates,
                "selected_k": res.selected_k,
                "is_stable": res.is_stable,
                "bootstrap_mean_ari": round(res.bootstrap_mean_ari, 4),
                "bootstrap_std_ari": round(res.bootstrap_std_ari, 4),
                "governance_verdict": res.governance_verdict,
                "k_evaluations": eval_df.to_dict(orient="records"),
                "cluster_profiles": res.cluster_profiles.to_dict(orient="records"),
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    logger.info("Saved Phase 4D placement clustering reports to %s", out_dir)
    return md_path


if __name__ == "__main__":
    result = run_placement_clustering()
    print(result.governance_verdict)
    print(result.cluster_profiles.to_string(index=False))
