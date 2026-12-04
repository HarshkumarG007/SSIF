# memory.md — Persistent Project State & Decision Ledger
# Student Success Intelligence Framework (SSIF)

**Last Updated:** 2026-12-04  
**GitHub Repository:** `https://github.com/HarshkumarG007/SSIF` (Connected & Synced)  
**Live Cloud Observatory:** `https://ssif-research.streamlit.app/` (Active & Deployed)  
**Current Phase:** ALL PHASES COMPLETE (PHASES 0 THROUGH 16) — ZERO OPEN LEDGER TASKS  
**System Status:** Production FastAPI REST microservice backed by serialized scikit-learn pipelines (with runtime version-mismatch rebuild guards), constant-time `X-API-Key` authentication, generalized LOCO inference, Phase 4D placement phenotype clustering, Brier/ECE/MCE calibration diagnostics, centralized PRNG reproducibility, Plotly KM survival exports, deterministic MLflow/JSON tracking, synced IEEE paper PDF, `CITATION.cff`, full-tree `ruff`/`mypy` + Docker CI gates, Streamlit Observatory live integration, Docker orchestration, and **118/118 passing tests across 22 test modules**.

---

## CURRENT STATUS

**All 16 Project Phases COMPLETE (Zero open tasks in `docs/task.md`).**
- **GitHub Synced:** `https://github.com/HarshkumarG007/SSIF` with Apache 2.0 license, clean tracking, and full documentation.
- **Unit Test Suite:** **118/118 unit and integration tests passing** across all 22 test modules including schema validators, trajectory engines, calibration curves, LOCO attribution, Phase 4D placement clustering, survival Plotly confidence bands, experiment tracking, centralized seed management, model registry serialization, headless Streamlit Observatory `AppTest`, sync & `pytest-asyncio` FastAPI tests, causal ML engine, feasibility auditor gates, research experiments suite, and security/privacy/`CITATION.cff` regressions.
- **Milestone 1 (Jupyter Notebook Suite):** 7 interactive research notebooks (`notebooks/01_retention_audit.ipynb` through `07_dlsm_effectiveness.ipynb`) generated via `scripts/generate_notebooks.py`.
- **Milestone 2 (Kaggle Publication Package):** Standalone publication notebook (`notebooks/kaggle_ssif_student_success_study.ipynb`) and community article (`reports/KAGGLE_PUBLICATION_ARTICLE.md`).
- **Milestone 3 (Cloud Deployment Readiness):** Production `requirements.txt`, `.streamlit/config.toml` (dark HSL theme), and comprehensive deployment guide (`docs/DEPLOYMENT_GUIDE.md`). Live at `https://ssif-research.streamlit.app/`.
- **Milestone 4 (Algorithmic Counterfactual Recourse):** What-If policy engine (`src/explainability/recourse.py`) calculating minimal-effort actionable interventions to flip High-Risk students to Low-Risk (<15%), integrated directly into the Streamlit Early Warning Simulator.
- **Milestone 5 (Camera-Ready IEEE Paper PDF):** Formatted two-column IEEE Transactions research paper compiled via Tectonic engine into publication-ready PDF (`papers/ssif_academic_retention_study.pdf`) citing Orben & Przybylski (2019).
- **Milestone 6 (Pre-Modeling Tabular Feasibility Auditor):** Automated 7-gate validation auditor (`dataset_feasibility_audit.py`) testing provenance, single-feature leakage, signal vs permutation null, sample adequacy, group/temporal structure drift, fairness screens, and literature benchmark plausibility. Integrated directly into CI with 5 dedicated pytest cases (`tests/unit/test_feasibility_auditor.py`).
- **Milestone 7 (Multi-Disciplinary Research Experiments Suite):** 5 domain-specialized experimental pipelines in `experiments/` orchestrated via `run_all_experiments.py`:
  - **EXP-001 (Labor Policy Simulation):** OLS + 200-sample parametric Monte Carlo bootstrap demonstrating work-study conversion yields +0.077 GPA lift and 2.97 pp dropout reduction.
  - **EXP-002 (Pipeline Resilience Stress Test):** Multi-stage attrition cascade mapping 18 failure scenarios, identifying Stage 1 Early intervention as the highest systemic multiplier.
  - **EXP-003 (Socio-Economic Fairness Audit):** Quantified that the 65% degree-GPA hiring gate disproportionately excludes Q1 low-income students; surfaced N=992 "Qualified-But-Excluded" resilient profiles.
  - **EXP-004 (Career Trajectory Forecasting):** Semester 1-2 early warning models achieved AUC = 0.7469; multi-semester trajectory curve shows AUC expands to 0.8387 by Semester 4.
  - **EXP-005 (Intervention ROI Optimizer):** HiGHS Linear Programming budget allocation across $10K-$500K portfolios, revealing that advising delivers the optimal entry ROI (0.0533 reductions/dollar).
- **Milestone 8 (Full-Spectrum RED-Team Security, Privacy & Regulatory Hardening):** Addressed all 11 vulnerability and governance findings (SEC-01 through SEC-11):
  - **SEC-01 (FERPA Small-Cell Suppression):** Masked continuous metrics for $0 < n < 5$ demographic cells in `exp_003_fairness_audit.py`.
  - **SEC-02 (Quasi-Identifier Anonymization):** Discretization utility `anonymize_placement_quasi_identifiers` coarsening 5 continuous exam percentages into 5% intervals.
  - **SEC-03 (Supply Chain Verification):** Cryptographic SHA-256 hash checking (`f61ce51...`) in `scripts/compile_paper.py` before binary decompression.
  - **SEC-04 (Streamlit CORS Hardening):** Explicitly enabled `enableCORS = true` in `.streamlit/config.toml`.
  - **SEC-05 (Recourse Proxy Alignment & Human-in-the-Loop):** Added custom predictor callable interface to `src/explainability/recourse.py` and attached mandatory EU AI Act Art. 14 / FERPA human oversight disclaimers to recommendations.
  - **SEC-06 (DevSecOps Hardening):** Pinned GitHub Actions to immutable 40-character commit SHAs with least-privilege `permissions: contents: read` in `.github/workflows/ci.yml`.
  - **SEC-07 (Deterministic Lockfile):** Generated `requirements.lock` pinning all 25 direct dependencies to exact verified environment versions.
  - **SEC-08 & SEC-11 (Legal Notice & Apache-2.0 Boilerplate):** Created root `NOTICE` acknowledging third-party datasets (Abdellatif, Thakur, Talwar, Syra) and populated Apache-2.0 copyright in `LICENSE`.
  - **SEC-09 (Causal LMS Imputation):** Replaced retrospective median imputation with forward-fill (`grp["LMS_Logins"].ffill().fillna(0.0)`) in `src/retention/features.py`, eliminating future-to-past temporal leakage.
  - **SEC-10 (Dataset B EPV Regularization):** Enforced $\le 6$ degrees of freedom feature selection (`constrained_dof=True`) and strong L2 regularization to respect the EPV $\ge 10$ guideline on Dataset B.
- **Milestone 9 (Causal ML Engine & Double Machine Learning):** Built `src/causal/double_ml.py` implementing Double Machine Learning (DML) via Partially Linear Regression (`DoubleMLPLR`) and Augmented Inverse Probability Weighting (`DoubleMLAIPW`) with Neyman-orthogonal cross-fitting on GroupKFold splits. Includes `CATEEstimator` for subgroup heterogeneous treatment effect interaction and VanderWeele & Ding E-value sensitivity calculations. Benchmarks confirm scholarship is associated with an estimated -4.66 percentage point dropout reduction ($p < 10^{-6}$, 95% CI: $[-0.0648, -0.0284]$, E-value: 1.27) and +0.0239 GPA lift ($p = 0.0032$, 95% CI: $[+0.0080, +0.0398]$, E-value: 1.18), assuming stated conditional exchangeability conditions.
- **Milestone 10 (Enterprise FastAPI REST Microservice):** Built high-throughput microservice in `api/` (`api/schemas.py`, `api/main.py`, `api/auth.py`) exposing standardized endpoints: `/health`, `/v1/retention/predict`, `/v1/recourse/solve`, `/v1/placement/evaluate`, and `/v1/causal/estimate`. Uses deserialized production models (`src/models/registry.py`) and persisted Double ML artifacts, constant-time `X-API-Key` security, strict CORS allowlists, request tracing (`X-Request-ID`), latency metrics (`X-Process-Time-Ms`), EU AI Act / FERPA compliance advisories, and Docker containerization.
- **Milestone 11 (Automated 1-Click Kaggle CLI Release):** Engineered `scripts/publish_to_kaggle.py` for automated dataset and kernel bundling with metadata specifications (`data/kaggle_dataset_bundle/dataset-metadata.json`, `notebooks/kaggle_kernel/kernel-metadata.json`), generating complete Kaggle CLI publishing workflows.
- **Milestone 12 (Live Browser Walkthrough & Visual Hardening):** Validated live Streamlit application with browser subagent across all 9 observatory pages. Resolved two latent edge-case bugs on Page 9: root project directory reference bug and surrogate-pair unicode encoding crash (`UnicodeEncodeError`) across experiment expander headers. All 5 research experiments run and visualize interactively error-free in the browser.
- **Milestone 13 (SSIF 2.0 Hardening — Calibration, Registry, LOCO, Observatory & Security):** Resolved every epistemic, engineering, and methodological audit item in `docs/PROJECT_ANALYSIS.md`: calibrated reliability diagnostics (ECE, MCE, Platt/Isotonic `CalibratedClassifierCV`), full model artifact registry (`retention_api_model`, `placement_model`, `placement_bootstrap` B=200 CIs, `salary_model`), persisted Work-Hours Relief + Scholarship Double ML artifacts, generalized Leave-One-Covariate-Out (`src/models/ablation.py`) attribution, Missingness-as-a-Feature indicators, centralized PRNG registry (`src/reproducibility.py`), Streamlit Observatory wiring (`score_retention_profile`, `predict_retention_prob`, `evaluate_candidate_readiness`, interactive Reliability Diagram & LOCO chart), `docs/DATA_DICTIONARY.md` & `docs/METHODOLOGY.md`, and `pytest-asyncio` API + Streamlit `AppTest` verification.
- **Milestone 14 (Full Ledger Closure, Full-Tree CI Gates & `v2.0.1` Polish):** Closed all remaining open tasks in `docs/task.md`: implemented Phase 4D placement phenotype clustering (`src/placement/clustering.py`, `k=2` `ARI=0.8551 > 0.70`, unstable `k=3,4` gated per `RULE-017`), added interactive Plotly Kaplan-Meier curves with Greenwood 95% confidence bands (`reports/retention/kaplan_meier_survival.html`), added deterministic experiment manifest & MLflow tracker (`src/models/tracking.py`), synced & recompiled `papers/ssif_academic_retention_study.tex`/`.pdf`, aligned epistemic prose and Cox PH `C=0.7497` across docs/reports/notebooks, guarded `api/main.py` against FastAPI `>=0.165` + `opentelemetry-api>=1.46` telemetry clashes and `src/models/registry.py` against cross-version scikit-learn pickle skew, expanded headless Streamlit `AppTest` to all 9 Observatory views, added `CITATION.cff` & `.dockerignore`, aligned `Dockerfile` (`python:3.12-slim`) with `requirements.lock`, added Docker container build & `/health` smoke test in CI, and enforced full-tree `ruff` + `mypy` gates across `src/`, `api/`, `app/`, `tests/`, `experiments/`, `scripts/`, and `dataset_feasibility_audit.py` (**118/118 tests passing across 22 modules**).




- **Phase 3 (Academic Retention, Phenotypes & Resilience):**
  - Longitudinal Trajectory Engine: 0.15s vectorized computation, zero temporal leakage, $r = -0.147$ correlation with dropout.
  - Multi-tier GroupKFold benchmark: Logistic Regression AUROC = **0.8014**, HistGBM AUROC = **0.7975**, PR-AUC = **0.3643** (vs 0.086 baseline prevalence).
  - Trajectory Phenotypes (Phase 3D): K-Means ($k=3$) with bootstrap stability ARI = **0.9703** (RULE-017 passed). Phenotype 2 ("Precipitous Academic Collapse") exhibits a **60.3% dropout rate** vs 8.1% for stable peers.
  - Academic Resilience (Phase 3E): N=5,563 recovery students achieved a **22.6% dropout rate vs 41.9%** for continuing-decline peers. Multivariate logistic regression identified **Academic Advising as the top resilience booster (OR = 1.731, p < 0.001)** and **Financial Stress as the primary barrier (OR = 0.666, p < 0.001)**.
  - SHAP TreeExplainer: Top drivers identified as `Sem_GPA` (14.8%), `Financial_Stress` (12.6%), `Failed_Courses` (12.1%), and engineered `gpa_recent_mean` (11.2%).
  - Survival Analysis: Kaplan-Meier + Cox PH C-index = **0.7497**. First-generation status HR = **1.98** ($p < 0.001$), Scholarship HR = **0.52** ($p < 0.001$), Sem_GPA HR = **0.40** ($p < 0.001$).
- **Phase 4 (Placement & Employability Modeling):**
  - Employability Classification (N=215): Logistic Regression AUROC = **0.9370**, Random Forest = **0.9099**. Prior work experience increases placement rate from **59.6% to 86.5%**.
  - Salary Regression (N=148): $R^2 \approx 0$ (starting compensation governed by fixed organizational pay bands rather than GPA gradations).
- **Phase 5 (Cross-Dataset Representation & DLSM Bridge):**
  - Demographic distribution alignment: Wasserstein distance = 1.767 years.
  - Scientific verdict: Row-level merge strictly **NO-GO**; representation-level construct bridge scientifically **VALID**.
- **Phase 7 (DLSM Feature Ablation Study):**
  - Empirical 5-fold GroupKFold ablation proved $\Delta\text{AUROC} = -0.00005 \approx 0.0000$ ($p = 0.93$). Demographic overlap alone provides zero incremental predictive power, mathematically confirming the NO-GO integration verdict.
- **Phase 9 (Streamlit Research Observatory):**
  - Deployed interactive multi-page dashboard at `app/main.py` with 7 research observatory views, calibrated real-time risk simulator, Plotly dark theme visualizations, and scientific governance panels.
- **Phase 11 (Documentation):**
  - Comprehensive `README.md` and `reports/FINAL_RESEARCH_SUMMARY.md` generated.

---

## ACTIVE TASK

System operational & complete. Ready for interactive demonstration or deployment.

---

## COMPLETED TASKS

| Task ID | Description | Date | Result |
|---|---|---|---|
| TASK-001 | Inspect workspace and raw CSV files | 2026-09-29 | Found 2 files: 79,239-row retention panel, 215-row placement dataset |
| TASK-002 | Python audit (row counts, columns, missingness, class balance) | 2026-09-29 | See DATASET FINDINGS |
| TASK-003 | Inspect DLSM repository (README + feature_dictionary.yaml) | 2026-09-29 | See DLSM FINDINGS |
| TASK-004 | Build DLSM compatibility matrix | 2026-09-29 | **VERDICT: NO-GO for both datasets** |
| TASK-005 | Generate docs/PRD.md | 2026-09-29 | Complete — includes empirical data table |
| TASK-006 | Generate docs/System Architecture.md | 2026-09-29 | Complete |
| TASK-007 | Generate docs/Rules.md | 2026-09-29 | 60 rules created |
| TASK-008 | Generate docs/design.md | 2026-09-29 | Complete |
| TASK-009 | Generate docs/task.md | 2026-09-29 | 142 tasks, 11 phases |
| TASK-010 | Generate docs/memory.md | 2026-09-29 | This document |

---

## IMPORTANT DECISIONS

### DECISION-001: DLSM Integration Verdict — NO-GO

**Date:** 2026-09-29  
**Decision:** DLSM will NOT be directly integrated into either dataset.  
**Reason:** The core DLSM behavioral variables (social_media_hours, AI_usage_hours, sleep_hours, physical_activity, bedtime_phone_minutes, screen_brightness) are entirely absent from both `academic_survival_longitudinal.csv` and `Placement_Data_Full_Class.csv`. Compatibility score: ~2–3/13 (only Age, Gender, Education level partially compatible).  
**Impact:** DLSM is treated as an independent evidence layer. Its architecture and methodology will be documented for a future unified dataset. Compatibility gate (TASK-102) and effectiveness test (TASK-107) will be run as planned to produce a data-driven NO-GO report.  
**Alternative:** Design future longitudinal dataset (TASK-105) that would contain required variables.

---

### DECISION-002: No Row-Level Merge of Datasets

**Date:** 2026-09-29  
**Decision:** Retention (20,000 students) and placement (215 students) datasets will NEVER be row-merged.  
**Reason:** No shared identifier. Different populations (different universities/countries/time periods). Any row-level merge would manufacture relationships between unrelated people.  
**Impact:** Cross-dataset analysis uses representation-level comparison only (TASK-095–TASK-101).

---

### DECISION-003: Primary Retention Target = Target_Dropout_Next_Sem

**Date:** 2026-09-29  
**Decision:** The primary binary classification target is `Target_Dropout_Next_Sem` (forward-looking, 0/1).  
**Reason:** `End_of_Semester_Status` is the realized outcome — using it as a feature alongside `Target_Dropout_Next_Sem` would be leakage. `Censored` is a survival meta-variable, not a prediction target.  
**Impact:** Leakage detector (TASK-027) must explicitly flag `End_of_Semester_Status` as forbidden feature.

---

### DECISION-004: Retention Validation = GroupKFold(Student_ID)

**Date:** 2026-09-29  
**Decision:** All retention model evaluation uses GroupKFold with groups=Student_ID (k=5).  
**Reason:** A student's 1–8 semester observations must not be split across train/test. Random split would leak within-student trajectory information.  
**Impact:** All retention AUROC values are GroupKFold estimates, not random split estimates.

---

### DECISION-005: Salary Modelled Separately

**Date:** 2026-09-29  
**Decision:** Salary prediction is a completely separate model from placement classification.  
**Reason:** Salary is only defined for placed students (N=148). Merging them into a joint model would conflate two different scientific questions.  
**Impact:** Two MLflow experiments for placement: one classification (N=215), one regression (N=148).

---

### DECISION-006: Placement Power Limitation = Always Reported

**Date:** 2026-09-29  
**Decision:** N=215 is documented as a severe constraint in all placement outputs.  
**Reason:** At N=215, complex models (>10 features) risk overfitting. Interaction analysis is exploratory at best. The research cannot make generalizable claims.  
**Impact:** All placement result tables include: "N=215 — results are exploratory and should not be generalized."

---

## SCIENTIFIC DECISIONS

| Decision | Rationale |
|---|---|
| Trajectory features require ≥2 semesters | Students with only 1 semester have no trajectory — NaN trajectory features are expected and must be handled |
| Survival analysis uses Censored=1 as right-censored | 11,115 right-censored rows means we observed the student alive at their last semester but don't know what happened after |
| DLSM ablation runs even with NO-GO | Data-driven evidence for NO-GO is more credible than assertion; the ablation documents that even shared demographics add no incremental value |
| Null results preserved | If trajectory features don't help, report it. If clusters are unstable, report it. |

---

## ARCHITECTURAL DECISIONS

| ADR | Decision | Reason |
|---|---|---|
| ADR-001 | sklearn.pipeline.Pipeline mandatory for all models | Prevents preprocessing leakage |
| ADR-002 | MLflow for all experiment tracking | Reproducibility requirement (RULE-022) |
| ADR-003 | Pydantic v2 for config validation | Type safety in config loading |
| ADR-004 | Plotly for dashboard charts | Interactive, browser-native, SSIF template applied |
| ADR-005 | Streamlit for dashboard | Low overhead, fast iteration, suitable for research portals |
| ADR-006 | ruff for linting | Fast, PEP 8, RULE-041 compliant |
| ADR-007 | GroupKFold (not StratifiedKFold) for retention | Temporal panel data — student-level grouping mandatory |

---

## DATASET FINDINGS

### Dataset A — Retention (academic_survival_longitudinal.csv)

```
Empirically verified:
  Total rows:           79,239
  Unique students:      20,000
  Columns:              22
  
  Semester distribution:
    Sem 1: 20,000 students  (100% — all start here)
    Sem 2: 16,596 students  (83% retention to Sem 2)
    Sem 3: 13,231 students  (66%)
    Sem 4: 10,239 students  (51%)
    Sem 5:  7,705 students  (39%)
    Sem 6:  5,554 students  (28%)
    Sem 7:  3,742 students  (19%)
    Sem 8:  2,172 students  (11%)
  
  Target class distribution:
    Target_Dropout_Next_Sem = 0: 72,322 (91.27%)
    Target_Dropout_Next_Sem = 1:  6,917  (8.73%)
    → Class imbalance: ~1:10 — must use class_weight='balanced' or SMOTE
  
  End_of_Semester_Status:
    Enrolled:    70,354
    Dropped_Out:  6,917
    Graduated:    1,968
  
  Censored:
    0 (event observed): 68,124
    1 (right-censored):  11,115
    → Survival analysis is valid given censor structure
  
  Missing:
    Family_Income:  3,604 missing (4.55%) — requires imputation strategy
    LMS_Logins:       867 missing (1.09%) — requires imputation strategy
    All others:           0 missing ✓
  
  Key trajectory observation: GPA visible per semester → slope computable
  Key financial observation: Financial_Stress is ordinal numeric — usable directly
  Key engagement observation: LMS_Logins has 867 missing — consider median imputation
```

### Dataset B — Placement (Placement_Data_Full_Class.csv)

```
Empirically verified:
  Total rows:     215
  Columns:        15
  
  Target class distribution:
    Placed:       148 (68.8%)
    Not Placed:    67 (31.2%)
    → Moderate imbalance — class_weight='balanced' recommended
  
  Salary:
    Defined for:  148 (placed only)
    Missing:       67 (structurally missing — not random — all "Not Placed")
    → Salary is conditionally defined; must model separately
  
  Categorical variables:
    gender:         M=139, F=76 (gender imbalance — note for subgroup analysis)
    workex:         No=141, Yes=74
    specialisation: Mkt&HR=95, Mkt&Fin=120
    hsc_s:          (HS stream — Commerce/Science/Arts)
    degree_t:       (Degree type)
    ssc_b, hsc_b:   (Board — Central/Others)
  
  Missing: None except structurally missing salary ✓
  
  Power constraint: N=215 limits all analyses to exploratory status
  Salary regression: N=148 — further limits salary conclusions
```

---

## DLSM FINDINGS

### From DLSM README and feature_dictionary.yaml:

```
DLSM Dataset A (Bedtime Phone Telemetry):
  N: 8,500 records
  Key variables: bedtime_phone_minutes, screen_brightness_pct,
                 blue_light_filter_active, caffeine_post_5pm_mg,
                 primary_bedtime_app, chronotype, occupation_type
  Target: Next-day cognitive fatigue score (1.0–10.0)
  Key finding: DLL (PC1, 65.97% variance) stable across 1,000 bootstraps

DLSM Dataset B (AI & Social Media Student Health):
  N: 16,000 records
  Key variables: Daily_Social_Media_Hours, Daily_AI_Tool_Usage_Hours,
                 Sleep_Hours, Physical_Activity_Hours,
                 Mental_Health_Score, Physical_Health_Score
  Target: Mental_Health_Score
  IMPORTANT: No academic grades in this dataset (verified by DLSM team)
  Key DLSM engineered features: screen_to_sleep_ratio, active_buffer_ratio
  Key SHAP finding: screen_to_sleep_ratio = 37% attribution (vs raw digital hours ~8%)

DLSM compatibility with SSIF datasets:
  → Core variables (sleep, digital hours, physical activity) ABSENT in both SSIF datasets
  → VERDICT: NO-GO for direct integration
  → Age + Gender present in retention (partial compatibility only)
  → Effectiveness test (TASK-107) will confirm NO-GO empirically
```

---

## KNOWN BUGS

*None at this stage (no code written yet)*

---

## KNOWN LIMITATIONS

1. DLSM behavioral variables entirely absent — cannot test H4 (digital lifestyle) or H5 (DLL incremental value) with current data
2. N=215 placement dataset severely underpowered — all placement findings are exploratory
3. No shared student identifier between datasets — cross-dataset comparison is at representation level only
4. Retention dataset may be synthetic/augmented (Kaggle source) — real-world applicability uncertain
5. Family_Income missingness (4.55%) may be MNAR (lower-income students less likely to report) — requires sensitivity analysis
6. Survival analysis assumptions (PH assumption for Cox) must be tested, not assumed
7. Right-censoring: 14.03% of survival observations are right-censored — late-semester estimates have wide CIs

---

## OPEN QUESTIONS

1. Is the retention dataset purely synthetic, or based on real institutional data? (Affects generalizability claims)
2. Does Family_Income missingness follow MCAR, MAR, or MNAR? (Affects imputation choice)
3. Are trajectory clusters (Phase 3D) stable? (ARI test required before interpretation)
4. Does the GPA slope computed from 2 semesters produce reliable trajectory estimates? (Early-semester students have only slope estimate from 2 points)
5. What future dataset design would enable DLSM integration? (TASK-105)

---

## REJECTED APPROACHES

| Approach | Reason Rejected |
|---|---|
| Row-level merge of retention + placement | No shared identifier; different populations |
| DLSM direct application | Core variables absent (NO-GO from compatibility matrix) |
| Neural network for placement | N=215 too small; high overfitting risk; simpler models more defensible |
| Synthetic DLSM variable generation | Scientifically invalid — would manufacture relationships |
| Kaggle column name assumptions | DLSM team found Kaggle description incorrect (no grades column) — always verify from CSV |
| "Drop all rows with missing Family_Income" | Removes 4.55% of data; may introduce selection bias; imputation preferred with sensitivity analysis |

---

## EXPERIMENT RESULTS

All 5 multi-disciplinary experiments (EXP-001 through EXP-005) executed and verified with 5/5 SUCCESS in 60.9s:
- **EXP-001 (Labor-Policy Simulation):** Work-study counterfactual produces +0.077 GPA lift and prevents 2.97 pp dropout risk (95% CI: [2.64, 3.29] pp, 200 MC bootstrap iterations).
- **EXP-002 (Pipeline Resilience):** Stage 1 Early intervention is the highest system multiplier (+81.6 graduates/1,000 students) compared to late stages (+62.6).
- **EXP-003 (Socio-Economic Fairness):** 65% degree GPA hiring threshold audit identified N=992 Qualified-But-Excluded resilient students; Fisher's exact test OR=1.03 (p=1.00).
- **EXP-004 (Career Trajectory Forecasting):** Semester 1–2 signals alone predict long-term placement with AUC=0.7469; window expansion achieves AUC=0.8387 by S4.
- **EXP-005 (Intervention ROI Optimizer):** HiGHS Linear Programming optimization establishes Advising Boost as the highest entry ROI intervention (0.0533 risk reductions/dollar).

### Dataset Credits & Provenance Milestone
All 4 primary datasets and the sister DLSM framework are cited with full URLs, curator names, and direct Kaggle download calls-to-action:
- **SSIF-A:** [Student Retention Panel](https://www.kaggle.com/datasets/razanihababdellatif/student-retention-and-academic-performance-data) by **Razan Ihab Abdellatif**
- **SSIF-B:** [Placement Data](https://www.kaggle.com/datasets/ameythakur20/placement-data) by **Amey Thakur** (@ameythakur20)
- **DLSM-A:** [Sleep Debt & Screen Time](https://www.kaggle.com/datasets/samartalwar/sleep-debt-and-screen-time-late-night-phone-habits) by **Samar Talwar**
- **DLSM-B:** [AI & Social Media Impact](https://www.kaggle.com/datasets/srisyra02/ai-and-social-media-impact-student-health-and-grades) by **Sri Syra** (@srisyra02)
- **DLSM Sister Framework:** [HarshkumarG007/DLSM](https://github.com/HarshkumarG007/DLSM)

---

## BREAKING CHANGES

*None — backward compatibility preserved across all analytical pipelines and Streamlit pages.*

---

## TODO (Immediate Next Actions)

1. [x] TASK-143 — Build multi-disciplinary experiments suite (EXP-001 through EXP-005)
2. [x] TASK-144 — Implement automated master orchestrator (experiments/run_all_experiments.py)
3. [x] TASK-145 — Validate experiment outputs with automated pytest suite (tests/unit/test_experiments.py)
4. [x] TASK-146 — Embed interactive Experiment Lab and Pareto Frontier into Streamlit observatory
5. [x] TASK-147 — Complete dataset credits, curator URLs, and ethical download notices across all documentation and applications

---

## RULE VIOLATIONS

*None — project just started. Any future violations recorded here:*

```
Format:
VIOLATION-001: Rule violated, who violated it, what was done, how it was corrected
```

---

*memory.md is the single source of truth for project state.*  
*Update after every completed task. Keep concise and actionable.*  
*Date of last update: 2026-09-29*
