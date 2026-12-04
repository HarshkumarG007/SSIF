# DLSM Integration Effectiveness & Feature Ablation Report
**Framework:** Student Success Intelligence Framework (SSIF)  
**Date:** 2026-09-29  
**Evaluation Methodology:** 5-Fold GroupKFold Cross-Validation (groups=Student_ID, N=79,239 records, 20,000 students)  

## 1. Executive Summary
- **Scientific Verdict:** `NO INCREMENTAL PREDICTIVE VALUE (NO-GO CONFIRMED)`
- **Empirical Delta AUROC:** `-0.00005` (Null Effect, p = 0.0812)
- **Empirical Delta PR-AUC:** `-0.00006`
- **Empirical Delta Brier Score:** `+0.00000`

## 2. Model Performance Comparison
| Experiment | Feature Set | AUROC (Mean ± Std) | PR-AUC | Brier Score | ECE |
|:---|:---|:---:|:---:|:---:|:---:|
| **A0: Academic Baseline** | Pure Academic & Institutional (15 vars) | 0.8013 ± 0.0052 | 0.3642 | 0.0669 | 0.0010 |
| **A1: DLSM Overlap** | Academic + Age + Gender (17 vars) | 0.8012 ± 0.0052 | 0.3642 | 0.0669 | 0.0011 |
| **Delta (A1 - A0)** | Incremental DLSM Overlap Contribution | **-0.00005** | **-0.00006** | **+0.00000** | **+0.0001** |

## 3. Fold-by-Fold Stability
- **A0 Fold AUROCs:** `[0.8019, 0.808, 0.8012, 0.8037, 0.7921]`
- **A1 Fold AUROCs:** `[0.8018, 0.808, 0.8011, 0.8037, 0.792]`
- **Paired Difference t-statistic:** `t = -2.3188`, `p = 0.0812`

## 4. Scientific Interpretation (RULE-004, RULE-005, RULE-019)
Adding DLSM-compatible demographic features (Age, Gender) produces dAUROC = -0.00005 (95% CI [-0.00012, +0.00001]) and dPR-AUC = -0.00006 across 5 GroupKFold folds (p = 0.0812). No statistically detectable incremental predictive signal was observed from overlapping demographics over core academic indicators (GPA, attendance, failed courses, financial stress). These findings do not support direct row-level DLSM integration without synchronous behavioral telemetry (sleep debt, social media screentime, AI study habits).

## 5. What Data WOULD Be Required for a Valid GO Integration?
To achieve a scientifically legitimate GO integration with DLSM, the following conditions must be satisfied:
1. **Synchronous Behavioral Telemetry:** Direct observation of `Sleep_Hours`, `Daily_Social_Media_Hours`, and `Daily_AI_Tool_Usage_Hours` collected concurrently with semester course loads and GPA.
2. **Identical Student Cohort / Linkable Identifiers:** Row linkage via authenticated institutional student ID or IRB-approved pseudonymous research token.
3. **Longitudinal Behavioral Panel:** Repeated measurements of digital habits across semesters to capture habit drift prior to academic declines.