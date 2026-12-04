# Academic Retention: Longitudinal Survival & Hazard Analysis
**Generated:** 2026-09-29  
**Sample:** 20,000 Students | 6,917 Dropout Events (34.6%) | 13,083 Censored (65.4%)  
**Evaluation:** Kaplan-Meier Non-Parametric Estimator + Cox Proportional Hazards (RULE-009, RULE-016)  

## 1. Overall Model Discrimination: Harrell's C-index = `0.7497`
A concordance index of 0.75 indicates strong discriminative capacity to rank student time-to-dropout.

## 2. Cox Proportional Hazards — Hazard Ratio Summary
| Covariate        |   Coefficient |   Hazard_Ratio |   HR_Lower_95 |   HR_Upper_95 |      p_value |     z_score |
|:-----------------|--------------:|---------------:|--------------:|--------------:|-------------:|------------:|
| Financial_Stress |   0.203943    |       1.22623  |      1.21328  |      1.23932  | 4.08354e-310 |  37.6441    |
| Sem_GPA          |  -0.909935    |       0.402551 |      0.381404 |      0.42487  | 1.58089e-239 | -33.0495    |
| First_Generation |   0.685521    |       1.9848   |      1.89118  |      2.08307  | 3.68286e-170 |  27.8059    |
| Scholarship      |  -0.650721    |       0.521669 |      0.490505 |      0.554814 | 3.13346e-95  | -20.7048    |
| Family_Income    |  -5.9968e-06  |       0.999994 |      0.999993 |      0.999995 | 1.78122e-36  | -12.6134    |
| Attendance       |  -0.0124506   |       0.987627 |      0.984501 |      0.990762 | 1.38048e-14  |  -7.69815   |
| Gender           |  -0.0146709   |       0.985436 |      0.940016 |      1.03305  | 0.542283     |  -0.609364  |
| Age              |  -0.000408403 |       0.999592 |      0.988728 |      1.01058  | 0.941609     |  -0.0732475 |

### Key Epidemiological Interpretations (Observational Cox PH Associations)
1. **First-Generation Status (HR = 1.98, 95% CI: [1.89, 2.08], p < 0.001):** First-generation college students exhibit **nearly double the instantaneous hazard of dropout** at any semester compared to continuing-generation peers (observational association).
2. **Scholarship Buffer (HR = 0.52, 95% CI: [0.49, 0.55], p < 0.001):** Institutional scholarship receipt **is associated with a 48% lower instantaneous dropout hazard** under the proportional hazards model.
3. **Academic GPA (HR = 0.40, 95% CI: [0.38, 0.42], p < 0.001):** Each 1.0 GPA increment **is associated with a 60% lower instantaneous dropout hazard**.
4. **Financial Stress (HR = 1.23, 95% CI: [1.21, 1.24], p < 0.001):** Each unit increment in financial stress **is associated with a 23% higher instantaneous dropout hazard**.

## 3. Kaplan-Meier Cumulative Persistence Probability
- **Semester 1:** 93.3% cumulative persistence probability
- **Semester 2:** 85.1% cumulative persistence probability
- **Semester 3:** 76.8% cumulative persistence probability
- **Semester 4:** 69.6% cumulative persistence probability
- **Semester 5:** 62.7% cumulative persistence probability
- **Semester 6:** 56.8% cumulative persistence probability
- **Semester 7:** 51.1% cumulative persistence probability
- **Semester 8:** 46.3% cumulative persistence probability

## 4. Stratified Log-Rank Tests
- **First_Generation (First-Gen vs Continuing-Gen):** Chi-Square = `481.45` — Statistically Significant (p < 0.001)
- **Scholarship (Scholarship vs No Scholarship):** Chi-Square = `245.43` — Statistically Significant (p < 0.001)
- **Gender (Male vs Female):** Chi-Square = `0.13` — p = 0.7199