# Employability Phenotype Clustering & Stability Audit (Phase 4D)
**Framework:** Student Success Intelligence Framework (SSIF)  
**Sample:** N = 215 MBA Candidates (RULE-025 exploratory power caveat)  
**Selected Configuration:** k = 2 | Bootstrap ARI = `0.8551 +/- 0.0844`  
**Governance Verdict:** `STABLE PHENOTYPE SOLUTION (k=2, ARI=0.8551 > 0.70)`  

## 1. Multi-k Stability Grid (k=2..4)
|   k |   Silhouette |   Bootstrap Mean ARI |   Bootstrap Std ARI | RULE-017 Gate (>0.70)   |
|----:|-------------:|---------------------:|--------------------:|:------------------------|
|   2 |       0.2511 |               0.8551 |              0.0844 | PASSED                  |
|   3 |       0.2523 |               0.6606 |              0.2566 | FAILED (Unstable)       |
|   4 |       0.2521 |               0.6679 |              0.1812 | FAILED (Unstable)       |

## 2. Profile Breakdown (k=2)
|   Cluster_ID | Phenotype                                 |   N_Candidates |   Share_Pct |   Placement_Rate_Pct |   WorkEx_Share_Pct |   Mean_Degree_Pct |   Mean_Etest_Pct |   Placed_N |   Placed_Median_Salary_INR |
|-------------:|:------------------------------------------|---------------:|------------:|---------------------:|-------------------:|------------------:|-----------------:|-----------:|---------------------------:|
|            0 | Academically Strong / Early-Career Cohort |             95 |        44.2 |                 94.7 |               55.8 |              70.9 |             79.5 |         90 |                     278000 |
|            1 | Emerging Readiness / Development Cohort   |            120 |        55.8 |                 48.3 |               17.5 |              62.7 |             66.2 |         58 |                     250000 |

## 3. Methodological Notes (RULE-010, RULE-017, RULE-025)
- Salaries are strictly evaluated only over placed candidates (`Placed_N`) to avoid target leakage.
- Cluster counts with bootstrap ARI <= 0.70 (`k=3, k=4`) fail the RULE-017 stability gate and are never assigned semantic phenotype labels.