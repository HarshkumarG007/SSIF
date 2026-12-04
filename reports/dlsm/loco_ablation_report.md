# Generalized Leave-One-Covariate-Out (LOCO) Attribution Report
**Framework:** Student Success Intelligence Framework (SSIF)  
**Full Model AUROC:** `0.8014` | **PR-AUC:** `0.3649` | **Brier:** `0.0669`  
**Validation:** 5-Fold GroupKFold (groups=Student_ID, N=79,239)  

| Feature Block             |   N Features |   Full AUROC |   Without-Block AUROC |   Delta AUROC |   95% CI Lower |   95% CI Upper |   Delta PR-AUC |   Delta Brier |   p-value | Significant   |
|:--------------------------|-------------:|-------------:|----------------------:|--------------:|---------------:|---------------:|---------------:|--------------:|----------:|:--------------|
| DLSM_Demographics_Overlap |            2 |       0.8014 |                0.8014 |      -6e-05   |       -0.00013 |        1e-05   |       -3e-05   |       0       |    0.0873 | False         |
| Trajectory_Dynamics       |           15 |       0.8014 |                0.8012 |       0.00014 |       -0.00061 |        0.00092 |        0.00079 |      -5e-05   |    0.6037 | False         |
| Academic_Performance      |            3 |       0.8014 |                0.7883 |       0.01309 |        0.01116 |        0.01487 |        0.03043 |      -0.00169 |    0      | True          |
| Engagement_Telemetry      |            3 |       0.8014 |                0.8    |       0.00134 |        0.00066 |        0.00199 |        0.00163 |      -0.00011 |    0.0052 | False         |
| Financial_Burden          |            9 |       0.8014 |                0.7643 |       0.03704 |        0.03212 |        0.04191 |        0.06189 |      -0.00343 |    0      | True          |
