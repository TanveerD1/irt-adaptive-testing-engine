# 2PL IRT Calibration & Adaptive Testing (CAT) Report

## 1. Dataset & Calibration Summary
- **Cohort**: 3,000 simulated respondents (`theta ~ N(0, 1)`, `seed=42`)
- **Item Bank**: 50 binary behavioral items (`b_true in [-2.50, 2.50]`, `a_true in [0.65, 2.17]`, mean `a = 1.60`)
- **Estimator**: MML-EM (31 quadrature nodes on `[-4, 4]`, L-BFGS-B with analytical gradients)
- **Convergence**: Converged in **49** iterations (final marginal log-likelihood: `-58,523.62`)

## 2. 2PL Parameter Recovery
| Parameter | Pearson r | RMSE | MAE | Mean Bias |
| :--- | :---: | :---: | :---: | :---: |
| Discrimination (`a`) | 0.9741 | 0.0966 | 0.0720 | +0.0314 |
| Difficulty (`b`) | 0.9987 | 0.0819 | 0.0600 | +0.0300 |
| Calibration EAP `theta` | 0.9669 | 0.2592 | 0.2080 | +0.0260 |

- **Peak Test Information**: `16.03` at `theta = -0.35` (minimum full-bank conditional `SE = 0.2423`)

## 3. CAT Simulation Results (`n=500` stratified examinees)
| Metric | Value |
| :--- | :---: |
| Full Fixed-Form Length | 50 items |
| CAT Mean / Median Items | **21.50** / 17.5 items |
| Average Survey Length Reduction | **57.00%** |
| Core Trait Range (`|theta| <= 1.5`) Mean Items | 17.45 items (**-65.1%**) |
| Extreme Tails (`|theta| > 1.5`) Mean Items | 27.57 items |
| Mean / Median Final `SE(theta_hat)` | **0.3005** / 0.2983 |
| Examinees Reaching `SE < 0.30` | **89.4%** (100.0% in core range) |
| Ability Recovery (`theta_hat` vs `theta_true`) | `r = 0.9748`, `RMSE = 0.3288` |

## 4. Highest- vs. Lowest-Discrimination Items (Recovered)
**Top 5 Information Drivers**
| Item | Domain | `a_true` | `a_hat` | `b_true` | `b_hat` |
| :--- | :--- | :---: | :---: | :---: | :---: |
| ITEM_42 | Emotional Regulation | 2.01 | 2.34 | +1.68 | +1.62 |
| ITEM_06 | Cognitive Flexibility | 2.17 | 2.30 | -1.99 | -1.90 |
| ITEM_19 | Social Attunement | 2.00 | 2.23 | -0.66 | -0.62 |
| ITEM_32 | Emotional Regulation | 2.16 | 2.15 | +0.66 | +0.72 |
| ITEM_12 | Emotional Regulation | 2.12 | 2.15 | -1.38 | -1.32 |

**4 Legacy Low-Discrimination Items (Deprioritized by MFI)**
| Item | Domain | `a_true` | `a_hat` | `b_true` | `b_hat` |
| :--- | :--- | :---: | :---: | :---: | :---: |
| ITEM_46 | Cognitive Flexibility | 0.72 | 0.69 | +2.09 | +2.18 |
| ITEM_05 | Risk Calibration | 0.65 | 0.69 | -2.09 | -1.98 |
| ITEM_17 | Emotional Regulation | 0.78 | 0.90 | -0.87 | -0.65 |
| ITEM_34 | Social Attunement | 0.86 | 0.92 | +0.87 | +0.83 |

## 5. Key Takeaways & Caveats
- Calibrating a 50-item bank (rather than a 30-item uniform bank) provides sufficient Fisher information (`I(theta) > 10.11` plus prior precision) to reliably hit `SE < 0.30` while eliminating over half of administered items.
- In production CAT, Maximum Fisher Information concentrates exposure on the highest-discrimination items; deploy Sympson-Hetter or `a`-stratified exposure control before live high-stakes use.
- Results are derived from a deterministic synthetic dataset (`seed=42`) assuming unidimensionality, local independence, and zero guessing (`c_i = 0`).
