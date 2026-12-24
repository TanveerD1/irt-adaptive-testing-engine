# 2PL IRT Calibration & Adaptive Testing (CAT) Engine

[![Live Interactive Dashboard](https://img.shields.io/badge/Live%20Dashboard-GitHub%20Pages-38bdf8?style=for-the-badge)](https://tanveerd1.github.io/irt-adaptive-testing-engine/)
[![GitHub Repository](https://img.shields.io/badge/GitHub-Repository-0f172a?style=for-the-badge&logo=github)](https://github.com/TanveerD1/irt-adaptive-testing-engine)

- **Live Interactive Dashboard:** https://tanveerd1.github.io/irt-adaptive-testing-engine/
- **GitHub Repository:** https://github.com/TanveerD1/irt-adaptive-testing-engine

---

## Business Problem

Long fixed-form behavioral, psychometric, and screening assessments suffer from respondent fatigue, careless responding, and high drop-off rates—yet arbitrarily cutting items degrades measurement precision where decisions matter most.

This proof-of-concept demonstrates a production-style **2-Parameter Logistic (2PL) Item Response Theory (IRT)** calibration pipeline paired with a **Computerized Adaptive Testing (CAT)** simulation engine. Instead of administering every item to every respondent, the engine dynamically selects the single most informative unanswered item for each examinee's current ability estimate and stops as soon as target precision ($\text{SE}(\hat{\theta}) < 0.30$) is achieved.

---

## Behavioral & Statistical Methodology

1. **Synthetic 2PL Data Generation** ([data/generate_synthetic_data.py](data/generate_synthetic_data.py))
   - **Calibration cohort:** $N = 3{,}000$ respondents drawn from $\theta_j \sim \mathcal{N}(0, 1)$ (`seed=42`).
   - **Operational item bank:** $I = 50$ binary items spanning difficulty $b_i \in [-2.50, 2.50]$ and discrimination $a_i \in [0.65, 2.17]$ (mean $a = 1.60$), including 4 deliberately weaker legacy items ($a_i \in [0.65, 0.86]$) to test parameter recovery across the spectrum and demonstrate how adaptive selection avoids low-information items.
   - **Why 50 items rather than 30?** With a uniform 30-item bank across $[-2.5, 2.5]$, maximum Fisher information caps below the $1 / 0.30^2 = 11.11$ precision threshold required for $\text{SE}(\theta) < 0.30$. A 50-item operational bank provides peak information $I(\theta) \approx 16.03$, enabling substantial test-length reduction while hitting target precision across the trait continuum.
   - **Response model:**
     $$P(Y_{ji} = 1 \mid \theta_j) = \frac{1}{1 + \exp\big(-a_i(\theta_j - b_i)\big)}$$

2. **MML-EM Item Calibration** ([src/pipeline.py](src/pipeline.py))
   - Estimates item parameters $(\hat{a}_i, \hat{b}_i)$ via **Marginal Maximum Likelihood with Expectation-Maximization (MML-EM)**.
   - **E-step:** 31-node standard-normal quadrature on $[-4.0, 4.0]$ with log-sum-exp stabilization computes posterior weights and expected counts $(R_{iq}, N_q)$.
   - **M-step:** Separable per-item `L-BFGS-B` optimization with **analytical gradients**, parameter bounds ($a \in [0.25, 3.50]$, $b \in [-4.00, 4.00]$), and mild weakly-informative stabilizing priors ($\log a_i \sim \mathcal{N}(\log 1.35, 1.0^2)$, $b_i \sim \mathcal{N}(0, 3.0^2)$).
   - **Scoring:** Expected A Posteriori (EAP) ability estimates $\hat{\theta}_j$ and conditional standard errors $\text{SE}(\theta) = 1 / \sqrt{I(\theta) + 1}$.

3. **Computerized Adaptive Testing (CAT) Simulation**
   - Evaluates $n = 500$ stratified examinees spanning $\theta \in [-2.5, 2.5]$.
   - Uses MML-EM *estimated* parameters $(\hat{a}_i, \hat{b}_i)$—never ground truth—for item selection and scoring.
   - Selects the next unanswered item via **Maximum Fisher Information (MFI)** at the provisional EAP $\hat{\theta}$, updates posterior $\hat{\theta}$ and $\text{SE}(\hat{\theta})$, and stops when $\text{SE}(\hat{\theta}) < 0.30$ (min 5 items) or the 50-item bank is exhausted.

---

## Simulated Benchmark Results

| Metric | Value |
| :--- | :---: |
| MML-EM Convergence | **49 iterations** (marginal LL = `-58,523.62`) |
| Discrimination Recovery (`a_hat` vs. `a_true`) | **`r = 0.9741`**, RMSE = `0.0966`, MAE = `0.0720` |
| Difficulty Recovery (`b_hat` vs. `b_true`) | **`r = 0.9987`**, RMSE = `0.0819`, MAE = `0.0600` |
| Peak Full-Bank Test Information | **`16.03`** at $\theta = -0.35$ (min SE = `0.2423`) |
| Fixed Full-Form Length | `50` items |
| CAT Mean / Median Length | **`21.50`** / `17.5` items (**-57.0% reduction**) |
| Core Trait Range ($\lvert\theta\rvert \le 1.5$) Length | **`17.45`** items (**-65.1% reduction**, `100.0%` hit SE < 0.30) |
| Examinees Meeting $\text{SE}(\hat{\theta}) < 0.30$ | **`89.4%`** (mean SE = `0.3005`, median SE = `0.2983`) |
| CAT Ability Recovery ($\hat{\theta}$ vs. $\theta_{\text{true}}$) | **`r = 0.9748`**, RMSE = `0.3288`, bias = `+0.0180` |

Full outputs are saved in [outputs/summary_metrics.json](outputs/summary_metrics.json), [outputs/summary_report.md](outputs/summary_report.md), [outputs/item_parameters.csv](outputs/item_parameters.csv), and [outputs/cat_simulation_results.csv](outputs/cat_simulation_results.csv).

---

## Visual Results

### 2PL Item Characteristic Curves & Test Information Function
![2PL IRT Calibration Diagnostics: ICCs and TIF](outputs/icc_and_tif.png)

*Interactive version:* [docs/icc_and_tif.html](docs/icc_and_tif.html)

### CAT Survey Length Reduction & Ability Recovery
![CAT Simulation: Survey Length Reduction and Precision Recovery](outputs/cat_efficiency_recovery.png)

*Interactive version:* [docs/cat_efficiency_recovery.html](docs/cat_efficiency_recovery.html)

---

## Architecture

```mermaid
flowchart LR
    A["data/generate_synthetic_data.py<br/>3,000 x 50 2PL Responses (seed=42)"] --> B["data/*.csv<br/>Responses + Ground Truth"]
    B --> C["src/pipeline.py<br/>MML-EM (31-node quad + L-BFGS-B)"]
    C --> D["Recovered Bank & Diagnostics<br/>item_parameters.csv, ICCs, TIF, SE(theta)"]
    D --> E["CAT Simulation (n=500)<br/>MFI Selection + EAP Updates (SE < 0.30)"]
    E --> F["outputs/<br/>PNG (1200x700), HTML, CSV, JSON, MD"]
    F --> G["docs/index.html<br/>GitHub Pages Dashboard"]
```

---

## Data Provenance, Assumptions & Limitations

- **Deterministic Synthetic Data:** All response matrices, item parameters, and examinee ability values are synthetically generated using `seed=42` (`data/generate_synthetic_data.py`). No human-subject or proprietary customer data is included.
- **Unidimensionality:** Assumes a single dominant latent trait $\theta$ drives response probabilities across all 50 items. Real behavioral batteries often exhibit sub-domain structure requiring factor analysis or multidimensional IRT validation.
- **Local Independence:** Assumes item responses are conditionally independent given $\theta$. Item chaining or shared wording artifacts can inflate apparent discrimination and overestimate precision.
- **2PL Model (No Guessing Parameter):** Fixes the lower asymptote at $c_i = 0$, which suits Likert-dichotomized behavioral or attitude items but does not capture random guessing in high-stakes multiple-choice knowledge tests (where a 3PL model is appropriate).
- **EAP Shrinkage in Tails:** The standard-normal $\mathcal{N}(0, 1)$ prior stabilizes estimation and reduces MSE overall, while pulling extreme examinee estimates slightly toward zero where fewer items exist.
- **Item Exposure Control:** Pure Maximum Fisher Information disproportionately administers the highest-discrimination items. Live operational CAT deployments should add **Sympson-Hetter**, **randomesque**, or **$a$-stratified** exposure control alongside content-balancing constraints.

---

## Quickstart

```bash
# 1. Install CPU-only dependencies
python -m pip install -r requirements.txt

# 2. Generate the deterministic synthetic 2PL dataset (seed=42)
python data/generate_synthetic_data.py

# 3. Run MML-EM calibration, CAT simulation, chart exports, and docs/ dashboard
python src/pipeline.py
```

On Windows PowerShell:

```powershell
.venv\Scripts\python.exe data\generate_synthetic_data.py
.venv\Scripts\python.exe src\pipeline.py
```

---

## License

MIT — Portfolio Proof-of-Concept by [TanveerD1](https://github.com/TanveerD1) (SFU B.A. Psych · USIU-Africa B.Sc. Data Science).
