# 2PL IRT Calibration & Adaptive Testing (CAT) Engine

[![Launch Live Interactive Dashboard](https://img.shields.io/badge/Live_Dashboard-Launch_Interactive-0284C7?style=for-the-badge)](https://tanveerd1.github.io/irt-adaptive-testing-engine/)

**Portfolio Hub:** [tanveerd1.github.io](https://tanveerd1.github.io/) · **Flagship SaaS:** [BehaviorOS](https://github.com/TanveerD1/behavior-os-engine) · **Source:** [github.com/TanveerD1/irt-adaptive-testing-engine](https://github.com/TanveerD1/irt-adaptive-testing-engine)

### Quick-Jump Table of Contents
- [2. TL;DR Executive Summary (30-Second Read)](#2-tldr-executive-summary-30-second-read)
- [3. The Real-World Business Problem (In Plain English)](#3-the-real-world-business-problem-in-plain-english)
- [4. The Psychology Behind Human Behavior Here](#4-the-psychology-behind-human-behavior-here)
- [5. Data Science Translated (Zero-Jargon Dictionary)](#5-data-science-translated-zero-jargon-dictionary)
- [6. Step-by-Step Pipeline Walkthrough (Input → Output)](#6-step-by-step-pipeline-walkthrough-input--output)
- [7. Visual Results & "How to Read Every Chart" Guide](#7-visual-results--how-to-read-every-chart-guide)
- [8. Benchmark Results & Concrete ROI Impact](#8-benchmark-results--concrete-roi-impact)
- [9. Data Provenance, Honest Limitations & 3-Command Quickstart](#9-data-provenance-honest-limitations--3-command-quickstart)

---

## 2. TL;DR Executive Summary (30-Second Read)

- **What it is:** A smart questionnaire engine that calibrates a 50-question assessment bank, spots weak/noisy questions automatically, and dynamically picks only the most useful next question for each person until it reaches high measurement accuracy.
- **Who it is for:** HR & Talent Leaders, EdTech Product Managers, Clinical/NGO Screening Directors, and Market Research Teams running assessments, onboarding surveys, or intake questionnaires where drop-off hurts data quality.
- **What goes in:** A spreadsheet of past yes/no or agree/disagree responses (`data/irt_responses.csv`, 3,000 people × 50 questions) plus the question metadata (`data/ground_truth_items.csv`).
- **What comes out:** Graded quality scores for every question (`outputs/item_parameters.csv`), adaptive test simulation results for 500 people (`outputs/cat_simulation_results.csv`), two interactive dashboards (`docs/index.html`), two static executive charts (`outputs/*.png`), and exact summary reports (`outputs/summary_metrics.json`, `outputs/summary_report.md`).
- **Bottom-line business impact:** Cuts average survey length from **50 questions down to 21.5 questions (−57.0%)**, and down to **17.45 questions (−65.1%)** for typical respondents, while achieving **97.5% score correlation (`r = 0.9748`)** with full accuracy and hitting the target precision bar (`SE < 0.30`) for **100.0% of average-range respondents**.

---

## 3. The Real-World Business Problem (In Plain English)

Organizations rely on surveys, hiring assessments, certification exams, and intake screenings to make high-stakes decisions. Yet almost all of them still hand **every single person the exact same long form**:

1. **Survey fatigue destroys completion rates:** Asking someone 50 fixed questions, many of which feel way too easy or way too hard, causes busy applicants, students, or clients to quit halfway through or click random answers just to finish.
2. **Bluntly cutting questions ruins accuracy:** If managers randomly chop a 50-question form down to 20 fixed questions, they lose the ability to tell high, medium, and low scorers apart reliably.
3. **Bad questions hide inside the bank:** Legacy items written years ago often do a poor job of distinguishing between two people at different levels, wasting everyone's time while adding noise to final scores.

This engine solves all three problems at once: it grades every question scientifically, ignores weak legacy questions automatically, and serves each person a **custom-shortened quiz** that stops the instant your team has a trustworthy score.

---

## 4. The Psychology Behind Human Behavior Here

- **Response Fatigue & Satisficing:** Psychometric research shows that after roughly 15-20 repetitive items, human attention dips sharply. Instead of thinking carefully ("optimizing"), respondents switch to "satisficing", skimming, straight-lining the same option, or dropping out completely. Shorter, well-matched assessments keep people engaged and produce cleaner data.
- **Optimal Challenge & Perceived Relevance:** When an assessment skips questions that are obviously too easy or impossibly hard for someone's level, the experience feels respectful, tailored, and fair, reducing test anxiety and abandonment.
- **Separating Signal from Wording Noise:** Not all questions measure a human trait equally well. Some questions tap directly into the core skill or attitude (high discrimination); others are ambiguously worded so both high and low scorers answer similarly (low discrimination). Traditional "count the checkmarks" scoring treats every question as equally valuable, which masks measurement error.

---

## 5. Data Science Translated (Zero-Jargon Dictionary)

**Everyday Analogy:** Think of a good doctor doing a quick intake check. They do not ask all 50 questions on a master checklist. After hearing your first two answers, they immediately ask the *one* follow-up question that narrows down the diagnosis fastest, and they stop asking the moment they are confident enough to act.

| Technical Term | Plain-English Meaning | Why It Matters Financially |
| :--- | :--- | :--- |
| **2PL Item Response Theory (IRT)** | A mathematical scoring system that grades both the *person* and every *question* on the same ruler. | Lets you shorten surveys safely and compare scores even when two people answered different questions. |
| **Difficulty (`b`)** | How hard a question is to agree with or get right (negative = easy, zero = average, positive = hard). | Ensures your question bank covers beginners, typical people, and top performers without blind spots. |
| **Discrimination (`a`)** | How sharply a question separates someone slightly below average from someone slightly above average (steepness). | Flags weak, confusing legacy questions so you can cut dead weight and lower drop-off. |
| **Latent Trait (`θ`, theta)** | A person's true underlying score (e.g., skill level, readiness, or attitude) placed on a standard bell curve centered at `0`. | Turns raw checkboxes into a fair, standardized score ready for hiring, placement, or segmentation. |
| **MML-EM Calibration** | The automated training loop that reads 3,000 historical answer sheets and figures out each question's true `a` and `b` scores. | Recovers exact question difficulty (`r = 0.9987`) and sharpness (`r = 0.9741`) automatically with zero manual tagging. |
| **Test Information Function (TIF)** | A chart showing *where* your question bank is sharpest (higher information = smaller error bars). | Reveals exact gaps where your bank needs better questions before you spend money fielding a survey. |
| **Standard Error (`SE`) & Target `< 0.30`** | The size of the uncertainty margin around a person's score (smaller = more trustworthy). | Acts as an automatic "stop rule" so you never over-test or stop prematurely. |
| **CAT (Computerized Adaptive Testing)** | The live engine that picks the single most informative next question (`MFI`) based on previous answers and stops when `SE < 0.30`. | Delivers **57.0% shorter assessments** (**65.1% shorter** for typical users) with virtually identical scores. |

---

## 6. Step-by-Step Pipeline Walkthrough (Input → Output)

```mermaid
flowchart LR
    A["Input CSVs<br/>irt_responses.csv (3,000 × 50)<br/>ground_truth_items.csv (50 items)"] --> B["MML-EM Calibration<br/>31-node grid · 49 iterations<br/>Recovers a_hat & b_hat"]
    B --> C["Item Bank Diagnostics<br/>ICCs, TIF curve, SE(theta)<br/>item_parameters.csv"]
    C --> D["Adaptive Engine (CAT)<br/>n = 500 examinees<br/>MFI picks best next item"]
    D --> E{"SE < 0.30?"}
    E -- "No (and < 50 items)" --> D
    E -- "Yes (or 50 items hit)" --> F["Final Outputs<br/>cat_simulation_results.csv<br/>PNG, HTML, JSON & MD reports"]
```

1. **Step 1, Ingest Historical Responses (`data/irt_responses.csv`):** Reads 3,000 respondents × 50 binary (`0`/`1`) questions spanning 5 behavioral domains (`10` items each: *Cognitive Flexibility*, *Emotional Regulation*, *Impulse Control*, *Social Attunement*, *Risk Calibration*), plus `data/ground_truth_items.csv` (`item_id`, `domain`, `a_true`, `b_true`).
2. **Step 2, Calibrate the Question Bank (`MML-EM`):** Using only the `0`/`1` answer matrix (never peeking at true parameters), runs 49 EM optimization loops to estimate every question's difficulty (`b_hat`) and sharpness (`a_hat`). It successfully flags the 4 deliberately weaker legacy items (`a_true` from `0.65` to `0.86`).
3. **Step 3, Map Bank Precision (`TIF` & `SE`):** Computes how much measurement power the 50-question bank delivers across the full ability spectrum (peak information `16.03` at `θ = -0.35`, minimum error `SE = 0.2423`).
4. **Step 4, Run Adaptive Testing (`CAT` on 500 New Examinees):** Tests 500 stratified people spanning `θ ∈ [-2.5, +2.5]` using only the *estimated* question scores (`a_hat`, `b_hat`). After each answer, the engine recalculates the person's provisional score (`EAP`) and picks the single remaining question with the highest information at that score (`MFI`).
5. **Step 5, Auto-Stop When Confident:** Stops administering items the moment a person's uncertainty drops below `SE < 0.30` (minimum 5 items) or when all 50 items are used up.
6. **Step 6, Export Executive Artifacts (`outputs/`):**
   - `outputs/item_parameters.csv`, True vs. estimated difficulty, sharpness, error, peak information, and endorsement rate for all 50 questions.
   - `outputs/cat_simulation_results.csv`, Person-by-person adaptive length, final score, standard error, stop reason, and first 3 questions served.
   - `outputs/icc_and_tif.png` & `.html`, Static and interactive question-quality and bank-precision charts.
   - `outputs/cat_efficiency_recovery.png` & `.html`, Static and interactive time-savings and accuracy charts.
   - `outputs/summary_metrics.json` & `outputs/summary_report.md`, Complete benchmark metrics and top/bottom item rankings.

---

## 7. Visual Results & "How to Read Every Chart" Guide

### Chart 1: Item Characteristic Curves (ICCs) & Test Information Function (TIF)

![2PL IRT Calibration Diagnostics: ICCs and TIF](outputs/icc_and_tif.png)

- **X-Axis & Y-Axis (In Plain Words):**
  - *Left panel (ICCs):* **Horizontal axis** = person's underlying level (`θ`, where `0` is average, `-2` is low, `+2` is high). **Vertical axis** = chance (`0%` to `100%`) that they answer "yes" / correctly.
  - *Right panel (TIF & Error):* **Horizontal axis** = person's underlying level (`θ`). **Left vertical axis (blue)** = Test Information (measurement power, higher is better). **Right vertical axis (orange)** = Standard Error `SE(θ)` (uncertainty margin, lower is better).
- **What to Look For:**
  - *Left panel curves:* Notice the **8 colored S-shaped curves** marching from left (easy items like blue `ITEM_02`, `b = -2.23`) to right (hard items like red `ITEM_45`, `b = +2.05`). **Steeper curves = sharper questions** (e.g., green `ITEM_24`, `a = 2.13`). The **dashed purple line (`ITEM_46`, `a = 0.69`)** is flat, it barely distinguishes between high and low scorers, exposing it as a weak legacy item.
  - *Right panel shaded zone:* The **blue hill** peaks at `16.03` around `θ = -0.35`. Wherever the **orange error curve** dips below the **red dashed target line (`SE = 0.30`)**, highlighted in **light blue shading** across roughly `θ ∈ [-2.3, +2.1]`, your bank delivers high-precision scores.
- **Business Decision Rule:**
  - **Rewrite or retire** any question that looks flat like the **dashed purple curve (`a < 0.95`)**, it adds survey length without adding signal.
  - **Write new targeted questions** wherever the **orange curve rises above `0.30`** (the extreme left/right tails) if your organization makes high-stakes decisions about very low or very high scorers.

---

### Chart 2: CAT Survey Length Reduction & Ability Recovery

![CAT Simulation: Survey Length Reduction and Precision Recovery](outputs/cat_efficiency_recovery.png)

- **X-Axis & Y-Axis (In Plain Words):**
  - *Left panel:* **Horizontal axis** = person's true level (`θ` from `-2.5` to `+2.5`). **Vertical axis** = how many questions the adaptive engine actually had to ask (up to `50`).
  - *Right panel:* **Horizontal axis** = true hidden score (`θ_true`). **Vertical axis** = estimated score from the shortened adaptive test (`θ_hat`). The small **inset chart** at the bottom-right shows average final error (`SE`) across the spectrum relative to the **red dashed `0.30` goal line**.
- **What to Look For:**
  - *Left panel U-shape:* The **thick blue line** (average questions asked) sits flat near **16-19 questions** across the entire middle (`|θ| ≤ 1.5`), far below the **black dashed 50-item fixed line** and below the **teal dotted overall average (`21.5` items, `−57.0%`)**. Only **red dots** at the far left and right extremes (`53` out of `500` people) run through all 50 questions because fewer extreme items exist in the bank.
  - *Right panel diagonal:* **Teal dots (`89.4%` met `SE < 0.30`)** hug the **black dashed diagonal (`y = x`, perfect match)** tightly (`r = 0.9748`). **Red dots** appear only at the extreme tips (`|θ| > 2.0`).
- **Business Decision Rule:**
  - **Deploy adaptive testing** immediately for general-population surveys, talent screening, or intake assessments: typical users finish **65.1% faster** (`17.45` items vs. `50`) with **100.0%** hitting target accuracy.
  - **Expand extreme-tail items** (very easy and very hard) *only* if you frequently need ultra-precise rankings among the top 2-5% or bottom 2-5% of respondents.

---

## 8. Benchmark Results & Concrete ROI Impact

All numbers below are verified directly against `outputs/summary_metrics.json` and `outputs/summary_report.md`.

| Benchmark Metric | Fixed 50-Item Form | Adaptive Engine (CAT) | Improvement / Accuracy |
| :--- | :---: | :---: | :--- |
| **Average Questions per Person** | `50.0` items | **`21.5` items** (median `17.5`) | **`−57.0%` shorter** |
| **Typical Respondents (`\|θ\| ≤ 1.5`)** | `50.0` items | **`17.45` items** | **`−65.1%` shorter (`100.0%` hit SE `< 0.30`)** |
| **Extreme-Tail Respondents (`\|θ\| > 1.5`)** | `50.0` items | `27.57` items | `−44.9%` shorter |
| **Respondents Meeting `SE < 0.30`** | ~96%+ (full bank) | **`89.4%`** (`447 / 500`) | Mean `SE = 0.3005`, median `0.2983` |
| **True Score Recovery (`θ_hat` vs. `θ_true`)** | Full-bank baseline (`r = 0.9669`) | **`r = 0.9748`** (`RMSE = 0.3288`) | Nearly zero bias (`+0.0180`) |
| **Question Difficulty Recovery (`b`)** |, | **`r = 0.9987`** (`RMSE = 0.0819`) | Converged in `49` iterations |
| **Question Sharpness Recovery (`a`)** |, | **`r = 0.9741`** (`RMSE = 0.0966`) | Automatically flags 4 weak items |

### Concrete Operational & ROI Impact
- **Time Returned to Respondents:** If a 50-question assessment takes **15 minutes** on average, cutting it by **57.0%** lowers average time to **~6.5 minutes**, and down to **~5.2 minutes** for typical respondents (`−65.1%`). Across **10,000 applicants or survey takers per year**, that saves **~1,425 hours** of respondent time (illustrative estimate).
- **Higher Completion Rates & Lower Cost-per-Complete:** Shorter, relevant assessments dramatically curb mid-survey abandonment, lowering paid panel incentives or recruiting pipeline drop-off while avoiding the accuracy loss of naive form truncation.
- **Data-Driven Bank Hygiene:** Automatically pinpoints the 4 weakest legacy items (`ITEM_05`, `ITEM_46`, `ITEM_17`, `ITEM_34`, `a_true = 0.65–0.86`) and surfaces the top 5 information drivers (`ITEM_42`, `ITEM_06`, `ITEM_19`, `ITEM_32`, `ITEM_12`).

---

## 9. Data Provenance, Honest Limitations & 3-Command Quickstart

### Data Provenance
- All response matrices, true question parameters, and examinee ability values are **deterministic synthetic data** created by `data/generate_synthetic_data.py` with **`seed=42`** (`3,000` calibration respondents × `50` items, plus `500` CAT test examinees). No real human-subject or proprietary customer records are included.

### Honest Statistical Assumptions & Limitations
1. **Single-Trait Assumption (Unidimensionality):** The model assumes all 50 questions measure one overarching trait. Real-world questionnaires often blend multiple separate skills or attitudes; validate with factor analysis before combining domains into a single adaptive score.
2. **Independent Answers (Local Independence):** Assumes a person's answer to question A doesn't give away or bias their answer to question B. Pairs of nearly identical questions inflate perceived accuracy.
3. **No Guessing Parameter (2PL vs. 3PL):** Fixes the chance of getting a hard question right by pure luck at `0%`. That fits attitude/behavioral self-reports well, but high-stakes multiple-choice knowledge exams should upgrade to a **3PL model** to account for random guessing.
4. **Slight Pull Toward Average in the Extremes:** Using a standard bell-curve prior stabilizes scoring overall, while gently pulling very high or very low estimates slightly toward zero where fewer questions exist.
5. **Item Over-Exposure in Live Exams:** Pure "always pick the sharpest question" selection (`MFI`) shows the same top items to almost every test taker. Live high-stakes testing programs must add **Sympson-Hetter**, **randomesque**, or **`a`-stratified exposure control** plus content-balancing rules so exam items stay secure and all 5 domains remain represented.

### 3-Command Quickstart

```powershell
# 1. Install CPU-only dependencies
python -m pip install -r requirements.txt

# 2. Generate the deterministic synthetic 2PL dataset (seed=42)
python data/generate_synthetic_data.py

# 3. Run MML-EM calibration, CAT simulation, and regenerate all charts & reports
python src/pipeline.py
```

---

*Built by [TanveerD1](https://github.com/TanveerD1) · Quantitative Behavioral Scientist & Psychometric Data Engineer (SFU B.A. Psych · USIU-Africa B.Sc. Data Science)*
