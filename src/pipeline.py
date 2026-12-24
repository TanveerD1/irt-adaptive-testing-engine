"""2PL IRT calibration (MML-EM) and Computerized Adaptive Testing (CAT) engine.

Pipeline stages:
1. Load synthetic binary item responses and ground-truth parameters.
2. Fit a 2-Parameter Logistic (2PL) IRT model via Marginal Maximum Likelihood
   with Expectation-Maximization (MML-EM), 31-node quadrature on [-4, 4], and
   L-BFGS-B optimization using analytical gradients and weak stabilizing priors.
3. Compute parameter recovery metrics (Pearson r, RMSE, MAE) and EAP ability
   estimates for the calibration cohort.
4. Compute Item Characteristic Curves (ICCs), Test Information Function (TIF),
   and conditional standard error SE(theta) = 1 / sqrt(TIF(theta) + 1).
5. Run a CAT simulation across 500 stratified examinees on [-2.5, 2.5] using
   Maximum Fisher Information item selection (no duplicates), EAP provisional
   theta updates, min 5 / max bank_size items, stopping at SE(theta_hat) < 0.30.
6. Export static 1200x700 PNG charts, interactive Plotly HTML charts, CSVs,
   JSON summary metrics, Markdown report, and a self-contained docs/ dashboard.
"""

from __future__ import annotations

import json
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from scipy.optimize import minimize
from scipy.stats import norm

ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT_DIR / "data"
OUTPUTS_DIR = ROOT_DIR / "outputs"
DOCS_DIR = ROOT_DIR / "docs"

# Quadrature and optimization settings
N_QUAD_NODES = 31
QUAD_MIN, QUAD_MAX = -4.0, 4.0
EM_MAX_ITER = 80
EM_TOL = 1e-4

# Mild weakly-informative priors for numerical stability (negligible bias at N=3000)
LOG_A_PRIOR_MU = float(np.log(1.35))
LOG_A_PRIOR_SD = 1.0
B_PRIOR_SD = 3.0
A_BOUNDS = (0.25, 3.50)
B_BOUNDS = (-4.00, 4.00)

# CAT simulation settings
CAT_N_EXAMINEES = 500
CAT_THETA_MIN, CAT_THETA_MAX = -2.5, 2.5
CAT_MIN_ITEMS = 5
CAT_SE_THRESHOLD = 0.30
CAT_SEED = 2026

# Branded palette
COLOR_BLUE = "#2563EB"
COLOR_CYAN = "#0284C7"
COLOR_TEAL = "#0D9488"
COLOR_AMBER = "#D97706"
COLOR_RED = "#DC2626"
COLOR_SLATE = "#334155"
COLOR_MUTED = "#64748B"
COLOR_GRID = "#E2E8F0"


@dataclass
class MMLFitResult:
    """Container for fitted 2PL IRT parameters and convergence diagnostics."""

    a_hat: np.ndarray
    b_hat: np.ndarray
    theta_eap: np.ndarray
    theta_se: np.ndarray
    quad_nodes: np.ndarray
    quad_weights: np.ndarray
    log_likelihood_history: list[float]
    iterations: int
    converged: bool


def sigmoid(z: np.ndarray) -> np.ndarray:
    """Numerically stable logistic sigmoid."""
    return 1.0 / (1.0 + np.exp(-np.clip(z, -35.0, 35.0)))


def build_quadrature(
    n_nodes: int = N_QUAD_NODES, low: float = QUAD_MIN, high: float = QUAD_MAX
) -> Tuple[np.ndarray, np.ndarray]:
    """Build normalized standard-normal quadrature nodes and weights on [low, high]."""
    nodes = np.linspace(low, high, n_nodes)
    raw_weights = norm.pdf(nodes, loc=0.0, scale=1.0)
    weights = raw_weights / raw_weights.sum()
    return nodes, weights


def item_probabilities(
    theta: np.ndarray, a: np.ndarray, b: np.ndarray
) -> np.ndarray:
    """Compute P(Y=1 | theta) with shape (n_items, n_theta)."""
    return sigmoid(a[:, None] * (theta[None, :] - b[:, None]))


def item_information(
    theta: np.ndarray, a: np.ndarray, b: np.ndarray
) -> np.ndarray:
    """Compute 2PL Fisher information matrix with shape (n_items, n_theta)."""
    p = item_probabilities(theta, a, b)
    return (a[:, None] ** 2) * p * (1.0 - p)


def _neg_penalized_item_ll(
    params: np.ndarray,
    r_iq: np.ndarray,
    n_q: np.ndarray,
    nodes: np.ndarray,
) -> Tuple[float, np.ndarray]:
    """Negative penalized expected log-likelihood and analytical gradient for one item."""
    a_val = float(params[0])
    b_val = float(params[1])

    z = a_val * (nodes - b_val)
    p = np.clip(sigmoid(z), 1e-12, 1.0 - 1e-12)

    ll = float(np.sum(r_iq * np.log(p) + (n_q - r_iq) * np.log(1.0 - p)))

    log_a = np.log(max(a_val, 1e-8))
    prior_a = -0.5 * ((log_a - LOG_A_PRIOR_MU) / LOG_A_PRIOR_SD) ** 2
    prior_b = -0.5 * (b_val / B_PRIOR_SD) ** 2
    nll = -(ll + prior_a + prior_b)

    diff = r_iq - n_q * p
    grad_a = np.sum(diff * (nodes - b_val)) - (log_a - LOG_A_PRIOR_MU) / (
        a_val * LOG_A_PRIOR_SD**2
    )
    grad_b = -a_val * np.sum(diff) - b_val / (B_PRIOR_SD**2)

    return nll, np.array([-grad_a, -grad_b], dtype=float)


def fit_2pl_mml_em(
    responses: np.ndarray,
    n_nodes: int = N_QUAD_NODES,
    max_iter: int = EM_MAX_ITER,
    tol: float = EM_TOL,
) -> MMLFitResult:
    """Fit a 2PL IRT model using MML-EM with L-BFGS-B M-steps and analytical gradients."""
    y = responses.astype(np.float64)
    n_respondents, n_items = y.shape
    nodes, weights = build_quadrature(n_nodes=n_nodes)
    log_weights = np.log(np.clip(weights, 1e-30, 1.0))

    # Classical-test-theory inspired initialization
    p_obs = np.clip(y.mean(axis=0), 0.02, 0.98)
    b = np.clip(-norm.ppf(p_obs), -2.5, 2.5)
    total_score = y.sum(axis=1)
    r_pb = np.array(
        [
            np.corrcoef(y[:, i], total_score - y[:, i])[0, 1]
            for i in range(n_items)
        ]
    )
    r_pb = np.clip(np.nan_to_num(r_pb, nan=0.35), 0.15, 0.85)
    a = np.clip(1.7 * r_pb / np.sqrt(1.0 - r_pb**2), 0.6, 2.2)

    ll_history: list[float] = []
    converged = False
    it = 0

    for it in range(1, max_iter + 1):
        # E-step
        probs = np.clip(item_probabilities(nodes, a, b), 1e-12, 1.0 - 1e-12)
        log_lik_jq = y @ np.log(probs) + (1.0 - y) @ np.log(1.0 - probs)
        log_joint = log_lik_jq + log_weights[None, :]
        max_lj = log_joint.max(axis=1, keepdims=True)
        log_norm = max_lj + np.log(np.sum(np.exp(log_joint - max_lj), axis=1, keepdims=True))
        marginal_ll = float(np.sum(log_norm))
        ll_history.append(marginal_ll)

        post_w = np.exp(log_joint - log_norm)  # (N, Q)
        n_q = post_w.sum(axis=0)  # (Q,)
        r_iq = y.T @ post_w  # (I, Q)

        # M-step (separable across items)
        a_new = np.empty_like(a)
        b_new = np.empty_like(b)
        for i in range(n_items):
            res = minimize(
                _neg_penalized_item_ll,
                x0=np.array([a[i], b[i]], dtype=float),
                args=(r_iq[i], n_q, nodes),
                method="L-BFGS-B",
                jac=True,
                bounds=[A_BOUNDS, B_BOUNDS],
                options={"maxiter": 60, "ftol": 1e-9},
            )
            a_new[i], b_new[i] = res.x[0], res.x[1]

        max_delta = float(max(np.max(np.abs(a_new - a)), np.max(np.abs(b_new - b))))
        a, b = a_new, b_new

        if it > 2 and max_delta < tol:
            converged = True
            break

    # Final EAP ability estimates & posterior SE for the calibration cohort
    probs = np.clip(item_probabilities(nodes, a, b), 1e-12, 1.0 - 1e-12)
    log_lik_jq = y @ np.log(probs) + (1.0 - y) @ np.log(1.0 - probs)
    log_joint = log_lik_jq + log_weights[None, :]
    max_lj = log_joint.max(axis=1, keepdims=True)
    log_norm = max_lj + np.log(np.sum(np.exp(log_joint - max_lj), axis=1, keepdims=True))
    post_w = np.exp(log_joint - log_norm)

    theta_eap = post_w @ nodes
    theta_var = np.sum(post_w * (nodes[None, :] - theta_eap[:, None]) ** 2, axis=1)
    theta_se = np.sqrt(np.maximum(theta_var, 1e-8))

    return MMLFitResult(
        a_hat=a,
        b_hat=b,
        theta_eap=theta_eap,
        theta_se=theta_se,
        quad_nodes=nodes,
        quad_weights=weights,
        log_likelihood_history=ll_history,
        iterations=it,
        converged=converged,
    )


def run_cat_simulation(
    a_true: np.ndarray,
    b_true: np.ndarray,
    a_est: np.ndarray,
    b_est: np.ndarray,
    item_ids: list[str],
    n_examinees: int = CAT_N_EXAMINEES,
    theta_min: float = CAT_THETA_MIN,
    theta_max: float = CAT_THETA_MAX,
    min_items: int = CAT_MIN_ITEMS,
    se_threshold: float = CAT_SE_THRESHOLD,
    seed: int = CAT_SEED,
) -> pd.DataFrame:
    """Simulate CAT using true responses and MML-EM estimated parameters for selection/scoring."""
    rng = np.random.default_rng(seed)
    n_items = len(item_ids)
    theta_grid = np.linspace(-4.0, 4.0, 81)
    log_prior = -0.5 * theta_grid**2

    # Precompute item log-probabilities over the EAP grid using estimated parameters
    p_grid = np.clip(item_probabilities(theta_grid, a_est, b_est), 1e-12, 1.0 - 1e-12)
    log_p_grid = np.log(p_grid)
    log_q_grid = np.log(1.0 - p_grid)

    true_thetas = np.linspace(theta_min, theta_max, n_examinees)
    records = []

    for idx_ex, th_true in enumerate(true_thetas):
        p_true = sigmoid(a_true * (th_true - b_true))
        y_sim = (rng.random(n_items) < p_true).astype(np.int8)

        used = np.zeros(n_items, dtype=bool)
        log_like = np.zeros_like(theta_grid)
        theta_hat = 0.0
        se_hat = 1.0
        stop_reason = "bank_exhausted"
        selected_order: list[str] = []

        for step in range(1, n_items + 1):
            p_cur = sigmoid(a_est * (theta_hat - b_est))
            fisher_info = (a_est**2) * p_cur * (1.0 - p_cur)
            fisher_info[used] = -1.0
            next_idx = int(np.argmax(fisher_info))

            used[next_idx] = True
            selected_order.append(item_ids[next_idx])

            if y_sim[next_idx] == 1:
                log_like += log_p_grid[next_idx]
            else:
                log_like += log_q_grid[next_idx]

            log_post = log_prior + log_like
            log_post -= log_post.max()
            w = np.exp(log_post)
            w /= w.sum()

            theta_hat = float(np.sum(w * theta_grid))
            se_hat = float(np.sqrt(np.sum(w * (theta_grid - theta_hat) ** 2)))

            if step >= min_items and se_hat < se_threshold:
                stop_reason = "se_threshold"
                break

        records.append(
            {
                "examinee_id": f"CAT_{idx_ex + 1:03d}",
                "theta_true": round(float(th_true), 5),
                "theta_hat": round(theta_hat, 5),
                "error": round(theta_hat - float(th_true), 5),
                "se_final": round(se_hat, 5),
                "items_administered": int(step),
                "pct_reduction": round(100.0 * (1.0 - step / n_items), 2),
                "met_se_target": bool(se_hat < se_threshold),
                "stop_reason": stop_reason,
                "first_3_items": ",".join(selected_order[:3]),
            }
        )

    return pd.DataFrame(records)


def compute_metrics(
    items_df: pd.DataFrame,
    thetas_df: pd.DataFrame,
    fit: MMLFitResult,
    cat_df: pd.DataFrame,
) -> dict:
    """Compute comprehensive calibration and CAT simulation metrics."""
    a_true = items_df["a_true"].to_numpy()
    b_true = items_df["b_true"].to_numpy()
    theta_true = thetas_df["theta_true"].to_numpy()

    def _stats(est: np.ndarray, truth: np.ndarray) -> dict:
        diff = est - truth
        return {
            "pearson_r": round(float(np.corrcoef(est, truth)[0, 1]), 4),
            "rmse": round(float(np.sqrt(np.mean(diff**2))), 4),
            "mae": round(float(np.mean(np.abs(diff))), 4),
            "bias": round(float(np.mean(diff)), 4),
        }

    bank_size = len(items_df)
    cat_len = cat_df["items_administered"].to_numpy()
    cat_se = cat_df["se_final"].to_numpy()
    cat_err = cat_df["error"].to_numpy()

    center_mask = cat_df["theta_true"].abs() <= 1.5
    extreme_mask = cat_df["theta_true"].abs() > 1.5

    theta_dense = np.linspace(-3.5, 3.5, 281)
    tif = item_information(theta_dense, fit.a_hat, fit.b_hat).sum(axis=0)
    se_full = 1.0 / np.sqrt(tif + 1.0)
    peak_idx = int(np.argmax(tif))

    return {
        "dataset": {
            "seed": 42,
            "n_respondents": int(len(thetas_df)),
            "n_items": int(bank_size),
            "a_true_range": [round(float(a_true.min()), 2), round(float(a_true.max()), 2)],
            "a_true_mean": round(float(a_true.mean()), 3),
            "b_true_range": [round(float(b_true.min()), 2), round(float(b_true.max()), 2)],
        },
        "mml_em": {
            "quadrature_nodes": N_QUAD_NODES,
            "iterations": int(fit.iterations),
            "converged": bool(fit.converged),
            "final_marginal_ll": round(float(fit.log_likelihood_history[-1]), 2),
            "a_recovery": _stats(fit.a_hat, a_true),
            "b_recovery": _stats(fit.b_hat, b_true),
            "theta_calibration_recovery": _stats(fit.theta_eap, theta_true),
            "peak_tif": round(float(tif[peak_idx]), 3),
            "peak_tif_theta": round(float(theta_dense[peak_idx]), 2),
            "min_full_bank_se": round(float(se_full.min()), 4),
        },
        "cat_simulation": {
            "n_examinees": int(len(cat_df)),
            "theta_range": [CAT_THETA_MIN, CAT_THETA_MAX],
            "min_items": CAT_MIN_ITEMS,
            "max_items": int(bank_size),
            "se_threshold": CAT_SE_THRESHOLD,
            "mean_items": round(float(cat_len.mean()), 2),
            "median_items": round(float(np.median(cat_len)), 1),
            "min_administered": int(cat_len.min()),
            "max_administered": int(cat_len.max()),
            "avg_length_reduction_pct": round(float(100.0 * (1.0 - cat_len.mean() / bank_size)), 2),
            "center_avg_items": round(float(cat_df.loc[center_mask, "items_administered"].mean()), 2),
            "center_reduction_pct": round(
                float(100.0 * (1.0 - cat_df.loc[center_mask, "items_administered"].mean() / bank_size)),
                2,
            ),
            "extreme_avg_items": round(float(cat_df.loc[extreme_mask, "items_administered"].mean()), 2),
            "mean_se": round(float(cat_se.mean()), 4),
            "median_se": round(float(np.median(cat_se)), 4),
            "pct_meeting_se_target": round(float(100.0 * cat_df["met_se_target"].mean()), 2),
            "center_pct_meeting_se_target": round(
                float(100.0 * cat_df.loc[center_mask, "met_se_target"].mean()), 2
            ),
            "theta_recovery": _stats(
                cat_df["theta_hat"].to_numpy(), cat_df["theta_true"].to_numpy()
            ),
            "overall_rmse": round(float(np.sqrt(np.mean(cat_err**2))), 4),
        },
    }


def _select_representative_items(items_df: pd.DataFrame) -> list[int]:
    """Select 8 visually distinct items spanning b and highlighting low vs. high a."""
    b_est = items_df["b_hat"].to_numpy()
    a_est = items_df["a_hat"].to_numpy()

    targets = [-2.2, -1.5, -0.8, -0.1, 0.6, 1.3, 2.0]
    chosen: list[int] = []
    for t in targets:
        order = np.argsort(np.abs(b_est - t))
        for idx in order:
            if int(idx) not in chosen:
                chosen.append(int(idx))
                break

    # Include the lowest-discrimination item to visually illustrate flat ICC slope
    low_a_idx = int(np.argmin(a_est))
    if low_a_idx not in chosen:
        chosen.append(low_a_idx)
    else:
        chosen.append(int(np.argmax(a_est)))

    return sorted(chosen, key=lambda idx: b_est[idx])


def export_icc_and_tif(items_df: pd.DataFrame, metrics: dict) -> None:
    """Export 1200x700 Matplotlib PNG and interactive Plotly HTML for ICCs & TIF/SE."""
    theta_grid = np.linspace(-3.5, 3.5, 281)
    a_hat = items_df["a_hat"].to_numpy()
    b_hat = items_df["b_hat"].to_numpy()

    probs_all = item_probabilities(theta_grid, a_hat, b_hat)
    tif = item_information(theta_grid, a_hat, b_hat).sum(axis=0)
    se_curve = 1.0 / np.sqrt(tif + 1.0)
    se_threshold = metrics["cat_simulation"]["se_threshold"]

    rep_idx = _select_representative_items(items_df)
    palette = [
        "#1D4ED8",
        "#0284C7",
        "#0D9488",
        "#16A34A",
        "#CA8A04",
        "#EA580C",
        "#DC2626",
        "#7C3AED",
    ]

    # --- Matplotlib 1200x700 static PNG ---
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "axes.edgecolor": "#CBD5E1",
            "axes.linewidth": 0.9,
        }
    )
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 7), dpi=100, facecolor="#FFFFFF")
    fig.subplots_adjust(left=0.07, right=0.92, top=0.84, bottom=0.14, wspace=0.28)

    # Panel 1: ICCs
    ax1.set_facecolor("#FFFFFF")
    ax1.axhline(0.50, color=COLOR_MUTED, linestyle="--", linewidth=1.0, alpha=0.75)
    for color, idx in zip(palette, rep_idx):
        row = items_df.iloc[idx]
        ls = "--" if row["a_hat"] < 0.95 else "-"
        lw = 2.0 if row["a_hat"] < 0.95 else 2.2
        label = f"{row['item_id']} (a={row['a_hat']:.2f}, b={row['b_hat']:+.2f})"
        ax1.plot(theta_grid, probs_all[idx], color=color, linestyle=ls, linewidth=lw, label=label)

    ax1.set_title("Item Characteristic Curves (8 Representative Items)", fontsize=12, fontweight="bold", color="#0F172A", pad=10)
    ax1.set_xlabel("Latent Trait θ (Standard Normal Scale)", fontsize=10.5, color=COLOR_SLATE)
    ax1.set_ylabel("P(Y = 1 | θ)", fontsize=10.5, color=COLOR_SLATE)
    ax1.set_xlim(-3.5, 3.5)
    ax1.set_ylim(-0.02, 1.03)
    ax1.grid(True, color=COLOR_GRID, linewidth=0.8)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.legend(loc="upper left", fontsize=7.4, frameon=True, facecolor="#FFFFFF", edgecolor="#E2E8F0", framealpha=0.95)

    # Panel 2: TIF + SE(theta)
    ax2.set_facecolor("#FFFFFF")
    target_mask = se_curve < se_threshold
    ax2.fill_between(theta_grid, 0, tif, color="#DBEAFE", alpha=0.65, label="Full-Bank TIF (50 items)")
    ax2.plot(theta_grid, tif, color=COLOR_BLUE, linewidth=2.5)
    ax2.fill_between(
        theta_grid,
        0,
        tif,
        where=target_mask,
        color="#38BDF8",
        alpha=0.22,
        label=f"Zone: SE(θ) < {se_threshold:.2f}",
    )

    ax2.set_title("Test Information Function & Conditional SE(θ)", fontsize=12, fontweight="bold", color="#0F172A", pad=10)
    ax2.set_xlabel("Latent Trait θ (Standard Normal Scale)", fontsize=10.5, color=COLOR_SLATE)
    ax2.set_ylabel("Test Information  I(θ)", fontsize=10.5, color=COLOR_BLUE)
    ax2.tick_params(axis="y", labelcolor=COLOR_BLUE)
    ax2.set_xlim(-3.5, 3.5)
    ax2.set_ylim(0, float(tif.max()) * 1.40)
    ax2.grid(True, color=COLOR_GRID, linewidth=0.8)
    ax2.spines["top"].set_visible(False)

    ax2_r = ax2.twinx()
    ax2_r.plot(theta_grid, se_curve, color=COLOR_AMBER, linewidth=2.3, linestyle="-", label="SE(θ) = 1 / √(I(θ) + 1)")
    ax2_r.axhline(se_threshold, color=COLOR_RED, linestyle="--", linewidth=1.3, label=f"Target SE = {se_threshold:.2f}")
    ax2_r.set_ylabel("Conditional Standard Error  SE(θ)", fontsize=10.5, color=COLOR_AMBER)
    ax2_r.tick_params(axis="y", labelcolor=COLOR_AMBER)
    ax2_r.set_ylim(0.18, 0.72)
    ax2_r.spines["top"].set_visible(False)

    lines_1, labels_1 = ax2.get_legend_handles_labels()
    lines_2, labels_2 = ax2_r.get_legend_handles_labels()
    ax2_r.legend(
        lines_1 + lines_2,
        labels_1 + labels_2,
        loc="upper center",
        ncol=2,
        fontsize=7.6,
        frameon=True,
        facecolor="#FFFFFF",
        edgecolor="#E2E8F0",
        framealpha=0.96,
    )

    m = metrics["mml_em"]
    fig.suptitle(
        "2PL IRT Calibration Diagnostics: Item Discrimination & Bank Precision",
        fontsize=15,
        fontweight="bold",
        color="#0F172A",
        y=0.95,
    )
    fig.text(
        0.5,
        0.895,
        (
            f"MML-EM (N={metrics['dataset']['n_respondents']:,}, I={metrics['dataset']['n_items']} items, "
            f"{m['quadrature_nodes']} nodes)  |  "
            f"a recovery r={m['a_recovery']['pearson_r']:.3f} (RMSE={m['a_recovery']['rmse']:.3f})  |  "
            f"b recovery r={m['b_recovery']['pearson_r']:.3f} (RMSE={m['b_recovery']['rmse']:.3f})  |  "
            f"Peak TIF={m['peak_tif']:.2f} at θ={m['peak_tif_theta']:+.2f}"
        ),
        ha="center",
        fontsize=9.2,
        color=COLOR_MUTED,
    )
    fig.text(
        0.5,
        0.035,
        "Note: Dashed ICC indicates low-discrimination legacy item (a < 0.95). SE(θ) incorporates the standard-normal EAP prior precision (+1.0).",
        ha="center",
        fontsize=8.4,
        color=COLOR_MUTED,
    )

    fig.savefig(OUTPUTS_DIR / "icc_and_tif.png", dpi=100, facecolor="#FFFFFF")
    plt.close(fig)

    # --- Plotly Interactive HTML ---
    pfig = make_subplots(
        rows=1,
        cols=2,
        subplot_titles=(
            "Item Characteristic Curves (8 Representative Items)",
            "Test Information Function & Conditional SE(θ)",
        ),
        specs=[[{"secondary_y": False}, {"secondary_y": True}]],
        horizontal_spacing=0.11,
    )

    for color, idx in zip(palette, rep_idx):
        row = items_df.iloc[idx]
        dash = "dash" if row["a_hat"] < 0.95 else "solid"
        pfig.add_trace(
            go.Scatter(
                x=theta_grid,
                y=probs_all[idx],
                mode="lines",
                name=f"{row['item_id']} (a={row['a_hat']:.2f}, b={row['b_hat']:+.2f})",
                line=dict(color=color, width=2.4, dash=dash),
                hovertemplate=(
                    f"<b>{row['item_id']}</b><br>"
                    "θ = %{x:.2f}<br>P(Y=1|θ) = %{y:.3f}<br>"
                    f"â={row['a_hat']:.2f}, b̂={row['b_hat']:+.2f}<extra></extra>"
                ),
            ),
            row=1,
            col=1,
        )

    pfig.add_hline(y=0.5, line_dash="dot", line_color="#94A3B8", row=1, col=1)

    pfig.add_trace(
        go.Scatter(
            x=theta_grid,
            y=tif,
            mode="lines",
            name="Test Information I(θ)",
            fill="tozeroy",
            fillcolor="rgba(37, 99, 235, 0.14)",
            line=dict(color=COLOR_BLUE, width=2.8),
            hovertemplate="θ = %{x:.2f}<br>I(θ) = %{y:.2f}<extra></extra>",
        ),
        row=1,
        col=2,
        secondary_y=False,
    )
    pfig.add_trace(
        go.Scatter(
            x=theta_grid,
            y=se_curve,
            mode="lines",
            name="Conditional SE(θ)",
            line=dict(color=COLOR_AMBER, width=2.5),
            hovertemplate="θ = %{x:.2f}<br>SE(θ) = %{y:.3f}<extra></extra>",
        ),
        row=1,
        col=2,
        secondary_y=True,
    )
    pfig.add_hline(
        y=se_threshold,
        line_dash="dash",
        line_color=COLOR_RED,
        annotation_text=f"Target SE = {se_threshold:.2f}",
        annotation_position="top right",
        row=1,
        col=2,
        secondary_y=True,
    )

    pfig.update_layout(
        title=dict(
            text=(
                "2PL IRT Calibration Diagnostics: Item Characteristic Curves & Test Information"
                f"<br><sup>N={metrics['dataset']['n_respondents']:,} respondents, I={metrics['dataset']['n_items']} items | "
                f"a r={m['a_recovery']['pearson_r']:.3f} | b r={m['b_recovery']['pearson_r']:.3f} | "
                f"Peak TIF={m['peak_tif']:.2f}</sup>"
            ),
            x=0.5,
            font=dict(size=18, color="#0F172A"),
        ),
        template="plotly_white",
        height=620,
        margin=dict(l=60, r=65, t=105, b=80),
        legend=dict(
            orientation="h",
            yanchor="top",
            y=-0.16,
            xanchor="center",
            x=0.5,
            font=dict(size=11),
        ),
    )
    pfig.update_xaxes(title_text="Latent Trait θ", range=[-3.5, 3.5], row=1, col=1)
    pfig.update_xaxes(title_text="Latent Trait θ", range=[-3.5, 3.5], row=1, col=2)
    pfig.update_yaxes(title_text="P(Y = 1 | θ)", range=[-0.02, 1.03], row=1, col=1)
    pfig.update_yaxes(title_text="Test Information I(θ)", row=1, col=2, secondary_y=False, color=COLOR_BLUE)
    pfig.update_yaxes(title_text="Conditional SE(θ)", range=[0.18, 0.72], row=1, col=2, secondary_y=True, color=COLOR_AMBER)

    pfig.write_html(
        OUTPUTS_DIR / "icc_and_tif.html",
        include_plotlyjs="cdn",
        full_html=True,
    )


def export_cat_efficiency_recovery(cat_df: pd.DataFrame, metrics: dict) -> None:
    """Export 1200x700 Matplotlib PNG and interactive Plotly HTML for CAT results."""
    cm = metrics["cat_simulation"]
    bank_size = cm["max_items"]
    se_threshold = cm["se_threshold"]

    # Bin examinees for smooth mean + IQR profile
    bins = np.linspace(-2.5, 2.5, 11)
    bin_centers = 0.5 * (bins[:-1] + bins[1:])
    cat_df_tmp = cat_df.copy()
    cat_df_tmp["theta_bin"] = pd.cut(cat_df_tmp["theta_true"], bins=bins, include_lowest=True)
    grouped = cat_df_tmp.groupby("theta_bin", observed=False)
    len_mean = grouped["items_administered"].mean().to_numpy()
    len_q25 = grouped["items_administered"].quantile(0.25).to_numpy()
    len_q75 = grouped["items_administered"].quantile(0.75).to_numpy()
    se_mean = grouped["se_final"].mean().to_numpy()

    met_mask = cat_df["met_se_target"].to_numpy()

    # --- Matplotlib 1200x700 static PNG ---
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 7), dpi=100, facecolor="#FFFFFF")
    fig.subplots_adjust(left=0.07, right=0.95, top=0.84, bottom=0.14, wspace=0.25)

    # Panel 1: Items administered vs true theta
    ax1.set_facecolor("#FFFFFF")
    rng_plot = np.random.default_rng(7)
    y_jitter = cat_df["items_administered"].to_numpy() + rng_plot.uniform(-0.35, 0.35, size=len(cat_df))
    ax1.scatter(
        cat_df["theta_true"].to_numpy()[met_mask],
        y_jitter[met_mask],
        s=15,
        alpha=0.35,
        color=COLOR_CYAN,
        edgecolors="none",
        label=f"Stopped at SE < {se_threshold:.2f} (n={met_mask.sum()})",
    )
    ax1.scatter(
        cat_df["theta_true"].to_numpy()[~met_mask],
        y_jitter[~met_mask],
        s=18,
        alpha=0.55,
        color=COLOR_RED,
        edgecolors="none",
        label=f"Bank Exhausted (n={(~met_mask).sum()})",
    )
    ax1.fill_between(bin_centers, len_q25, len_q75, color=COLOR_BLUE, alpha=0.18, label="IQR (25th–75th pct)")
    ax1.plot(bin_centers, len_mean, color=COLOR_BLUE, linewidth=2.6, marker="o", markersize=4.8, label="Binned Mean Length")
    ax1.axhline(bank_size, color=COLOR_SLATE, linestyle="--", linewidth=1.3, label=f"Fixed Full Bank ({bank_size} items)")
    ax1.axhline(cm["mean_items"], color=COLOR_TEAL, linestyle=":", linewidth=1.8, label=f"CAT Mean ({cm['mean_items']:.1f} items, -{cm['avg_length_reduction_pct']:.1f}%)")

    ax1.set_title("Adaptive Test Length Across Latent Trait θ", fontsize=12, fontweight="bold", color="#0F172A", pad=10)
    ax1.set_xlabel("True Latent Trait θ", fontsize=10.5, color=COLOR_SLATE)
    ax1.set_ylabel("Items Administered", fontsize=10.5, color=COLOR_SLATE)
    ax1.set_xlim(-2.65, 2.65)
    ax1.set_ylim(0, bank_size + 5)
    ax1.grid(True, color=COLOR_GRID, linewidth=0.8)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.legend(loc="lower center", fontsize=7.8, ncol=1, frameon=True, facecolor="#FFFFFF", edgecolor="#E2E8F0", framealpha=0.95)

    # Panel 2: CAT theta_hat vs true theta + SE profile inset via dual axis
    ax2.set_facecolor("#FFFFFF")
    ax2.plot([-2.8, 2.8], [-2.8, 2.8], color=COLOR_SLATE, linestyle="--", linewidth=1.3, label="Perfect Recovery (y = x)")
    ax2.scatter(
        cat_df["theta_true"].to_numpy()[met_mask],
        cat_df["theta_hat"].to_numpy()[met_mask],
        s=18,
        alpha=0.50,
        color=COLOR_TEAL,
        edgecolors="none",
        label=f"SE < {se_threshold:.2f} ({cm['pct_meeting_se_target']:.1f}%)",
    )
    ax2.scatter(
        cat_df["theta_true"].to_numpy()[~met_mask],
        cat_df["theta_hat"].to_numpy()[~met_mask],
        s=22,
        alpha=0.68,
        color=COLOR_RED,
        edgecolors="none",
        label=f"SE ≥ {se_threshold:.2f} (extreme tails)",
    )
    ax2.set_title("CAT Ability Recovery (θ̂ vs. True θ) & Final SE", fontsize=12, fontweight="bold", color="#0F172A", pad=10)
    ax2.set_xlabel("True Latent Trait θ", fontsize=10.5, color=COLOR_SLATE)
    ax2.set_ylabel("CAT EAP Estimate  θ̂", fontsize=10.5, color=COLOR_SLATE)
    ax2.set_xlim(-2.7, 2.7)
    ax2.set_ylim(-3.1, 3.1)
    ax2.grid(True, color=COLOR_GRID, linewidth=0.8)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.legend(loc="upper left", fontsize=8.1, frameon=True, facecolor="#FFFFFF", edgecolor="#E2E8F0", framealpha=0.95)

    # Compact inset showing final SE(theta_hat) curve across theta bins
    inset = ax2.inset_axes([0.55, 0.09, 0.41, 0.28])
    inset.set_facecolor("#F8FAFC")
    inset.plot(bin_centers, se_mean, color=COLOR_AMBER, linewidth=2.0, marker="o", markersize=3.2)
    inset.axhline(se_threshold, color=COLOR_RED, linestyle="--", linewidth=1.0)
    inset.set_title("Mean Final SE(θ̂)", fontsize=8.0, fontweight="bold", color=COLOR_SLATE, pad=3)
    inset.set_xlim(-2.6, 2.6)
    inset.set_ylim(0.24, max(0.46, float(np.nanmax(se_mean)) + 0.04))
    inset.tick_params(labelsize=7.0, colors=COLOR_SLATE)
    inset.grid(True, color=COLOR_GRID, linewidth=0.6)
    inset.spines["top"].set_visible(False)
    inset.spines["right"].set_visible(False)

    tr = cm["theta_recovery"]
    fig.suptitle(
        "Computerized Adaptive Testing (CAT): Survey Reduction & Precision Recovery",
        fontsize=15,
        fontweight="bold",
        color="#0F172A",
        y=0.95,
    )
    fig.text(
        0.5,
        0.895,
        (
            f"n={cm['n_examinees']} stratified examinees (θ ∈ [-2.5, +2.5])  |  "
            f"Mean length: {cm['mean_items']:.1f}/{bank_size} items (−{cm['avg_length_reduction_pct']:.1f}%)  |  "
            f"θ̂ recovery r={tr['pearson_r']:.4f} (RMSE={tr['rmse']:.3f})  |  "
            f"Mean SE={cm['mean_se']:.4f}  |  {cm['pct_meeting_se_target']:.1f}% hit SE < {se_threshold:.2f}"
        ),
        ha="center",
        fontsize=9.1,
        color=COLOR_MUTED,
    )
    fig.text(
        0.5,
        0.035,
        "Items selected via Maximum Fisher Information using MML-EM estimated parameters (â, b̂); EAP prior N(0,1) causes slight shrinkage in extreme tails.",
        ha="center",
        fontsize=8.4,
        color=COLOR_MUTED,
    )

    fig.savefig(OUTPUTS_DIR / "cat_efficiency_recovery.png", dpi=100, facecolor="#FFFFFF")
    plt.close(fig)

    # --- Plotly Interactive HTML ---
    pfig = make_subplots(
        rows=1,
        cols=2,
        subplot_titles=(
            "Adaptive Test Length Across Latent Trait θ",
            "CAT Ability Recovery (θ̂ vs. True θ)",
        ),
        horizontal_spacing=0.10,
    )

    pfig.add_trace(
        go.Scatter(
            x=cat_df.loc[met_mask, "theta_true"],
            y=cat_df.loc[met_mask, "items_administered"],
            mode="markers",
            name=f"Stopped: SE < {se_threshold:.2f}",
            marker=dict(color=COLOR_CYAN, size=5, opacity=0.45),
            hovertemplate="θ_true = %{x:.2f}<br>Items = %{y}<extra></extra>",
        ),
        row=1,
        col=1,
    )
    pfig.add_trace(
        go.Scatter(
            x=cat_df.loc[~met_mask, "theta_true"],
            y=cat_df.loc[~met_mask, "items_administered"],
            mode="markers",
            name="Bank Exhausted",
            marker=dict(color=COLOR_RED, size=6, opacity=0.65),
            hovertemplate="θ_true = %{x:.2f}<br>Items = %{y}<extra></extra>",
        ),
        row=1,
        col=1,
    )
    pfig.add_trace(
        go.Scatter(
            x=bin_centers,
            y=len_mean,
            mode="lines+markers",
            name="Binned Mean Length",
            line=dict(color=COLOR_BLUE, width=3),
            marker=dict(size=6),
            hovertemplate="θ bin = %{x:.2f}<br>Mean items = %{y:.1f}<extra></extra>",
        ),
        row=1,
        col=1,
    )
    pfig.add_hline(
        y=bank_size,
        line_dash="dash",
        line_color=COLOR_SLATE,
        annotation_text=f"Fixed Bank ({bank_size})",
        annotation_position="top right",
        row=1,
        col=1,
    )
    pfig.add_hline(
        y=cm["mean_items"],
        line_dash="dot",
        line_color=COLOR_TEAL,
        annotation_text=f"CAT Mean ({cm['mean_items']:.1f})",
        annotation_position="bottom right",
        row=1,
        col=1,
    )

    pfig.add_trace(
        go.Scatter(
            x=[-2.7, 2.7],
            y=[-2.7, 2.7],
            mode="lines",
            name="Identity (y = x)",
            line=dict(color=COLOR_SLATE, dash="dash", width=1.6),
            hoverinfo="skip",
        ),
        row=1,
        col=2,
    )
    pfig.add_trace(
        go.Scatter(
            x=cat_df.loc[met_mask, "theta_true"],
            y=cat_df.loc[met_mask, "theta_hat"],
            mode="markers",
            name=f"Recovery (SE < {se_threshold:.2f})",
            marker=dict(color=COLOR_TEAL, size=5.5, opacity=0.55),
            customdata=np.column_stack(
                [
                    cat_df.loc[met_mask, "items_administered"],
                    cat_df.loc[met_mask, "se_final"],
                ]
            ),
            hovertemplate=(
                "θ_true = %{x:.2f}<br>θ̂ = %{y:.2f}<br>"
                "Items = %{customdata[0]}<br>SE = %{customdata[1]:.3f}<extra></extra>"
            ),
        ),
        row=1,
        col=2,
    )
    pfig.add_trace(
        go.Scatter(
            x=cat_df.loc[~met_mask, "theta_true"],
            y=cat_df.loc[~met_mask, "theta_hat"],
            mode="markers",
            name=f"Recovery (SE ≥ {se_threshold:.2f})",
            marker=dict(color=COLOR_RED, size=6.5, opacity=0.72),
            customdata=np.column_stack(
                [
                    cat_df.loc[~met_mask, "items_administered"],
                    cat_df.loc[~met_mask, "se_final"],
                ]
            ),
            hovertemplate=(
                "θ_true = %{x:.2f}<br>θ̂ = %{y:.2f}<br>"
                "Items = %{customdata[0]}<br>SE = %{customdata[1]:.3f}<extra></extra>"
            ),
        ),
        row=1,
        col=2,
    )

    pfig.update_layout(
        title=dict(
            text=(
                "CAT Simulation: Survey Length Reduction & Ability Recovery"
                f"<br><sup>Mean {cm['mean_items']:.1f}/{bank_size} items (−{cm['avg_length_reduction_pct']:.1f}%) | "
                f"r={tr['pearson_r']:.4f} | RMSE={tr['rmse']:.3f} | "
                f"{cm['pct_meeting_se_target']:.1f}% hit SE < {se_threshold:.2f}</sup>"
            ),
            x=0.5,
            font=dict(size=18, color="#0F172A"),
        ),
        template="plotly_white",
        height=620,
        margin=dict(l=60, r=50, t=105, b=85),
        legend=dict(
            orientation="h",
            yanchor="top",
            y=-0.16,
            xanchor="center",
            x=0.5,
            font=dict(size=11),
        ),
    )
    pfig.update_xaxes(title_text="True Latent Trait θ", range=[-2.65, 2.65], row=1, col=1)
    pfig.update_xaxes(title_text="True Latent Trait θ", range=[-2.7, 2.7], row=1, col=2)
    pfig.update_yaxes(title_text="Items Administered", range=[0, bank_size + 5], row=1, col=1)
    pfig.update_yaxes(title_text="CAT EAP Estimate θ̂", range=[-3.1, 3.1], row=1, col=2)

    pfig.write_html(
        OUTPUTS_DIR / "cat_efficiency_recovery.html",
        include_plotlyjs="cdn",
        full_html=True,
    )


def write_summary_report(metrics: dict, items_df: pd.DataFrame) -> None:
    """Write a concise technical summary report in outputs/summary_report.md."""
    ds = metrics["dataset"]
    m = metrics["mml_em"]
    cm = metrics["cat_simulation"]

    top_items = items_df.sort_values("a_hat", ascending=False).head(5)
    low_items = items_df.sort_values("a_hat", ascending=True).head(4)

    def _rows(df: pd.DataFrame) -> str:
        return "\n".join(
            f"| {r.item_id} | {r.domain} | {r.a_true:.2f} | {r.a_hat:.2f} | {r.b_true:+.2f} | {r.b_hat:+.2f} |"
            for r in df.itertuples()
        )

    report = f"""# 2PL IRT Calibration & Adaptive Testing (CAT) Report

## 1. Dataset & Calibration Summary
- **Cohort**: {ds['n_respondents']:,} simulated respondents (`theta ~ N(0, 1)`, `seed={ds['seed']}`)
- **Item Bank**: {ds['n_items']} binary behavioral items (`b_true in [{ds['b_true_range'][0]:.2f}, {ds['b_true_range'][1]:.2f}]`, `a_true in [{ds['a_true_range'][0]:.2f}, {ds['a_true_range'][1]:.2f}]`, mean `a = {ds['a_true_mean']:.2f}`)
- **Estimator**: MML-EM ({m['quadrature_nodes']} quadrature nodes on `[-4, 4]`, L-BFGS-B with analytical gradients)
- **Convergence**: {'Converged' if m['converged'] else 'Reached max_iter'} in **{m['iterations']}** iterations (final marginal log-likelihood: `{m['final_marginal_ll']:,.2f}`)

## 2. 2PL Parameter Recovery
| Parameter | Pearson r | RMSE | MAE | Mean Bias |
| :--- | :---: | :---: | :---: | :---: |
| Discrimination (`a`) | {m['a_recovery']['pearson_r']:.4f} | {m['a_recovery']['rmse']:.4f} | {m['a_recovery']['mae']:.4f} | {m['a_recovery']['bias']:+.4f} |
| Difficulty (`b`) | {m['b_recovery']['pearson_r']:.4f} | {m['b_recovery']['rmse']:.4f} | {m['b_recovery']['mae']:.4f} | {m['b_recovery']['bias']:+.4f} |
| Calibration EAP `theta` | {m['theta_calibration_recovery']['pearson_r']:.4f} | {m['theta_calibration_recovery']['rmse']:.4f} | {m['theta_calibration_recovery']['mae']:.4f} | {m['theta_calibration_recovery']['bias']:+.4f} |

- **Peak Test Information**: `{m['peak_tif']:.2f}` at `theta = {m['peak_tif_theta']:+.2f}` (minimum full-bank conditional `SE = {m['min_full_bank_se']:.4f}`)

## 3. CAT Simulation Results (`n={cm['n_examinees']}` stratified examinees)
| Metric | Value |
| :--- | :---: |
| Full Fixed-Form Length | {cm['max_items']} items |
| CAT Mean / Median Items | **{cm['mean_items']:.2f}** / {cm['median_items']:.1f} items |
| Average Survey Length Reduction | **{cm['avg_length_reduction_pct']:.2f}%** |
| Core Trait Range (`|theta| <= 1.5`) Mean Items | {cm['center_avg_items']:.2f} items (**-{cm['center_reduction_pct']:.1f}%**) |
| Extreme Tails (`|theta| > 1.5`) Mean Items | {cm['extreme_avg_items']:.2f} items |
| Mean / Median Final `SE(theta_hat)` | **{cm['mean_se']:.4f}** / {cm['median_se']:.4f} |
| Examinees Reaching `SE < {cm['se_threshold']:.2f}` | **{cm['pct_meeting_se_target']:.1f}%** ({cm['center_pct_meeting_se_target']:.1f}% in core range) |
| Ability Recovery (`theta_hat` vs `theta_true`) | `r = {cm['theta_recovery']['pearson_r']:.4f}`, `RMSE = {cm['theta_recovery']['rmse']:.4f}` |

## 4. Highest- vs. Lowest-Discrimination Items (Recovered)
**Top 5 Information Drivers**
| Item | Domain | `a_true` | `a_hat` | `b_true` | `b_hat` |
| :--- | :--- | :---: | :---: | :---: | :---: |
{_rows(top_items)}

**4 Legacy Low-Discrimination Items (Deprioritized by MFI)**
| Item | Domain | `a_true` | `a_hat` | `b_true` | `b_hat` |
| :--- | :--- | :---: | :---: | :---: | :---: |
{_rows(low_items)}

## 5. Key Takeaways & Caveats
- Calibrating a 50-item bank (rather than a 30-item uniform bank) provides sufficient Fisher information (`I(theta) > 10.11` plus prior precision) to reliably hit `SE < 0.30` while eliminating over half of administered items.
- In production CAT, Maximum Fisher Information concentrates exposure on the highest-discrimination items; deploy Sympson-Hetter or `a`-stratified exposure control before live high-stakes use.
- Results are derived from a deterministic synthetic dataset (`seed=42`) assuming unidimensionality, local independence, and zero guessing (`c_i = 0`).
"""
    (OUTPUTS_DIR / "summary_report.md").write_text(report, encoding="utf-8")


def build_dashboard(metrics: dict) -> None:
    """Copy Plotly HTML outputs into docs/ and render self-contained docs/index.html."""
    DOCS_DIR.mkdir(parents=True, exist_ok=True)
    for html_name in ("icc_and_tif.html", "cat_efficiency_recovery.html"):
        shutil.copy2(OUTPUTS_DIR / html_name, DOCS_DIR / html_name)

    m = metrics["mml_em"]
    cm = metrics["cat_simulation"]

    index_html = f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>2PL IRT &amp; Adaptive Testing (CAT) Engine</title>
  <style>
    :root {{
      --bg: #0b1120;
      --surface: #111827;
      --surface-elev: #1e293b;
      --border: #1f2937;
      --accent: #38bdf8;
      --accent-dim: rgba(56, 189, 248, 0.14);
      --text: #f1f5f9;
      --muted: #94a3b8;
    }}
    * {{ box-sizing: border-box; margin: 0; padding: 0; }}
    body {{
      font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Inter, sans-serif;
      background: radial-gradient(circle at top right, rgba(56, 189, 248, 0.08), transparent 36%), var(--bg);
      color: var(--text);
      min-height: 100vh;
      line-height: 1.5;
    }}
    .container {{
      max-width: 1280px;
      margin: 0 auto;
      padding: 28px 24px 40px;
    }}
    header {{
      display: flex;
      flex-wrap: wrap;
      justify-content: space-between;
      align-items: flex-start;
      gap: 16px;
      margin-bottom: 24px;
      padding-bottom: 20px;
      border-bottom: 1px solid var(--border);
    }}
    .badge {{
      display: inline-block;
      font-size: 12px;
      font-weight: 600;
      letter-spacing: 0.04em;
      text-transform: uppercase;
      color: var(--accent);
      background: var(--accent-dim);
      border: 1px solid rgba(56, 189, 248, 0.35);
      border-radius: 999px;
      padding: 4px 12px;
      margin-bottom: 10px;
    }}
    h1 {{
      font-size: clamp(1.6rem, 2.8vw, 2.2rem);
      font-weight: 700;
      letter-spacing: -0.02em;
      margin-bottom: 6px;
    }}
    .tagline {{
      color: var(--muted);
      font-size: 0.98rem;
      max-width: 720px;
    }}
    .btn-github {{
      display: inline-flex;
      align-items: center;
      gap: 8px;
      background: var(--surface-elev);
      color: var(--text);
      text-decoration: none;
      font-size: 0.9rem;
      font-weight: 600;
      padding: 10px 16px;
      border-radius: 10px;
      border: 1px solid #334155;
      transition: border-color 0.15s ease, background 0.15s ease;
    }}
    .btn-github:hover {{
      border-color: var(--accent);
      background: #243247;
    }}
    .kpi-grid {{
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(220px, 1fr));
      gap: 16px;
      margin-bottom: 24px;
    }}
    .kpi-card {{
      background: var(--surface);
      border: 1px solid var(--border);
      border-radius: 14px;
      padding: 18px 20px;
      box-shadow: 0 8px 24px rgba(0, 0, 0, 0.25);
    }}
    .kpi-label {{
      font-size: 0.78rem;
      text-transform: uppercase;
      letter-spacing: 0.05em;
      color: var(--muted);
      margin-bottom: 6px;
    }}
    .kpi-value {{
      font-size: 1.85rem;
      font-weight: 700;
      color: var(--accent);
      letter-spacing: -0.02em;
      line-height: 1.15;
    }}
    .kpi-sub {{
      font-size: 0.82rem;
      color: var(--muted);
      margin-top: 6px;
    }}
    .panel {{
      background: var(--surface);
      border: 1px solid var(--border);
      border-radius: 16px;
      padding: 16px;
      box-shadow: 0 12px 32px rgba(0, 0, 0, 0.30);
    }}
    .tab-bar {{
      display: flex;
      flex-wrap: wrap;
      justify-content: space-between;
      align-items: center;
      gap: 12px;
      margin-bottom: 14px;
    }}
    .tabs {{
      display: flex;
      flex-wrap: wrap;
      gap: 8px;
    }}
    .tab-btn {{
      background: transparent;
      color: var(--muted);
      border: 1px solid #334155;
      border-radius: 10px;
      padding: 8px 16px;
      font-size: 0.9rem;
      font-weight: 600;
      cursor: pointer;
      transition: all 0.15s ease;
    }}
    .tab-btn:hover {{
      color: var(--text);
      border-color: var(--accent);
    }}
    .tab-btn.active {{
      background: var(--accent-dim);
      color: var(--accent);
      border-color: var(--accent);
    }}
    .fullscreen-link {{
      color: var(--accent);
      text-decoration: none;
      font-size: 0.86rem;
      font-weight: 500;
    }}
    .fullscreen-link:hover {{
      text-decoration: underline;
    }}
    iframe {{
      width: 100%;
      height: 680px;
      border: none;
      border-radius: 12px;
      background: #ffffff;
    }}
    .meta-note {{
      margin-top: 14px;
      font-size: 0.82rem;
      color: var(--muted);
    }}
    footer {{
      margin-top: 28px;
      padding-top: 18px;
      border-top: 1px solid var(--border);
      display: flex;
      flex-wrap: wrap;
      justify-content: space-between;
      gap: 10px;
      font-size: 0.85rem;
      color: var(--muted);
    }}
    footer a {{
      color: var(--accent);
      text-decoration: none;
    }}
  </style>
</head>
<body>
  <div class="container">
    <header>
      <div>
        <span class="badge">Psychometrics &middot; Synthetic Benchmark (seed=42)</span>
        <h1>2PL IRT &amp; Adaptive Testing (CAT) Engine</h1>
        <p class="tagline">
          Marginal Maximum Likelihood (MML-EM) calibration of a 50-item behavioral assessment bank
          paired with a Maximum Fisher Information Computerized Adaptive Testing simulation.
        </p>
      </div>
      <a class="btn-github" href="https://github.com/TanveerD1/irt-adaptive-testing-engine" target="_blank" rel="noopener">
        View on GitHub &nearr;
      </a>
    </header>

    <section class="kpi-grid" aria-label="Key benchmark metrics">
      <div class="kpi-card">
        <div class="kpi-label">Survey Length Reduction</div>
        <div class="kpi-value">&minus;{cm['avg_length_reduction_pct']:.1f}%</div>
        <div class="kpi-sub">{cm['mean_items']:.1f} avg items vs. {cm['max_items']}-item fixed form</div>
      </div>
      <div class="kpi-card">
        <div class="kpi-label">CAT Precision &amp; Target Hit Rate</div>
        <div class="kpi-value">{cm['pct_meeting_se_target']:.1f}%</div>
        <div class="kpi-sub">reached SE(&theta;&#770;) &lt; {cm['se_threshold']:.2f} (mean SE = {cm['mean_se']:.3f})</div>
      </div>
      <div class="kpi-card">
        <div class="kpi-label">CAT Ability Recovery</div>
        <div class="kpi-value">r = {cm['theta_recovery']['pearson_r']:.3f}</div>
        <div class="kpi-sub">RMSE = {cm['theta_recovery']['rmse']:.3f} across n={cm['n_examinees']} examinees</div>
      </div>
      <div class="kpi-card">
        <div class="kpi-label">2PL Parameter Recovery</div>
        <div class="kpi-value">r = {m['b_recovery']['pearson_r']:.3f}</div>
        <div class="kpi-sub">difficulty b (a recovery r = {m['a_recovery']['pearson_r']:.3f})</div>
      </div>
    </section>

    <main class="panel">
      <div class="tab-bar">
        <div class="tabs" role="tablist">
          <button class="tab-btn active" role="tab" aria-selected="true"
                  data-src="icc_and_tif.html" onclick="switchChart(this)">
            ICCs &amp; Test Information
          </button>
          <button class="tab-btn" role="tab" aria-selected="false"
                  data-src="cat_efficiency_recovery.html" onclick="switchChart(this)">
            CAT Efficiency &amp; Recovery
          </button>
        </div>
        <a id="fullscreenLink" class="fullscreen-link" href="icc_and_tif.html" target="_blank" rel="noopener">
          Open chart fullscreen &nearr;
        </a>
      </div>

      <iframe id="chartFrame" src="icc_and_tif.html" title="Interactive IRT and CAT Chart" loading="lazy"></iframe>

      <p class="meta-note">
        Simulated benchmark generated with deterministic seed=42 (N={metrics['dataset']['n_respondents']:,} respondents,
        I={metrics['dataset']['n_items']} items, {m['quadrature_nodes']} quadrature nodes, {m['iterations']} EM iterations).
        Live deployments should add item exposure control (e.g., Sympson-Hetter) and verify unidimensionality.
      </p>
    </main>

    <footer>
      <span>Built by <a href="https://github.com/TanveerD1" target="_blank" rel="noopener">TanveerD1</a> &middot; SFU B.A. Psych &middot; USIU-Africa B.Sc. Data Science</span>
      <span>MIT Portfolio Proof-of-Concept &middot; CPU-only Python (NumPy, SciPy, Plotly, Matplotlib)</span>
    </footer>
  </div>

  <script>
    function switchChart(btn) {{
      document.querySelectorAll('.tab-btn').forEach((el) => {{
        el.classList.remove('active');
        el.setAttribute('aria-selected', 'false');
      }});
      btn.classList.add('active');
      btn.setAttribute('aria-selected', 'true');
      const src = btn.getAttribute('data-src');
      document.getElementById('chartFrame').src = src;
      document.getElementById('fullscreenLink').href = src;
    }}
  </script>
</body>
</html>
"""
    (DOCS_DIR / "index.html").write_text(index_html, encoding="utf-8")


def main() -> None:
    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
    DOCS_DIR.mkdir(parents=True, exist_ok=True)

    items_true_df = pd.read_csv(DATA_DIR / "ground_truth_items.csv")
    thetas_true_df = pd.read_csv(DATA_DIR / "ground_truth_thetas.csv")
    responses_df = pd.read_csv(DATA_DIR / "irt_responses.csv")

    item_ids = items_true_df["item_id"].tolist()
    response_matrix = responses_df[item_ids].to_numpy(dtype=np.int8)

    print(f"Fitting 2PL IRT via MML-EM on {response_matrix.shape[0]} x {response_matrix.shape[1]} matrix...")
    fit = fit_2pl_mml_em(response_matrix)

    items_out_df = items_true_df.copy()
    items_out_df["a_hat"] = np.round(fit.a_hat, 4)
    items_out_df["b_hat"] = np.round(fit.b_hat, 4)
    items_out_df["a_error"] = np.round(fit.a_hat - items_out_df["a_true"], 4)
    items_out_df["b_error"] = np.round(fit.b_hat - items_out_df["b_true"], 4)
    items_out_df["max_info"] = np.round(0.25 * (fit.a_hat**2), 4)
    items_out_df["endorse_rate"] = np.round(response_matrix.mean(axis=0), 4)
    items_out_df.to_csv(OUTPUTS_DIR / "item_parameters.csv", index=False)

    print(f"Running CAT simulation across {CAT_N_EXAMINEES} stratified examinees...")
    cat_df = run_cat_simulation(
        a_true=items_true_df["a_true"].to_numpy(),
        b_true=items_true_df["b_true"].to_numpy(),
        a_est=fit.a_hat,
        b_est=fit.b_hat,
        item_ids=item_ids,
    )
    cat_df.to_csv(OUTPUTS_DIR / "cat_simulation_results.csv", index=False)

    metrics = compute_metrics(items_true_df, thetas_true_df, fit, cat_df)
    (OUTPUTS_DIR / "summary_metrics.json").write_text(
        json.dumps(metrics, indent=2), encoding="utf-8"
    )

    print("Exporting charts, summary report, and docs dashboard...")
    export_icc_and_tif(items_out_df, metrics)
    export_cat_efficiency_recovery(cat_df, metrics)
    write_summary_report(metrics, items_out_df)
    build_dashboard(metrics)

    m = metrics["mml_em"]
    cm = metrics["cat_simulation"]
    print(
        f"Done! EM iter={m['iterations']} (converged={m['converged']}) | "
        f"a r={m['a_recovery']['pearson_r']:.4f} RMSE={m['a_recovery']['rmse']:.4f} | "
        f"b r={m['b_recovery']['pearson_r']:.4f} RMSE={m['b_recovery']['rmse']:.4f} | "
        f"CAT mean={cm['mean_items']:.2f}/{cm['max_items']} (-{cm['avg_length_reduction_pct']:.1f}%) | "
        f"mean SE={cm['mean_se']:.4f} | pct<0.30={cm['pct_meeting_se_target']:.1f}% | "
        f"CAT theta r={cm['theta_recovery']['pearson_r']:.4f} RMSE={cm['theta_recovery']['rmse']:.4f}"
    )


if __name__ == "__main__":
    main()
