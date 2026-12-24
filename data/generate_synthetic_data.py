"""Generate a deterministic synthetic 2PL IRT behavioral assessment dataset.

Produces a 50-item operational behavioral assessment bank calibrated across
3,000 respondents to support stable Marginal Maximum Likelihood (MML-EM)
parameter recovery and realistic Computerized Adaptive Testing (CAT) stopping
at SE(theta_hat) < 0.30.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

SEED = 42
N_RESPONDENTS = 3000
N_ITEMS = 50
DATA_DIR = Path(__file__).resolve().parent


def sigmoid(z: np.ndarray) -> np.ndarray:
    """Numerically stable logistic sigmoid."""
    z_clipped = np.clip(z, -35.0, 35.0)
    return 1.0 / (1.0 + np.exp(-z_clipped))


def generate_item_bank(n_items: int, rng: np.random.Generator) -> pd.DataFrame:
    """Create a well-spread 2PL item bank spanning b in [-2.5, 2.5] and a in [0.65, 2.2].

    A handful of legacy lower-discrimination items (0.65-0.95) are included so
    parameter recovery spans the full psychometric range and Maximum Fisher
    Information selection demonstrably deprioritizes weak items.
    """
    b_true = np.linspace(-2.5, 2.5, n_items)
    a_true = rng.uniform(1.05, 2.20, size=n_items)

    # Inject 4 realistic lower-discrimination anchor/legacy items spanning [-2.1, 2.1]
    legacy_indices = np.array([4, 16, 33, 45])
    legacy_values = np.array([0.65, 0.78, 0.86, 0.72])
    a_true[legacy_indices] = legacy_values

    # Mild rounding for clean reporting tables while preserving precision
    a_true = np.round(a_true, 4)
    b_true = np.round(b_true, 4)

    domains = [
        "Cognitive Flexibility",
        "Emotional Regulation",
        "Impulse Control",
        "Social Attunement",
        "Risk Calibration",
    ]
    item_domains = [domains[i % len(domains)] for i in range(n_items)]

    return pd.DataFrame(
        {
            "item_id": [f"ITEM_{i + 1:02d}" for i in range(n_items)],
            "domain": item_domains,
            "a_true": a_true,
            "b_true": b_true,
        }
    )


def main() -> None:
    np.random.seed(SEED)
    rng = np.random.default_rng(SEED)

    items_df = generate_item_bank(N_ITEMS, rng)
    theta_true = np.round(rng.normal(loc=0.0, scale=1.0, size=N_RESPONDENTS), 5)

    a = items_df["a_true"].to_numpy()[None, :]
    b = items_df["b_true"].to_numpy()[None, :]
    prob_matrix = sigmoid(a * (theta_true[:, None] - b))
    responses = (rng.random(size=prob_matrix.shape) < prob_matrix).astype(np.int8)

    DATA_DIR.mkdir(parents=True, exist_ok=True)

    thetas_df = pd.DataFrame(
        {
            "respondent_id": [f"R_{j + 1:04d}" for j in range(N_RESPONDENTS)],
            "theta_true": theta_true,
        }
    )
    responses_df = pd.DataFrame(responses, columns=items_df["item_id"].tolist())
    responses_df.insert(0, "respondent_id", thetas_df["respondent_id"])

    items_path = DATA_DIR / "ground_truth_items.csv"
    thetas_path = DATA_DIR / "ground_truth_thetas.csv"
    responses_path = DATA_DIR / "irt_responses.csv"

    items_df.to_csv(items_path, index=False)
    thetas_df.to_csv(thetas_path, index=False)
    responses_df.to_csv(responses_path, index=False)

    print(
        f"Generated synthetic 2PL IRT dataset (seed={SEED}): "
        f"{N_RESPONDENTS} respondents x {N_ITEMS} items | "
        f"a in [{items_df['a_true'].min():.2f}, {items_df['a_true'].max():.2f}] "
        f"(mean={items_df['a_true'].mean():.2f}), "
        f"b in [{items_df['b_true'].min():.2f}, {items_df['b_true'].max():.2f}] | "
        f"p_endorse={responses.mean():.3f}"
    )


if __name__ == "__main__":
    main()
