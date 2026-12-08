import numpy as np
import pandas as pd
from pathlib import Path

def generate_credit_data(n=2000, random_state=42):
    """Create a reproducible SYNTHETIC credit-risk dataset for a teaching POC."""
    rng = np.random.default_rng(random_state)
    age = rng.integers(21, 71, n)
    income = np.clip(rng.lognormal(mean=10.75, sigma=0.48, size=n), 12000, 250000).round(0)
    loan_amount = np.clip(rng.lognormal(mean=10.45, sigma=0.55, size=n), 3000, 180000).round(0)
    employment_years = np.clip(rng.gamma(shape=2.2, scale=3.0, size=n), 0, 40).round(1)
    debt_to_income = np.clip(rng.beta(2.0, 4.2, n) * 0.95, 0.01, 0.95).round(3)
    credit_history_years = np.clip((age - 18) * rng.uniform(0.08, 0.65, n), 0, 45).round(1)
    previous_defaults = rng.binomial(2, 0.10, n)
    employment_type = rng.choice(["employed", "self_employed", "contract"], n, p=[0.68, 0.18, 0.14])
    home_ownership = rng.choice(["rent", "mortgage", "own"], n, p=[0.42, 0.38, 0.20])

    # Label is generated from a probabilistic rule, not from real borrower outcomes.
    logit = (
        -3.0
        + 3.0 * debt_to_income
        + 0.000012 * loan_amount
        - 0.000006 * income
        - 0.035 * employment_years
        - 0.035 * credit_history_years
        + 1.05 * previous_defaults
        + 0.25 * (employment_type == "contract")
        + 0.20 * (home_ownership == "rent")
    )
    probability = 1 / (1 + np.exp(-logit))
    default = rng.binomial(1, probability, n)

    df = pd.DataFrame({
        "age": age, "annual_income": income, "loan_amount": loan_amount,
        "employment_years": employment_years, "debt_to_income": debt_to_income,
        "credit_history_years": credit_history_years,
        "previous_defaults": previous_defaults,
        "employment_type": employment_type, "home_ownership": home_ownership,
        "default": default
    })
    # Small, intentional missingness to demonstrate imputers.
    for col in ["annual_income", "employment_years", "debt_to_income"]:
        mask = rng.random(n) < 0.015
        df.loc[mask, col] = np.nan
    return df

if __name__ == "__main__":
    root = Path(__file__).resolve().parents[1]
    out = root / "data" / "credit_applications.csv"
    out.parent.mkdir(exist_ok=True)
    generate_credit_data().to_csv(out, index=False)
    print(f"Saved {out}")
