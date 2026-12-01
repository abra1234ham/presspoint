"""
generate_churn_data.py

Generates a synthetic customer dataset for the printing-press churn model.

How it works (matches the rules we agreed on):
  1. Each fake customer gets randomly generated behavior stats.
  2. We compute a "churn score" from three signals:
       - recency      -> days since their last order
       - frequency     -> orders in the last 3 months vs. the 3 months before
       - order value   -> average order value, same before/after comparison
  3. The score is converted into a churn PROBABILITY (not a hard yes/no).
  4. We flip a weighted coin per customer using that probability to decide
     the final 'churned' label. This is what makes the data noisy/realistic
     instead of a deterministic formula a model could just memorize.

Run it with:  python generate_churn_data.py
Output:       churn_dataset.csv  (open it in Excel/Sheets to sanity-check)
"""

import numpy as np
import pandas as pd

# Reproducible randomness -- remove the seed if you want a different
# dataset every time you run this.
rng = np.random.default_rng(seed=42)

N_CUSTOMERS = 3000


def generate_customers(n):
    # --- Step 1: raw, independent behavior stats for each customer ---
    days_since_last_order = rng.integers(0, 300, size=n)

    # Orders in each 3-month window. Poisson is a natural fit for "count of
    # events in a time period" -- average 4 orders per quarter.
    orders_prior_3mo = rng.poisson(lam=4, size=n)
    orders_last_3mo = rng.poisson(lam=3.2, size=n)  # slightly lower on average

    # Average order value (Naira), roughly centered on 35,000 with spread.
    avg_value_prior_3mo = np.clip(rng.normal(35000, 12000, size=n), 3000, None)
    pct_drift = rng.normal(0, 0.25, size=n)  # some customers grow, some shrink
    avg_value_last_3mo = np.clip(avg_value_prior_3mo * (1 + pct_drift), 3000, None)

    return pd.DataFrame({
        "customer_id": [f"CUST-{i:04d}" for i in range(n)],
        "days_since_last_order": days_since_last_order,
        "orders_prior_3mo": orders_prior_3mo,
        "orders_last_3mo": orders_last_3mo,
        "avg_order_value_prior_3mo": avg_value_prior_3mo.round(0),
        "avg_order_value_last_3mo": avg_value_last_3mo.round(0),
    })


def compute_churn_score(df):
    score = np.zeros(len(df))

    # --- Recency: +2 points per 30 days since last order ---
    score += (df["days_since_last_order"] / 30) * 2

    # --- Frequency trend: compare last 3mo vs prior 3mo ---
    # avoid divide-by-zero for customers who had 0 orders prior
    prior = df["orders_prior_3mo"].replace(0, 1)
    freq_ratio = df["orders_last_3mo"] / prior
    score += np.where(freq_ratio <= 0.5, 15, 0)   # dropped by half or more
    score += np.where(freq_ratio >= 1.2, -10, 0)  # grew noticeably

    # --- Order value trend: compare last 3mo vs prior 3mo ---
    value_ratio = df["avg_order_value_last_3mo"] / df["avg_order_value_prior_3mo"]
    score += np.where(value_ratio <= 0.7, 10, 0)  # dropped 30%+
    score += np.where(value_ratio >= 1.1, -5, 0)  # grew 10%+

    return score


def score_to_probability(score):
    # Scale score (roughly 0-50 in practice) down to a 0-1 probability,
    # then clip so no one is ever a guaranteed 0% or 100%.
    prob = score / 100
    return np.clip(prob, 0.02, 0.95)


def main():
    df = generate_customers(N_CUSTOMERS)

    df["churn_score"] = compute_churn_score(df).round(1)
    df["churn_probability"] = score_to_probability(df["churn_score"]).round(3)

    # The actual coin flip: each customer's churn probability decides the
    # odds of a '1', not the outcome itself.
    df["churned"] = (rng.random(len(df)) < df["churn_probability"]).astype(int)

    df.to_csv("churn_dataset.csv", index=False)

    print(f"Generated {len(df)} customers -> churn_dataset.csv")
    print(f"Churn rate in this dataset: {df['churned'].mean():.1%}")
    print(df.head())


if __name__ == "__main__":
    main()

