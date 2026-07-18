"""
01_generate_data.py

Generates a synthetic B2B SaaS customer dataset with realistic
customer-success signals. In a real job, you'd pull these fields from
your CRM (Salesforce/HubSpot), product analytics (Amplitude/Mixpanel/
Pendo), support tool (Zendesk/Intercom), and billing system.

Run: python3 01_generate_data.py
Output: customers.csv
"""

import numpy as np
import pandas as pd

np.random.seed(42)
N = 1200  # number of customer accounts

# --- Underlying "true" health (latent, drives everything else) ---
# We generate a hidden health value, then derive observable features from
# it with noise, then derive churn from health. This keeps signals
# correlated the way they would be in real life.
true_health = np.random.beta(2.2, 2.0, N)  # 0-1, skewed slightly healthy

df = pd.DataFrame({"customer_id": [f"CUST-{i:05d}" for i in range(N)]})

# Firmographics
df["arr"] = np.round(np.random.lognormal(mean=9.5, sigma=1.0, size=N), -2).clip(1000, 500000)
df["segment"] = pd.cut(df["arr"], bins=[0, 10000, 50000, 1e9],
                        labels=["SMB", "Mid-Market", "Enterprise"])
df["tenure_months"] = np.random.randint(1, 60, N)

# Product usage (higher health -> higher usage, with noise)
df["logins_last_30d"] = np.clip(
    (true_health * 40 + np.random.normal(0, 6, N)), 0, None
).round().astype(int)

df["feature_adoption_pct"] = np.clip(
    true_health * 0.8 + np.random.normal(0, 0.12, N), 0, 1
).round(3)

df["active_users_pct"] = np.clip(
    true_health * 0.9 + np.random.normal(0, 0.15, N), 0.02, 1
).round(3)  # % of licensed seats actively used

# Engagement / relationship
df["nps_score"] = np.clip(
    true_health * 10 + np.random.normal(0, 2, N), -100, 10
).round().clip(-100, 10).astype(int)
df["nps_score"] = np.clip(true_health * 13 - 3 + np.random.normal(0, 2.5, N), -100, 10).round().astype(int)

df["exec_sponsor_engaged"] = (np.random.rand(N) < (0.25 + true_health * 0.5)).astype(int)
df["days_since_last_qbr"] = np.clip(
    (1 - true_health) * 240 + np.random.normal(0, 30, N), 0, None
).round().astype(int)

# Support / friction signals (inverse relationship with health)
df["support_tickets_90d"] = np.clip(
    (1 - true_health) * 14 + np.random.poisson(1.5, N), 0, None
).round().astype(int)
df["escalations_90d"] = np.random.binomial(
    1, np.clip((1 - true_health) * 0.35, 0, 1)
)
df["avg_csat"] = np.clip(
    true_health * 3 + 2 + np.random.normal(0, 0.5, N), 1, 5
).round(2)

# Commercial signals
df["days_to_renewal"] = np.random.randint(1, 365, N)
df["payment_overdue"] = np.random.binomial(1, np.clip((1 - true_health) * 0.12, 0, 1))
df["expansion_last_12mo"] = np.random.binomial(1, np.clip(true_health * 0.35, 0, 1))

# --- Ground truth churn label (what we're ultimately trying to predict) ---
# Built from true_health + a couple of the strongest real-world predictors,
# with noise, so the model has something realistic to learn.
churn_logit = (
    -4.8
    + (1 - true_health) * 6.0
    + df["payment_overdue"] * 1.2
    + df["escalations_90d"] * 0.8
    - df["exec_sponsor_engaged"] * 0.6
    + np.random.normal(0, 0.7, N)
)
churn_prob = 1 / (1 + np.exp(-churn_logit))
df["churned"] = np.random.binomial(1, churn_prob)

df.to_csv("customers.csv", index=False)
print(f"Generated {len(df)} customer records -> customers.csv")
print(f"Churn rate: {df['churned'].mean():.1%}")
print(df.head())
