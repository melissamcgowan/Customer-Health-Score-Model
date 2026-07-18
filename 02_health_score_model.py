"""
02_health_score_model.py

Two complementary approaches to customer health, mirroring how most
real CS orgs actually do this:

  1. A WEIGHTED SCORECARD (0-100) - transparent, explainable, easy to
     present to execs and CSMs. This is what tools like Gainsight
     ship out of the box, and what most CS teams start with.

  2. A LOGISTIC REGRESSION CHURN MODEL - trained on historical churn
     outcomes to validate (and improve on) the scorecard, and to
     produce a calibrated churn probability per account.

Run: python3 02_health_score_model.py
Outputs: scored_customers.csv, model summary printed to console
"""

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score, classification_report

df = pd.read_csv("customers.csv")

# ---------------------------------------------------------------------
# 1. WEIGHTED SCORECARD
# ---------------------------------------------------------------------
# Normalize each raw signal to a 0-100 sub-score, then combine with
# business-chosen weights. Weights below are illustrative -- in a real
# role you'd calibrate these against your own historical churn data
# (which is exactly what step 2 below is for).

def normalize(series, invert=False, clip_high=None):
    s = series.copy().astype(float)
    if clip_high is not None:
        s = s.clip(upper=clip_high)
    lo, hi = s.min(), s.max()
    norm = (s - lo) / (hi - lo + 1e-9) * 100
    return 100 - norm if invert else norm

scorecard = pd.DataFrame(index=df.index)
scorecard["usage_score"] = normalize(df["logins_last_30d"], clip_high=df["logins_last_30d"].quantile(0.95))
scorecard["adoption_score"] = normalize(df["feature_adoption_pct"])
scorecard["seat_utilization_score"] = normalize(df["active_users_pct"])
scorecard["relationship_score"] = normalize(df["nps_score"])
scorecard["exec_engagement_score"] = df["exec_sponsor_engaged"] * 100
scorecard["support_friction_score"] = normalize(df["support_tickets_90d"], invert=True,
                                                 clip_high=df["support_tickets_90d"].quantile(0.95))
scorecard["csat_score"] = normalize(df["avg_csat"])
scorecard["commercial_score"] = np.where(df["payment_overdue"] == 1, 0, 100)

# Business-chosen weights (sum to 1.0) -- this is the part a CS leader
# would own and defend in an exec review.
weights = {
    "usage_score": 0.20,
    "adoption_score": 0.15,
    "seat_utilization_score": 0.10,
    "relationship_score": 0.15,
    "exec_engagement_score": 0.10,
    "support_friction_score": 0.15,
    "csat_score": 0.10,
    "commercial_score": 0.05,
}
assert abs(sum(weights.values()) - 1.0) < 1e-6

df["health_score"] = sum(scorecard[col] * w for col, w in weights.items()).round(1)

def health_band(score):
    if score >= 75:
        return "Healthy"
    elif score >= 50:
        return "Neutral"
    elif score >= 30:
        return "At Risk"
    else:
        return "Critical"

df["health_band"] = df["health_score"].apply(health_band)

# ---------------------------------------------------------------------
# 2. LOGISTIC REGRESSION CHURN MODEL (data-driven validation)
# ---------------------------------------------------------------------
feature_cols = [
    "tenure_months", "logins_last_30d", "feature_adoption_pct",
    "active_users_pct", "nps_score", "exec_sponsor_engaged",
    "days_since_last_qbr", "support_tickets_90d", "escalations_90d",
    "avg_csat", "payment_overdue", "expansion_last_12mo",
]
X = df[feature_cols]
y = df["churned"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, random_state=42, stratify=y
)

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

model = LogisticRegression(max_iter=1000, class_weight="balanced")
model.fit(X_train_scaled, y_train)

y_pred_proba = model.predict_proba(X_test_scaled)[:, 1]
y_pred = model.predict(X_test_scaled)

auc = roc_auc_score(y_test, y_pred_proba)
print(f"\n=== Churn Model Performance ===")
print(f"ROC-AUC: {auc:.3f}  (0.5 = random, 1.0 = perfect)")
print(classification_report(y_test, y_pred, target_names=["Retained", "Churned"]))

# Feature importance (standardized coefficients -> comparable magnitude)
importance = pd.Series(model.coef_[0], index=feature_cols).sort_values()
print("=== What drives churn risk (model coefficients) ===")
print("Negative = protects against churn | Positive = increases churn risk\n")
print(importance.round(3).to_string())

# Score the full dataset with the trained model
X_all_scaled = scaler.transform(X)
df["churn_probability"] = model.predict_proba(X_all_scaled)[:, 1].round(3)

# ---------------------------------------------------------------------
# Save results
# ---------------------------------------------------------------------
out_cols = [
    "customer_id", "segment", "arr", "health_score", "health_band",
    "churn_probability", "churned"
]
df[out_cols].sort_values("churn_probability", ascending=False).to_csv(
    "scored_customers.csv", index=False
)
print("\nSaved scored_customers.csv")
print("\n=== Top 10 highest-risk accounts by ARR ===")
top_risk = df[df["churn_probability"] > 0.5].sort_values("arr", ascending=False).head(10)
print(top_risk[["customer_id", "segment", "arr", "health_score", "health_band", "churn_probability"]]
      .to_string(index=False))

print(f"\n=== Health band distribution ===")
print(df["health_band"].value_counts())

print(f"\n=== Does the scorecard agree with actual churn? ===")
print(df.groupby("health_band")["churned"].agg(["mean", "count"]).rename(
    columns={"mean": "actual_churn_rate", "count": "n_accounts"}))
