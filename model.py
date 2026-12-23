import math
from dataclasses import dataclass


@dataclass(frozen=True)
class ChurnFeatures:
    days_since_last_login: float
    support_tickets_30d: float
    monthly_spend_delta_pct: float
    tenure_months: float


WEIGHTS = {
    "intercept": -1.2,
    "days_since_last_login": 0.08,
    "support_tickets_30d": 0.45,
    "monthly_spend_delta_pct": -0.04,
    "tenure_months": -0.03,
}


def predict_churn(features: ChurnFeatures) -> dict:
    contributions = {
        "days_since_last_login": WEIGHTS["days_since_last_login"] * features.days_since_last_login,
        "support_tickets_30d": WEIGHTS["support_tickets_30d"] * features.support_tickets_30d,
        "monthly_spend_delta_pct": WEIGHTS["monthly_spend_delta_pct"] * features.monthly_spend_delta_pct,
        "tenure_months": WEIGHTS["tenure_months"] * features.tenure_months,
    }
    logit = WEIGHTS["intercept"] + sum(contributions.values())
    probability = 1.0 / (1.0 + math.exp(-max(-20.0, min(20.0, logit))))
    tier = "HIGH" if probability >= 0.7 else "MEDIUM" if probability >= 0.4 else "LOW"
    return {
        "churn_probability": round(probability, 4),
        "risk_tier": tier,
        "feature_contributions": {k: round(v, 4) for k, v in contributions.items()},
    }
