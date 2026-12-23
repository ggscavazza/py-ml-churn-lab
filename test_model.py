import unittest
from model import ChurnFeatures, predict_churn


class TestChurnModel(unittest.TestCase):
    def test_high_risk_vs_low_risk(self):
        high = predict_churn(ChurnFeatures(days_since_last_login=30, support_tickets_30d=5, monthly_spend_delta_pct=-40, tenure_months=2))
        low = predict_churn(ChurnFeatures(days_since_last_login=1, support_tickets_30d=0, monthly_spend_delta_pct=20, tenure_months=24))
        self.assertEqual(high["risk_tier"], "HIGH")
        self.assertEqual(low["risk_tier"], "LOW")
        self.assertIn("feature_contributions", high)


if __name__ == "__main__":
    unittest.main()
