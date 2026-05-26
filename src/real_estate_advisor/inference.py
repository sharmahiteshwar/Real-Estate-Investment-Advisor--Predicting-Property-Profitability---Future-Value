from __future__ import annotations

import os

os.environ.setdefault("LOKY_MAX_CPU_COUNT", "4")

import joblib
import pandas as pd

from real_estate_advisor.config import FEATURES, MODEL_PATH


class InvestmentAdvisor:
    def __init__(self, bundle: dict):
        self.bundle = bundle
        self.regressor = bundle["regressor"]
        self.classifier = bundle["classifier"]
        self.reference = bundle["reference"]
        self.metrics = bundle["metrics"]

    @classmethod
    def load(cls, path=MODEL_PATH) -> "InvestmentAdvisor":
        return cls(joblib.load(path))

    def predict(self, features: pd.DataFrame) -> dict:
        X = features[FEATURES]
        future_value = float(self.regressor.predict(X)[0])
        probability = float(self.classifier.predict_proba(X)[0, 1])
        current_price = float(features["Price_in_Lakhs"].iloc[0])
        roi = ((future_value - current_price) / current_price) * 100 if current_price else 0.0

        if probability >= 0.70:
            verdict = "Strong Buy"
        elif probability >= 0.55:
            verdict = "Buy"
        elif probability >= 0.40:
            verdict = "Watchlist"
        else:
            verdict = "Avoid"

        return {
            "future_value_lakhs": future_value,
            "investment_probability": probability,
            "roi_5y_pct": roi,
            "verdict": verdict,
            "current_price_lakhs": current_price,
        }
