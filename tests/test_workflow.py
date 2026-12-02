import unittest
from unittest.mock import patch

from fastapi.testclient import TestClient
import numpy as np
import pandas as pd

from fraud.contracts import Transaction
from fraud.model import PCA, Scorer, flagged
from fraud.serve import MAX_REQUEST_BYTES, app
from fraud.train import fit_policy, split


def transaction():
    return {"transaction_id": "transaction-demo", "Time": 160000, "Amount": 24,
            **{name: 0.25 for name in PCA}}


class PolicyTests(unittest.TestCase):
    def test_cutoffs_hold_equal_times_in_the_earlier_window(self):
        raw = pd.DataFrame({
            "Time": np.repeat(np.arange(30), 2),
            "Class": np.tile([0, 1], 30),
        })
        windows, boundaries = split(raw)
        self.assertEqual(len(boundaries), 4)
        self.assertEqual(len(pd.concat(windows.values())), len(raw))
        for earlier, later in zip(list(windows.values())[:-1], list(windows.values())[1:], strict=True):
            self.assertLess(earlier.Time.max(), later.Time.min())

    def test_highest_tie_cannot_breach_the_review_budget(self):
        scores = np.r_[.9, .9, np.full(998, .1)]
        target = np.r_[1, 1, np.zeros(998)]
        policy = fit_policy(scores, target, np.full(1000, 100.0))
        self.assertEqual(policy["allowed_alerts"], 1)
        self.assertIsNone(policy["threshold"])
        self.assertFalse(flagged(scores, policy["threshold"]).any())

    def test_policy_retains_a_cost_saving_alert(self):
        scores = np.r_[.9, np.full(999, .1)]
        target = np.r_[1, np.zeros(999)]
        policy = fit_policy(scores, target, np.full(1000, 100.0))
        self.assertAlmostEqual(policy["threshold"], .9)
        self.assertEqual(policy["alerts"], 1)

    def test_imputation_limit(self):
        base = transaction()
        for key in PCA[:6]:
            base.pop(key)
        with self.assertRaisesRegex(ValueError, "At most five"):
            Transaction.model_validate(base)


class InterfaceTests(unittest.TestCase):
    def test_health_and_consistent_predictions(self):
        with TestClient(app) as client:
            self.assertEqual(client.get("/health").json()["status"], "ok")
            item = transaction()
            first = client.post("/predict", json=item)
            self.assertEqual(first.status_code, 200)
            self.assertEqual(first.headers["x-model-tier"], "primary")
            self.assertEqual(first.json()["transaction_id"], item["transaction_id"])
            batch = client.post("/predict/batch", json={"transactions": [item, item]})
            self.assertEqual(batch.status_code, 200)
            for results in batch.json()["predictions"]:
                self.assertAlmostEqual(results["fraud_probability"], first.json()["fraud_probability"])
                self.assertEqual(results["decision"], first.json()["decision"])

    def test_invalid_json_oversized_payload_and_negative_amount(self):
        with TestClient(app) as client:
            cases = [
                (client.post("/predict", content=b"{"), 400),
                (client.post("/predict", content=b"x" * (MAX_REQUEST_BYTES + 1)), 413),
                (client.post("/predict", json={**transaction(), "Amount": -1}), 422),
                (client.post("/predict", json={**transaction(), "unknown": 1}), 422),
            ]
            for response, status in cases:
                self.assertEqual(response.status_code, status)

    def test_fallback_and_no_model(self):
        loaded = Scorer.load()
        with patch("fraud.serve.Scorer.load", return_value=Scorer({}, loaded.fallback)), TestClient(app) as client:
            response = client.post("/predict", json=transaction())
            self.assertEqual(response.status_code, 200)
            self.assertEqual(response.json()["model_tier"], "fallback")
        with patch("fraud.serve.Scorer.load", return_value=Scorer(None, None)), TestClient(app) as client:
            response = client.post("/predict", json=transaction())
            self.assertEqual(response.status_code, 503)
            self.assertEqual(response.json()["decision"], "DEFER_TO_RULES")
            self.assertEqual(client.get("/health").status_code, 503)


if __name__ == "__main__":
    unittest.main()
