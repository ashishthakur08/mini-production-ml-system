"""Shared feature preparation and inference for training, HTTP and batch."""

from dataclasses import dataclass
from pathlib import Path
from time import perf_counter
import logging

import joblib
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin


PCA = tuple(f"V{i}" for i in range(1, 29))
INPUTS = ("Time", *PCA, "Amount")
ARTIFACTS = Path("artifacts")
LOGGER = logging.getLogger(__name__)


def design(frame):
    """Keep PCA components and log amount, with elapsed time reserved for splits."""
    return np.column_stack([
        frame.loc[:, list(PCA)].astype(float).to_numpy(),
        np.log1p(frame["Amount"].astype(float).to_numpy()),
    ])


class TrainingLimits(TransformerMixin, BaseEstimator):
    """Clip against per-feature bounds learned on training rows only."""

    def fit(self, values, y=None):
        self.lower_ = np.nanmin(values, axis=0)
        self.upper_ = np.nanmax(values, axis=0)
        return self

    def transform(self, values):
        return np.clip(values, self.lower_, self.upper_)


def probability(model, calibrator, matrix):
    margin = model.decision_function(matrix).reshape(-1, 1)
    return calibrator.predict_proba(margin)[:, 1]


def flagged(scores, threshold):
    if threshold is None:
        return np.zeros(len(scores), dtype=bool)
    return scores >= threshold


@dataclass
class Scorer:
    primary: dict | None
    fallback: dict | None

    @classmethod
    def load(cls, root=ARTIFACTS):
        models = []
        for filename in ("primary.joblib", "fallback.joblib"):
            try:
                models.append(joblib.load(Path(root) / filename))
            except Exception as error:
                LOGGER.error("artifact unavailable filename=%s error=%s", filename, type(error).__name__)
                models.append(None)
        return cls(*models)

    def health(self):
        state = "ok" if self.primary is not None else "degraded" if self.fallback is not None else "unavailable"
        return {
            "status": state,
            "primary_loaded": self.primary is not None,
            "fallback_loaded": self.fallback is not None,
        }

    def score(self, records):
        frame = pd.DataFrame(records, columns=["transaction_id", *INPUTS])
        matrix = design(frame)
        missing = frame.loc[:, list(PCA)].isna().sum(axis=1).tolist()
        for tier, artifact in (("primary", self.primary), ("fallback", self.fallback)):
            if artifact is None:
                continue
            try:
                start = perf_counter()
                scores = probability(artifact["model"], artifact["calibrator"], matrix)
                if not np.isfinite(scores).all() or len(scores) != len(frame):
                    raise ValueError("invalid model predictions")
                LOGGER.debug("scored tier=%s rows=%d ms=%.3f", tier, len(scores), (perf_counter() - start) * 1000)
            except Exception as error:
                LOGGER.error("scoring failed tier=%s error=%s", tier, type(error).__name__)
                continue
            decisions = flagged(scores, artifact["threshold"])
            return [
                {
                    "transaction_id": record_id,
                    "fraud_probability": float(score),
                    "decision": "REVIEW" if review else "PASS",
                    "model_tier": tier,
                    "model_version": artifact["version"],
                    "imputed_feature_count": imputed,
                }
                for record_id, score, review, imputed in zip(
                    frame["transaction_id"], scores, decisions, missing, strict=True
                )
            ]
        raise ScoringUnavailable("Route transactions to the upstream review rules.")


class ScoringUnavailable(RuntimeError):
    """No loaded scoring model can return a valid result."""
