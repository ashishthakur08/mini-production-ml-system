"""Compute shift evidence against feature and score distributions from training."""

import numpy as np
from scipy.stats import ks_2samp


def compare(reference, observed):
    missing_reference = float(np.isnan(reference).mean())
    missing_observed = float(np.isnan(observed).mean())
    reference = reference[np.isfinite(reference)]
    observed = observed[np.isfinite(observed)]
    if not len(reference) or not len(observed):
        return {"psi": None, "ks": None, "missing_change_pp": round(100 * (missing_observed - missing_reference), 3)}
    cuts = np.unique(np.quantile(reference, np.arange(1, 10) / 10))
    left = np.bincount(np.searchsorted(cuts, reference), minlength=len(cuts) + 1) + 0.5
    right = np.bincount(np.searchsorted(cuts, observed), minlength=len(cuts) + 1) + 0.5
    left /= left.sum()
    right /= right.sum()
    return {
        "psi": round(float(np.sum((right - left) * np.log(right / left))), 5),
        "ks": round(float(ks_2samp(reference, observed, method="asymp").statistic), 5),
        "missing_change_pp": round(100 * (missing_observed - missing_reference), 3),
    }
