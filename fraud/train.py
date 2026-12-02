"""Train, calibrate and assess models on strictly ordered transaction windows."""

import argparse
from decimal import Decimal
import hashlib
from importlib.metadata import version
import json
from pathlib import Path
import platform

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, confusion_matrix
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .model import ARTIFACTS, INPUTS, PCA, TrainingLimits, design, flagged, probability
from .monitor import compare


SEED = 42
DATA_SHA256 = "76274b691b16a6c49d3f159c883398e03ccd6d1ee12d9d8ee38f4b4b98551a89"
WINDOWS = ("fit", "selection", "calibration", "policy", "test")
SPLIT_FRACTIONS = (0.50, 0.65, 0.75, 0.85)
REVIEW_SHARE = Decimal("0.0015")
REVIEW_COST = 5.0
CHARGEBACK_COST = 10.0


def load_dataset(path):
    with path.open("rb") as source:
        sha256 = hashlib.file_digest(source, "sha256").hexdigest()
    if sha256 != DATA_SHA256:
        raise ValueError(f"Dataset SHA-256 mismatch. Received {sha256} from {path}.")
    frame = pd.read_csv(path)
    expected = (*INPUTS, "Class")
    if tuple(frame.columns) != expected or len(frame) != 284_807 or frame["Class"].sum() != 492:
        raise ValueError("Dataset did not match the recorded ULB schema or class counts.")
    if not np.isfinite(frame.to_numpy()).all() or (frame[["Time", "Amount"]] < 0).any().any():
        raise ValueError("Unexpected missing or invalid numerical input.")
    clean = frame.drop_duplicates().sort_values("Time", kind="stable").reset_index(drop=True)
    audit = {
        "sha256": sha256,
        "raw_rows": len(frame),
        "raw_frauds": int(frame["Class"].sum()),
        "removed_exact_duplicates": len(frame) - len(clean),
        "removed_duplicate_frauds": int(frame["Class"].sum() - clean["Class"].sum()),
        "retained_rows": len(clean),
    }
    return clean, audit


def split(frame):
    edges = [float(frame["Time"].iloc[int(len(frame) * share) - 1]) for share in SPLIT_FRACTIONS]
    membership = np.searchsorted(edges, frame["Time"].to_numpy(), side="left")
    parts = {name: frame.loc[membership == number].copy() for number, name in enumerate(WINDOWS)}
    for name, rows in parts.items():
        if rows.empty or rows["Class"].nunique() != 2:
            raise ValueError(f"Window {name} must contain both classes.")
    for earlier, later in zip(WINDOWS[:-1], WINDOWS[1:], strict=True):
        if parts[earlier]["Time"].max() >= parts[later]["Time"].min():
            raise ValueError(f"Time leak between {earlier} and {later}.")
    if sum(map(len, parts.values())) != len(frame):
        raise ValueError("Partitioning lost transactions.")
    return parts, edges


def pipeline(estimator, scale=False):
    steps = [SimpleImputer(strategy="median"), TrainingLimits()]
    if scale:
        steps.append(StandardScaler())
    return make_pipeline(*steps, estimator)


def candidates():
    return {
        "logistic": pipeline(LogisticRegression(class_weight={0: 1, 1: 15}, max_iter=300, random_state=SEED), True),
        "boost_unweighted": pipeline(HistGradientBoostingClassifier(
            max_iter=100, max_leaf_nodes=15, early_stopping=False, random_state=SEED,
        )),
        "boost_weight_15": pipeline(HistGradientBoostingClassifier(
            max_iter=100, max_leaf_nodes=15, class_weight={0: 1, 1: 15},
            early_stopping=False, random_state=SEED,
        )),
        "boost_weight_35": pipeline(HistGradientBoostingClassifier(
            max_iter=100, max_leaf_nodes=15, class_weight={0: 1, 1: 35},
            early_stopping=False, random_state=SEED,
        )),
    }


def losses(target, amount, alerts):
    return REVIEW_COST * alerts + (amount + CHARGEBACK_COST) * (target == 1) * ~alerts


def fit_policy(scores, target, amount):
    """Scan complete score ties in descending order under the validation budget."""
    allowance = int(len(scores) * REVIEW_SHARE)
    order = np.argsort(-scores, kind="stable")
    sorted_scores = scores[order]
    savings = np.cumsum((target[order] == 1) * (amount[order] + CHARGEBACK_COST) - REVIEW_COST)
    group_ends = np.flatnonzero(np.r_[sorted_scores[:-1] != sorted_scores[1:], True])
    eligible = group_ends[group_ends < allowance]
    if not len(eligible):
        return {"threshold": None, "alerts": 0, "allowed_alerts": allowance}
    best = eligible[np.argmax(savings[eligible])]
    if savings[best] <= 0:
        return {"threshold": None, "alerts": 0, "allowed_alerts": allowance}
    return {"threshold": float(sorted_scores[best]), "alerts": int(best + 1), "allowed_alerts": allowance}


def assess(scores, target, amount, threshold):
    alerts = flagged(scores, threshold)
    tn, fp, fn, tp = map(int, confusion_matrix(target, alerts, labels=[0, 1]).ravel())
    return {
        "average_precision": float(average_precision_score(target, scores)),
        "brier": float(brier_score_loss(target, scores)),
        "precision": tp / (tp + fp) if tp + fp else 0,
        "recall": tp / (tp + fn),
        "review_count": int(alerts.sum()),
        "reviews_per_10000": float(alerts.mean() * 10_000),
        "fraud_value_referred_eur": float(amount[alerts & (target == 1)].sum()),
        "modelled_cost_eur": float(losses(target, amount, alerts).sum()),
        "tp": tp, "fp": fp, "fn": fn, "tn": tn,
    }


def interval(delta, labels):
    rng = np.random.default_rng(SEED)
    strata = [delta[labels == label] for label in (0, 1)]
    sampled = [sum(rng.choice(group, size=len(group)).sum() for group in strata) for _ in range(400)]
    return [float(x) for x in np.quantile(sampled, (0.025, 0.975))]


def assess_shift(train, test, artifact):
    rng = np.random.default_rng(SEED)
    stress = test.copy()
    stress["V14"] += train["V14"].quantile(0.75) - train["V14"].quantile(0.25)
    stress["Amount"] *= 2
    stress.loc[rng.choice(stress.index.to_numpy(), size=len(stress) // 5, replace=False), "V4"] = np.nan
    sample = train.sample(n=min(5000, len(train)), random_state=SEED)
    results = {}
    features = (*PCA, "Amount")
    base_scores = probability(artifact["model"], artifact["calibrator"], design(sample))
    for name, rows in (("future_window", test), ("injected_faults", stress)):
        limited = rows.sample(n=min(5000, len(rows)), random_state=SEED)
        results[name] = {
            feature: compare(sample[feature].to_numpy(), limited[feature].to_numpy())
            for feature in features
        }
        scores = probability(artifact["model"], artifact["calibrator"], design(limited))
        results[name]["Model score"] = compare(base_scores, scores)
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--artifacts", type=Path, default=ARTIFACTS)
    parser.add_argument("--reports", type=Path, default=Path("reports"))
    parser.add_argument("--holdout-export", type=Path, default=Path("data/holdout_inputs.csv"))
    args = parser.parse_args()

    frame, audit = load_dataset(args.dataset)
    parts, edges = split(frame)
    x = {name: design(rows) for name, rows in parts.items()}
    y = {name: rows["Class"].to_numpy() for name, rows in parts.items()}
    estimates = candidates()
    selection = {}
    for name, estimator in estimates.items():
        estimator.fit(x["fit"], y["fit"])
        margins = estimator.decision_function(x["selection"])
        selection[name] = float(average_precision_score(y["selection"], margins))
        print(f"{name}: selection AP = {selection[name]:.5f}", flush=True)
    champion = max((name for name in selection if name != "logistic"), key=selection.get)
    args.artifacts.mkdir(parents=True, exist_ok=True)
    args.reports.mkdir(parents=True, exist_ok=True)
    args.holdout_export.parent.mkdir(parents=True, exist_ok=True)

    amount_test = parts["test"]["Amount"].to_numpy()
    results = {
        "no_review": assess(np.full(len(y["test"]), y["fit"].mean()), y["test"], amount_test, None)
    }
    policies, records, row_costs = {}, {}, {}
    for tier, name in (("primary", champion), ("fallback", "logistic")):
        estimator = estimates[name]
        calibrator = LogisticRegression(random_state=SEED)
        calibrator.fit(estimator.decision_function(x["calibration"]).reshape(-1, 1), y["calibration"])
        scored = probability(estimator, calibrator, x["policy"])
        policies[tier] = fit_policy(scored, y["policy"], parts["policy"]["Amount"].to_numpy())
        threshold = policies[tier]["threshold"]
        artifact = {
            "name": name, "version": f"{name}-{DATA_SHA256[:8]}",
            "model": estimator, "calibrator": calibrator, "threshold": threshold,
        }
        test_scores = probability(estimator, calibrator, x["test"])
        records[tier] = artifact
        results[tier] = assess(test_scores, y["test"], amount_test, threshold)
        row_costs[tier] = losses(y["test"], amount_test, flagged(test_scores, threshold))

    json_data = {
        "data_audit": audit,
        "seed": SEED,
        "temporal_cutoffs": edges,
        "windows": {
            name: {"rows": len(data), "frauds": int(data["Class"].sum()),
                   "first_time": float(data["Time"].min()), "last_time": float(data["Time"].max())}
            for name, data in parts.items()
        },
        "selection_average_precision": selection,
        "primary_model": champion,
        "review_share": float(REVIEW_SHARE),
        "review_cost_eur": REVIEW_COST,
        "chargeback_cost_eur": CHARGEBACK_COST,
        "validation_policies": policies,
        "heldout_results": results,
        "paired_cost_difference_interval_eur": interval(row_costs["primary"] - row_costs["fallback"], y["test"]),
        "shift": assess_shift(parts["fit"], parts["test"], records["primary"]),
        "environment": {"python": platform.python_version(), **{
            package: version(package) for package in ("numpy", "pandas", "scikit-learn", "scipy", "joblib")
        }},
    }
    for tier, artifact in records.items():
        joblib.dump(artifact, args.artifacts / f"{tier}.joblib", compress=3)
    holdout = parts["test"].loc[:, list(INPUTS)].copy()
    holdout.insert(0, "transaction_id", [f"heldout-{idx}" for idx in holdout.index])
    holdout.to_csv(args.holdout_export, index=False)
    (args.reports / "training_evidence.json").write_text(json.dumps(json_data, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(results, indent=2), flush=True)


if __name__ == "__main__":
    main()
