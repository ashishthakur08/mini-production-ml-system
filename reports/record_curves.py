"""Record aggregate precision-recall curves from the stored models and holdout."""

import argparse
import json
from math import isclose
from pathlib import Path

import joblib
from sklearn.metrics import average_precision_score, precision_recall_curve

from fraud.model import ARTIFACTS, design, probability
from fraud.train import load_dataset, split


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True, type=Path)
    parser.add_argument("--artifacts", type=Path, default=ARTIFACTS)
    parser.add_argument("--reports", type=Path, default=Path("reports"))
    args = parser.parse_args()

    evidence = json.loads((args.reports / "training_evidence.json").read_text(encoding="utf-8"))
    frame, audit = load_dataset(args.dataset)
    windows, boundaries = split(frame)
    test = windows["test"]
    target = test["Class"].to_numpy()
    if (audit != evidence["data_audit"] or boundaries != evidence["temporal_cutoffs"]
            or len(test) != evidence["windows"]["test"]["rows"]
            or int(target.sum()) != evidence["windows"]["test"]["frauds"]):
        raise ValueError("The input or evaluation window differs from the recorded training run.")

    matrix = design(test)
    curves = {}
    for tier in ("primary", "fallback"):
        artifact = joblib.load(args.artifacts / f"{tier}.joblib")
        scores = probability(artifact["model"], artifact["calibrator"], matrix)
        ap = average_precision_score(target, scores)
        if not isclose(ap, evidence["heldout_results"][tier]["average_precision"], rel_tol=1e-10):
            raise ValueError(f"The {tier} artifact does not reproduce the recorded average precision.")
        precision, recall, _ = precision_recall_curve(target, scores, drop_intermediate=True)
        curves[tier] = {"precision": precision.tolist(), "recall": recall.tolist()}

    destination = args.reports / "precision_recall_curves.json"
    destination.write_text(json.dumps({"curves": curves}, separators=(",", ":")) + "\n", encoding="utf-8")
    print(f"Precision-recall curves verified on {len(test):,} held-out transactions.")


if __name__ == "__main__":
    main()
