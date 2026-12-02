"""Profile the stored holdout through the batch scorer."""

import json
from pathlib import Path

from fraud.batch import run
from fraud.model import Scorer


def main():
    result = run(Path("data/holdout_inputs.csv"), Path("outputs/holdout_predictions.csv"), Scorer.load())
    Path("reports/batch_benchmark.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
