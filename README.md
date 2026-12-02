# Credit-card fraud scoring under a review budget

A temporal evaluation of fraud scoring when the review queue has limited capacity. The experiment compares calibrated gradient boosting with calibrated logistic regression. Both policies minimize the same modeled cost within a review allowance of 15 alerts per 10,000 transactions on their policy window. Realized review volume is measured on the test window.

The gradient booster ranked test frauds better. Logistic regression referred higher-value fraud and produced lower modeled cost. See [training evidence](reports/training_evidence.json), [live HTTP profiling](reports/http_benchmark.json) and [batch profiling](reports/batch_benchmark.json).

## Setup and reproduce

Run these commands from the project directory in Python 3.12. The measured run used Python 3.12.16.

```text
python -m venv .venv
```

Activate the environment with `.venv\Scripts\activate` in Windows Command Prompt or `source .venv/bin/activate` in Bash. Then install the locked dependencies.

```text
python -m pip install -r requirements.txt
python -m pip check
```

Download `data/creditcard.csv` using [data/README.md](data/README.md). Run the training and test commands.

```text
python -m fraud.train --dataset data/creditcard.csv
python -m unittest discover -s tests -v
```

The training command checks the source checksum, rebuilds both artifacts and records the selection, policy, holdout and drift evidence. It exports the held-out input features locally to `data/holdout_inputs.csv`. For tighter timing repeatability, the recorded run used `OMP_NUM_THREADS=1`, `OPENBLAS_NUM_THREADS=1` and `LOKY_MAX_CPU_COUNT=1`.

## HTTP service

The shipped artifacts permit API and batch scoring without retraining in the pinned environment. Load joblib artifacts only from sources you trust.

```text
python -m uvicorn fraud.serve:app --host 127.0.0.1 --port 8000 --log-level warning
```

In a second terminal, start a client and send a sample transaction.

```python
import json
from urllib.request import Request, urlopen

transaction = {
    "transaction_id": "example-1",
    "Time": 160000,
    "Amount": 24.0,
    **{f"V{i}": 0.25 for i in range(1, 29)},
}
req = Request(
    "http://127.0.0.1:8000/predict",
    data=json.dumps(transaction).encode(),
    headers={"Content-Type": "application/json"},
)
with urlopen(req) as response:
    print(json.load(response))
```

| Route | Contract |
|---|---|
| `GET /health` | Reports loaded artifact tiers. Returns 503 if both are unavailable. |
| `POST /predict` | Scores one transaction. |
| `POST /predict/batch` | Scores an object containing a `transactions` list of 1–1,000 transactions. |

A valid transaction has a nonempty ID, nonnegative finite time and amount and at least 23 finite PCA values. Up to five omitted or null PCA fields are imputed. The API returns 400 for invalid JSON, 413 above 1 MiB, 422 for schema errors and 503 with `DEFER_TO_RULES` if both models fail. Successful responses include the decision, calibrated probability, model tier and version. The CLI uses the same validator and scorer. It publishes its CSV only after processing succeeds.

## Profiling and the report

Leave the service running for the HTTP benchmark. The example cutoff is the value recorded by this run at `temporal_cutoffs[-1]` in `reports/training_evidence.json`.

```text
python -m fraud.benchmark --csv data/holdout_inputs.csv --after-time 151320 --requests 2000 --clients 4 --output reports/http_benchmark.json
python -m fraud.batch data/holdout_inputs.csv outputs/predictions.csv
python -m reports.record_curves --dataset data/creditcard.csv
python -m reports.build_report --out MLME_Assignment_2025EM1200029_Ashish_Thakur.pdf
```

Use `python -m reports.record_batch` to record a repeatable batch benchmark in JSON. The benchmark CSVs are kept outside version control. The report generator reads the JSON evidence and emits the figures.

## Files

- `fraud/train.py` enforces a five-window split, trains candidates, calibrates scores and freezes cost-aware thresholds.
- `fraud/model.py` is the shared feature and scoring path. `fraud/monitor.py` computes shift statistics.
- `fraud/serve.py`, `fraud/contracts.py` and `fraud/batch.py` implement the serving contracts.
- `tests/` exercises time boundaries, policy ties, HTTP validation and model failover.
- `reports/` contains per-run evidence, the PDF builder and the figures.

The source data was collected by Worldline and the Machine Learning Group at ULB and published through Kaggle. The exact download used for this run is recorded in [data/README.md](data/README.md).
