# Data provenance

The Credit Card Fraud Detection dataset was collected by Worldline and the Machine Learning Group at Université Libre de Bruxelles. The publisher makes anonymized transaction data available through [the Kaggle data card](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud). The recorded input was fetched from the mirror used in [TensorFlow's imbalanced-data tutorial](https://www.tensorflow.org/tutorials/structured_data/imbalanced_data).

Download the file into this folder. From the project directory, use either command appropriate to your shell.

```text
curl -L https://storage.googleapis.com/download.tensorflow.org/data/creditcard.csv -o data/creditcard.csv
curl.exe -L https://storage.googleapis.com/download.tensorflow.org/data/creditcard.csv -o data/creditcard.csv
```

The training command checks the following input signature.

| Property | Value |
|---|---|
| Data rows | 284,807 |
| Fraud labels | 492 |
| Columns | Time, V1 through V28, Amount, Class |
| MD5 | `e90efcb83d69faf99fcab8b0255024de` |
| SHA-256 | `76274b691b16a6c49d3f159c883398e03ccd6d1ee12d9d8ee38f4b4b98551a89` |

The source CSV and the derived held-out inputs stay local. Only model files and aggregate evidence belong in the repository.
