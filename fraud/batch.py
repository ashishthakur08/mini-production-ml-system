"""Score unseen transactions and publish the output only if every row succeeds."""

import argparse
import csv
from pathlib import Path
from tempfile import NamedTemporaryFile
from time import perf_counter

from .contracts import MAX_BATCH, Transaction
from .model import ARTIFACTS, INPUTS, Scorer


RESULT_FIELDS = (
    "transaction_id", "fraud_probability", "decision", "model_tier", "model_version", "imputed_feature_count",
)


def run(source, target, scorer):
    if source.resolve() == target.resolve():
        raise ValueError("Input and output paths must differ.")
    target.parent.mkdir(parents=True, exist_ok=True)
    rows = 0
    start = perf_counter()
    temporary = None
    try:
        with source.open(newline="", encoding="utf-8-sig") as incoming, NamedTemporaryFile(
            mode="w", newline="", encoding="utf-8", dir=target.parent, delete=False,
        ) as outgoing:
            temporary = Path(outgoing.name)
            reader = csv.DictReader(incoming)
            if not reader.fieldnames or not {"Time", "Amount"}.issubset(reader.fieldnames):
                raise ValueError("Input CSV requires Time and Amount columns.")
            writer = csv.DictWriter(outgoing, fieldnames=RESULT_FIELDS)
            writer.writeheader()
            chunk = []
            for rows, row in enumerate(reader, 1):
                item = {key: row.get(key) or None for key in INPUTS}
                item["transaction_id"] = row.get("transaction_id") or f"transaction-{rows}"
                chunk.append(Transaction.model_validate(item).model_dump())
                if len(chunk) == MAX_BATCH:
                    writer.writerows(scorer.score(chunk))
                    chunk.clear()
            if chunk:
                writer.writerows(scorer.score(chunk))
            if rows == 0:
                raise ValueError("Input CSV contains no transactions.")
        temporary.replace(target)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)
    elapsed = perf_counter() - start
    return {"rows": rows, "seconds": round(elapsed, 4), "rows_per_second": round(rows / elapsed, 2)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--artifacts", type=Path, default=ARTIFACTS)
    args = parser.parse_args()
    try:
        print(run(args.input, args.output, Scorer.load(args.artifacts)))
    except (OSError, ValueError, RuntimeError) as error:
        parser.exit(1, f"Batch scoring failed: {error}\n")


if __name__ == "__main__":
    main()
