"""Measure a local fraud-scoring HTTP service with Python's standard library."""

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import csv
from datetime import datetime, timezone
import hashlib
from http.client import HTTPConnection, HTTPException
import json
import math
import os
from pathlib import Path
import platform
from statistics import mean
from threading import Barrier
from time import perf_counter


FEATURES = ["Time", "Amount", *(f"V{i}" for i in range(1, 29))]


def read_holdout(path, after_time, count):
    records = []
    with path.open(encoding="utf-8-sig", newline="") as stream:
        rows = csv.DictReader(stream)
        if not rows.fieldnames or set(FEATURES).difference(rows.fieldnames):
            raise ValueError("CSV must contain Time, Amount and V1 through V28.")
        for line, row in enumerate(rows, start=2):
            timestamp = float(row["Time"])
            if not math.isfinite(timestamp):
                raise ValueError(f"Non-finite Time on CSV line {line}.")
            if timestamp <= after_time:
                continue
            values = {name: float(row[name]) for name in FEATURES}
            if not all(map(math.isfinite, values.values())) or values["Amount"] < 0:
                raise ValueError(f"Invalid amount or feature on CSV line {line}.")
            records.append({"transaction_id": f"bench-{line}", **values})
            if len(records) == count:
                return records
    raise ValueError(f"Requested {count} post-cutoff records but found {len(records)}.")


def sample_inputs(count):
    return [
        {
            "transaction_id": f"demo-{i}",
            "Time": 150_000 + i,
            "Amount": 1.0 + i % 150,
            **{f"V{j}": math.sin(i + j) for j in range(1, 29)},
        }
        for i in range(count)
    ]


def request(connection, method, path, body=None):
    headers = {"Content-Type": "application/json"} if body is not None else {}
    connection.request(method, path, body=body, headers=headers)
    response = connection.getresponse()
    return response.status, response.read()


def score(connection, payload, expected_id):
    start = perf_counter()
    try:
        status, body = request(connection, "POST", "/predict", payload)
        elapsed_ms = (perf_counter() - start) * 1_000
    except (OSError, HTTPException, ValueError):
        connection.close()
        return None, "transport_error"
    if status != 200:
        return None, f"http_{status}"
    try:
        reply = json.loads(body)
        if reply["transaction_id"] != expected_id:
            return None, "transaction_id_mismatch"
        if reply["model_tier"] != "primary":
            return None, f"model_tier_{reply['model_tier']}"
        probability = float(reply["fraud_probability"])
        if not 0 <= probability <= 1:
            return None, "invalid_probability"
    except (KeyError, TypeError, ValueError):
        return None, "invalid_prediction_response"
    return elapsed_ms, "ok"


def percentile(sorted_times, fraction):
    position = (len(sorted_times) - 1) * fraction
    lower, upper = math.floor(position), math.ceil(position)
    blend = position - lower
    return round(sorted_times[lower] * (1 - blend) + sorted_times[upper] * blend, 3)


def profile(port, payloads, workers, warmups):
    barrier = Barrier(workers)

    def worker(items):
        connection = HTTPConnection("127.0.0.1", port, timeout=10)
        try:
            warm_failures = Counter()
            for body, record_id in items[:warmups]:
                _, outcome = score(connection, body, record_id)
                if outcome != "ok":
                    warm_failures[outcome] += 1
            barrier.wait()
            start = perf_counter()
            results = [score(connection, body, record_id) for body, record_id in items]
            return start, perf_counter(), warm_failures, results
        finally:
            connection.close()

    with ThreadPoolExecutor(max_workers=workers) as pool:
        runs = list(pool.map(worker, [payloads[i::workers] for i in range(workers)]))
    elapsed = max(run[1] for run in runs) - min(run[0] for run in runs)
    warm_errors = sum((run[2] for run in runs), Counter())
    results = [result for run in runs for result in run[3]]
    times = sorted(time for time, outcome in results if outcome == "ok")
    failures = Counter(outcome for _, outcome in results if outcome != "ok")
    return {
        "clients": workers,
        "requests": len(results),
        "successful_primary_predictions": len(times),
        "failed_requests": dict(failures),
        "warmup_requests": sum(min(warmups, len(payloads[i::workers])) for i in range(workers)),
        "warmup_failures": dict(warm_errors),
        "elapsed_seconds": round(elapsed, 4),
        "successful_requests_per_second": round(len(times) / elapsed, 3),
        "successful_client_latency_ms": {
            "mean": round(mean(times), 3),
            "p50": percentile(times, 0.50),
            "p95": percentile(times, 0.95),
            "p99": percentile(times, 0.99),
        } if times else None,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--csv", type=Path, help="Local transaction CSV")
    source.add_argument("--smoke", action="store_true", help="Generate synthetic requests")
    parser.add_argument("--after-time", type=float, help="Exclusive test boundary in seconds")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--requests", type=int, default=2_000, help="Measured requests per scenario")
    parser.add_argument("--clients", type=int, default=4, help="Parallel clients in the load scenario")
    parser.add_argument("--warmup-per-client", type=int, default=25)
    parser.add_argument("--output", type=Path, default=Path("http_benchmark.json"))
    args = parser.parse_args()
    if not 2 <= args.clients <= min(64, args.requests):
        parser.error("--clients must be 2–64 and no greater than --requests.")
    if not 1 <= args.port <= 65_535 or args.warmup_per_client < 0 or args.requests < 100:
        parser.error("Use a valid port, at least 100 requests and a nonnegative warm-up count.")
    if args.csv and (args.after_time is None or not math.isfinite(args.after_time)):
        parser.error("--csv requires a finite --after-time from the recorded temporal split.")
    if args.smoke and args.after_time is not None:
        parser.error("--after-time applies only to --csv.")

    connection = HTTPConnection("127.0.0.1", args.port, timeout=10)
    try:
        status, body = request(connection, "GET", "/health")
        health = json.loads(body)
        if status != 200 or not isinstance(health, dict) or health.get("status") != "ok":
            parser.exit(1, f"Service is not ready for benchmarking: HTTP {status} {health}\n")
    except (OSError, HTTPException, ValueError) as error:
        parser.exit(1, f"Could not check service health: {error}\n")
    finally:
        connection.close()

    try:
        if args.csv:
            records = read_holdout(args.csv, args.after_time, args.requests)
            with args.csv.open("rb") as stream:
                data_hash = hashlib.file_digest(stream, "sha256").hexdigest()
        else:
            records = sample_inputs(args.requests)
            data_hash = None
    except (OSError, ValueError, TypeError) as error:
        parser.exit(1, f"Could not prepare benchmark inputs: {error}\n")

    payloads = [(json.dumps(row, allow_nan=False).encode("utf-8"), row["transaction_id"]) for row in records]
    report = {
        "input": "synthetic_smoke" if args.smoke else "csv_rows_after_cutoff",
        "input_sha256": data_hash,
        "exclusive_time_cutoff": args.after_time,
        "utc_started_at": datetime.now(timezone.utc).isoformat(),
        "client_environment": {
            "python": platform.python_version(),
            "os": platform.system(),
            "cpu_count": os.cpu_count(),
            "cpu_affinity_count": len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else None,
            "processor": platform.processor() or platform.machine(),
        },
        "endpoint": f"http://127.0.0.1:{args.port}/predict",
        "health_check": health,
        "scenarios": [profile(args.port, payloads, clients, args.warmup_per_client)
                      for clients in (1, args.clients)],
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    for scene in report["scenarios"]:
        print(f"{scene['clients']} client(s): {scene['successful_primary_predictions']}/"
              f"{scene['requests']} primary responses. {scene['successful_client_latency_ms']}")
    print(f"Measurements saved to {args.output}")
    return int(any(scene["failed_requests"] or scene["warmup_failures"]
                   for scene in report["scenarios"]))


if __name__ == "__main__":
    raise SystemExit(main())
