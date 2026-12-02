"""Local HTTP service for versioned fraud-scoring artifacts."""

from contextlib import asynccontextmanager
import json
import logging
import os
from pathlib import Path
from time import perf_counter
from uuid import uuid4

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse
from pydantic import ValidationError
from starlette.concurrency import run_in_threadpool

from .contracts import BatchRequest, Transaction
from .model import ARTIFACTS, Scorer, ScoringUnavailable


LOG = logging.getLogger("uvicorn.error")
MAX_REQUEST_BYTES = 1_048_576


@asynccontextmanager
async def lifespan(app):
    root = Path(os.environ.get("FRAUD_ARTIFACT_DIR", str(ARTIFACTS)))
    app.state.scorer = Scorer.load(root)
    yield


app = FastAPI(title="Card Transaction Scoring", version="1.0", lifespan=lifespan)


@app.middleware("http")
async def request_log(request, call_next):
    request_id = uuid4().hex
    start = perf_counter()
    response = await call_next(request)
    elapsed = (perf_counter() - start) * 1000
    response.headers["X-Request-ID"] = request_id
    response.headers["X-Elapsed-ms"] = f"{elapsed:.3f}"
    LOG.info("request=%s path=%s status=%d ms=%.3f tier=%s",
             request_id, request.url.path, response.status_code, elapsed,
             response.headers.get("X-Model-Tier", "-"))
    return response


@app.get("/health")
def health(request: Request):
    state = request.app.state.scorer.health()
    status = 503 if state["status"] == "unavailable" else 200
    return JSONResponse(state, status_code=status)


async def decode(request, schema):
    body = bytearray()
    async for part in request.stream():
        if len(body) + len(part) > MAX_REQUEST_BYTES:
            return None, JSONResponse({"error": "payload_too_large"}, status_code=413)
        body.extend(part)
    try:
        values = json.loads(body)
    except (UnicodeDecodeError, ValueError, RecursionError):
        return None, JSONResponse({"error": "invalid_json"}, status_code=400)
    try:
        return schema.model_validate(values), None
    except ValidationError as error:
        fields = [
            {"field": ".".join(map(str, issue["loc"])), "message": issue["msg"]}
            for issue in error.errors(include_input=False)
        ]
        return None, JSONResponse({"error": "schema_error", "details": fields}, status_code=422)


async def predict_records(request, records, batch=False):
    try:
        results = await run_in_threadpool(request.app.state.scorer.score, records)
    except ScoringUnavailable:
        return JSONResponse({"error": "scoring_unavailable", "decision": "DEFER_TO_RULES"}, status_code=503)
    result = {"predictions": results} if batch else results[0]
    return JSONResponse(result, headers={"X-Model-Tier": results[0]["model_tier"]})


@app.post("/predict")
async def predict(request: Request):
    transaction, error = await decode(request, Transaction)
    if error is not None:
        return error
    return await predict_records(request, [transaction.model_dump()])


@app.post("/predict/batch")
async def predict_batch(request: Request):
    batch, error = await decode(request, BatchRequest)
    if error is not None:
        return error
    return await predict_records(request, [record.model_dump() for record in batch.transactions], batch=True)
