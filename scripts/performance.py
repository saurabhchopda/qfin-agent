"""Measure the local API under light load and write docs/performance.json.

    uv run python scripts/performance.py [--check]

One server process, one client process, same machine. --check runs a short pass and only fails on wrong answers.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import platform
import socket
import subprocess
import sys
import tempfile
import time
from collections import Counter
from importlib.metadata import version
from pathlib import Path

import httpx

from qfin_agent.demo import PORTFOLIO

ROOT = Path(__file__).resolve().parent.parent
LARKFIELD = "Did Larkfield's operating margin improve in Q2 2025?"
APPLE = {"question": "Did Apple's operating margin improve in the quarter?", "as_of": "2023-08-04T10:00:00-04:00"}
EARLY = {"question": LARKFIELD, "as_of": "2025-07-30T16:00:00-04:00"}
EXPOSURE = {
    "question": LARKFIELD,
    "as_of": "2025-07-30T16:08:00-04:00",
    "portfolio": PORTFOLIO.model_dump(),
    "portfolio_as_of": "2025-07-30T16:08:00-04:00",
    "proposed_weight": 0.2,
}


def _status(body: dict) -> str:
    return body["record"]["answer"]["status"]


# Mode: method, path, body, expected status and a check on the answer.
MODES = {
    "answer": ("POST", "/v1/runs", APPLE, 200, lambda b: b["record"]["answer"]["code"] == "improved"),
    "answer, forecast and policy": (
        "POST",
        "/v1/runs",
        EXPOSURE,
        200,
        lambda b: b["record"]["policy"]["decision"] == "block" and b["record"]["forecast"]["status"] == "available",
    ),
    "abstain": ("POST", "/v1/runs", EARLY, 200, lambda b: _status(b) == "abstain"),
    "stored run": ("GET", "/v1/runs/{run}", None, 200, lambda b: b["source"] == "stored_output"),
    "invalid request": ("POST", "/v1/runs", {"question": "?"}, 422, lambda b: b["code"] == "invalid_request"),
}


async def measure(client: httpx.AsyncClient, mode: str, run_id: str, requests: int, concurrency: int) -> dict:
    method, path, body, expected, valid = MODES[mode]
    path = path.format(run=run_id)
    pending = iter(range(requests))
    times: list[float] = []
    failures: Counter[str] = Counter()

    async def worker() -> None:
        for _ in pending:
            start = time.perf_counter()
            try:
                response = await client.request(method, path, json=body)
            except httpx.HTTPError as exc:
                failures[type(exc).__name__] += 1
                continue
            times.append((time.perf_counter() - start) * 1000)
            if response.status_code != expected:
                failures[f"HTTP {response.status_code}"] += 1
            elif not valid(response.json()):
                failures["wrong answer"] += 1

    start = time.perf_counter()
    await asyncio.gather(*(worker() for _ in range(concurrency)))
    elapsed = time.perf_counter() - start
    ranked = sorted(times)

    def at(q: float) -> float:
        return round(ranked[min(len(ranked) - 1, int(q * len(ranked)))], 2)

    return {
        "mode": mode,
        "concurrency": concurrency,
        "requests": requests,
        "ms": {"p50": at(0.5), "p95": at(0.95), "p99": at(0.99), "max": round(ranked[-1], 2)} if ranked else None,
        "requests_per_second": round(len(times) / elapsed, 1),
        "failures": dict(failures),
    }


async def run(url: str, requests: int, levels: tuple[int, ...]) -> list[dict]:
    limits = httpx.Limits(max_connections=max(levels))
    async with httpx.AsyncClient(base_url=url, timeout=30, limits=limits) as client:
        for _ in range(100):
            try:
                await client.get("/health")
                break
            except httpx.TransportError:
                await asyncio.sleep(0.1)
        run_id = (await client.post("/v1/runs", json=APPLE)).json()["record"]["run_id"]
        for mode in MODES:  # Warm up, not recorded.
            await measure(client, mode, run_id, 20, 1)
        return [await measure(client, mode, run_id, requests, level) for mode in MODES for level in levels]


def comparison_benchmark() -> int:
    """Measure the service including durable writes. Keep timing out of replay records."""
    import inspect
    import math
    import resource
    from collections import defaultdict
    from concurrent.futures import ThreadPoolExecutor
    from contextlib import ExitStack
    from functools import wraps
    from unittest.mock import patch

    from qfin_agent.comparison.demo import scenarios
    from qfin_agent.comparison.service import ComparisonService
    from qfin_agent.comparison.workflow import ComparisonWorkflow

    timings = defaultdict(list)

    def instrument(method):
        @wraps(method)
        def synchronous(*args, **kwargs):
            start = time.perf_counter()
            try:
                return method(*args, **kwargs)
            finally:
                timings[method.__name__].append(time.perf_counter() - start)

        @wraps(method)
        async def asynchronous(*args, **kwargs):
            start = time.perf_counter()
            try:
                return await method(*args, **kwargs)
            finally:
                timings[method.__name__].append(time.perf_counter() - start)

        return asynchronous if inspect.iscoroutinefunction(method) else synchronous

    def percentiles(samples):
        values = sorted(samples)
        return {f"p{p}": round(1000 * values[math.ceil(len(values) * p / 100) - 1], 3) for p in (50, 95)}

    rows = []
    with tempfile.TemporaryDirectory() as folder, ExitStack() as stack:
        service = ComparisonService(Path(folder))
        stack.callback(service.store.close)
        for cls, names in [
            (ComparisonService, ["prepare"]),
            (
                ComparisonWorkflow,
                [
                    "dispatch",
                    "issuer",
                    "compare",
                    "supervise",
                    "commentary",
                    "challenge",
                    "check",
                    "correct",
                    "compose",
                ],
            ),
        ]:
            for name in names:
                stack.enter_context(patch.object(cls, name, instrument(getattr(cls, name))))

        def one(req):
            start = time.perf_counter()
            record, timing = asyncio.run(service.compare(req))
            return record.comparison_id, timing.usage, time.perf_counter() - start

        for number, req in enumerate(scenarios(), 1):
            for concurrency in (1, 2):
                with ThreadPoolExecutor(max_workers=concurrency) as pool:
                    key, usage, _ = pool.submit(one, req).result()
                    timings.clear()
                    samples = list(pool.map(one, [req] * 30))
                if any(k != key or u != usage for k, u, _ in samples):
                    raise ValueError("Non-deterministic comparison.")
                row = {
                    "scenario": number,
                    "requests": len(samples),
                    "concurrency": concurrency,
                    "ms": percentiles([s for _, _, s in samples]),
                    "node_ms": {k: percentiles(v) for k, v in sorted(timings.items())},
                    "usage": usage.model_dump(),
                    "cost": None,
                    "cache_requests": 0,
                    "cache_hits": 0,
                }
                rows.append(row)
                print(number, concurrency, row["ms"], flush=True)
    path = ROOT / "evals/v04/results/latency.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(
            {
                "setup": "Warm offline service with local SQLite and immutable files, including writes",
                "cpus": os.cpu_count(),
                "python": platform.python_version(),
                "platform": platform.system(),
                "peak_rss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                "results": rows,
            },
            indent=2,
        )
        + "\n"
    )
    return int(rows[0]["ms"]["p95"] > 2000)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--comparisons", action="store_true", help="Benchmark offline comparison scenarios separately")
    args = parser.parse_args()
    if args.comparisons:
        return comparison_benchmark()
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]
    with tempfile.TemporaryDirectory() as folder:
        command = [sys.executable, "-m", "qfin_agent.cli", "serve", "--port", str(port), "--workspace", folder]
        with (Path(folder) / "log").open("w") as log:
            server = subprocess.Popen(command, stdout=log, stderr=log)  # noqa: S603
            try:
                url = f"http://127.0.0.1:{port}"
                results = asyncio.run(run(url, 50, (4,)) if args.check else run(url, 500, (1, 8, 32)))
            finally:
                server.terminate()
                server.wait(10)
    for r in results:
        print(f"{r['mode']:<30}{r['concurrency']:>3}  {r['ms']}  {r['requests_per_second']}/s  {r['failures'] or 'ok'}")
    if not args.check:
        environment = {
            "machine": platform.machine(),
            "cpus": os.cpu_count(),
            "python": platform.python_version(),
            "packages": {name: version(name) for name in ("fastapi", "uvicorn", "pydantic", "numpy")},
            "setup": "one server process, client on the same machine, SQLite and run files on local disk",
        }
        body = {"environment": environment, "results": results}
        (ROOT / "docs" / "performance.json").write_text(json.dumps(body, indent=2) + "\n", "utf-8")
    return 1 if any(r["failures"] for r in results) else 0


if __name__ == "__main__":
    raise SystemExit(main())
