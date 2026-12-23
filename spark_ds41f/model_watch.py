"""Poll the serving API independently of the engine and its exit status."""
from __future__ import annotations

import argparse
import datetime as dt
import http.client
import json
import os
from pathlib import Path
import sys
import tempfile
import time
import urllib.error
import urllib.request

if not __package__:  # run as a file: python3 -I spark_ds41f/model_watch.py
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from spark_ds41f import api_key  # noqa: E402


def failure(url: str, model: str, timeout: float) -> str | None:
    """Why the model is not served, or None. The model list alone does not tell: the API still
    answers it after the engine died, when /health answers 503."""
    api_key.install()
    try:
        with urllib.request.urlopen(url.rstrip("/") + "/v1/models", timeout=timeout) as response:
            result = json.loads(response.read(1024 * 1024))
        rows = result.get("data") if isinstance(result, dict) else None
        if not isinstance(rows, list):
            return "invalid model list"
        if not any(
            isinstance(row, dict) and row.get("id") == model for row in rows
        ):
            return "expected model absent"
        with urllib.request.urlopen(url.rstrip("/") + "/health", timeout=timeout):
            pass
    except urllib.error.HTTPError as exc:
        return f"HTTP {exc.code}"
    except urllib.error.URLError as exc:
        return f"URLError ({type(exc.reason).__name__})"
    except (OSError, ValueError, http.client.HTTPException) as exc:
        return type(exc).__name__
    return None


def record(path: Path, event: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, mode="w", delete=False) as handle:
        json.dump(event, handle)
        handle.flush()
        os.fsync(handle.fileno())
    try:
        os.replace(handle.name, path)
    finally:
        Path(handle.name).unlink(missing_ok=True)


def watch(url, model, timeout, interval, threshold, state, *, samples=0, continuous=False):
    consecutive = 0
    last = None
    count = 0
    while True:
        error = failure(url, model, timeout)
        consecutive = consecutive + 1 if error else 0
        count += 1
        status = "down" if consecutive >= threshold else "suspect" if error else "up"
        event = dict(at=dt.datetime.now(dt.timezone.utc).isoformat(), status=status,
                     model=model, consecutive=consecutive, reason=error,
                     sample=count, threshold=threshold, timeout_seconds=timeout)
        if state is not None:
            record(state, event)
        if status != last:
            print(json.dumps(event), flush=True)
            last = status
        if status == "down" and not continuous:
            return 1
        if samples and count >= samples:
            return int(error is not None)
        time.sleep(interval)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://127.0.0.1:8000")
    parser.add_argument("--model", default="deepseek-v4.1-flash")
    parser.add_argument("--timeout", type=float, default=5)
    parser.add_argument("--interval", type=float, default=10)
    parser.add_argument("--threshold", type=int, default=3)
    parser.add_argument("--samples", type=int, default=0, help="zero means unlimited")
    parser.add_argument("--continuous", action="store_true", help="keep checking through outages")
    parser.add_argument("--state", type=Path)
    args = parser.parse_args()
    if min(args.timeout, args.interval, args.threshold) <= 0 or args.samples < 0:
        parser.error("timeouts, interval and threshold must be positive, samples nonnegative")
    return watch(**vars(args))


if __name__ == "__main__":
    raise SystemExit(main())
