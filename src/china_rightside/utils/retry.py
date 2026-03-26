from __future__ import annotations

import time
from concurrent.futures import ThreadPoolExecutor, TimeoutError
from typing import Callable, TypeVar


T = TypeVar("T")


def run_with_timeout(func: Callable[[], T], timeout_seconds: int) -> T:
    executor = ThreadPoolExecutor(max_workers=1)
    future = executor.submit(func)
    try:
        return future.result(timeout=timeout_seconds)
    except TimeoutError as exc:
        future.cancel()
        raise TimeoutError(f"Function call timed out in {timeout_seconds}s") from exc
    finally:
        executor.shutdown(wait=False, cancel_futures=True)


def execute_with_retry(func: Callable[[], T], retry_times: int, retry_delay_seconds: float) -> T:
    last_error: Exception | None = None
    for attempt in range(1, retry_times + 1):
        try:
            return func()
        except Exception as exc:  # pragma: no cover - pass-through for runtime failures
            last_error = exc
            if attempt < retry_times:
                time.sleep(retry_delay_seconds)
    raise RuntimeError(f"Failed after {retry_times} retries") from last_error
