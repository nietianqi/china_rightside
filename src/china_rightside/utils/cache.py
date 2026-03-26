from __future__ import annotations

import hashlib
import pickle
import time
from pathlib import Path
from typing import Any


class FileCache:
    def __init__(self, cache_dir: str, ttl_minutes: int = 240, enabled: bool = True) -> None:
        self.enabled = enabled
        self.ttl_seconds = ttl_minutes * 60
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)

    def _to_path(self, key: str) -> Path:
        digest = hashlib.sha256(key.encode("utf-8")).hexdigest()
        return self.cache_dir / f"{digest}.pkl"

    def get(self, key: str) -> Any | None:
        if not self.enabled:
            return None
        path = self._to_path(key)
        if not path.exists():
            return None
        try:
            with path.open("rb") as f:
                payload = pickle.load(f)
        except Exception:
            return None

        created_at = payload.get("created_at", 0)
        if time.time() - created_at > self.ttl_seconds:
            return None
        return payload.get("data")

    def set(self, key: str, data: Any) -> None:
        if not self.enabled:
            return
        path = self._to_path(key)
        payload = {"created_at": time.time(), "data": data}
        with path.open("wb") as f:
            pickle.dump(payload, f)
