"""Small HTTP helper with on-disk caching and retries."""
from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Callable, Optional

import requests

HEADERS = {"User-Agent": "bbsim/2.0 (baseball simulator)", "Accept": "*/*"}
_session = requests.Session()
_session.headers.update(HEADERS)


class DownloadError(RuntimeError):
    pass


def fetch(url: str, params: Optional[dict] = None, retries: int = 4, timeout: float = 90.0,
          log: Optional[Callable[[str], None]] = None) -> requests.Response:
    delay = 2.0
    last = None
    for attempt in range(retries):
        try:
            r = _session.get(url, params=params, timeout=timeout)
            if r.status_code == 200:
                return r
            last = f"HTTP {r.status_code}"
            if r.status_code in (400, 401, 403, 404):
                break
        except requests.RequestException as e:  # network error: retry
            last = str(e)
        if log:
            log(f"  retry {attempt + 1}/{retries} for {url} ({last})")
        time.sleep(delay)
        delay *= 2
    raise DownloadError(f"Failed to download {url}: {last}")


def cached_json(url: str, path: Path, params: Optional[dict] = None, refresh: bool = False,
                log: Optional[Callable[[str], None]] = None):
    path = Path(path)
    if path.exists() and not refresh:
        return json.loads(path.read_text(encoding="utf-8"))
    r = fetch(url, params=params, log=log)
    data = r.json()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data), encoding="utf-8")
    return data


def cached_text(url: str, path: Path, params: Optional[dict] = None, refresh: bool = False,
                log: Optional[Callable[[str], None]] = None) -> str:
    path = Path(path)
    if path.exists() and not refresh:
        return path.read_text(encoding="utf-8")
    r = fetch(url, params=params, log=log)
    r.encoding = "utf-8"
    text = r.text
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    return text
