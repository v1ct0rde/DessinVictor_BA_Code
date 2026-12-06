"""Polite, cached HTTP client.

- Sequential requests with a minimum interval per endpoint.
- Exponential backoff on HTTP 429 / 5xx / connection errors, and on "empty" 200 responses that the
  caller flags as throttling (appdetails returns "null" when throttled).
- Every raw response body is cached on disk; a cached URL is never requested again, so re-running
  resumes where it stopped. Definitive client errors (404 etc.) are cached as .err markers.
- Every request is appended to a CSV log (time, status, latency, outcome).
"""
import csv
import gzip
import hashlib
import json
import re
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import requests

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from settings import CFG, path  # noqa: E402

C = CFG["collection"]
RAW_DIR = path("raw_cache")
LOG_CSV = path("scrape_parts") / "request_log.csv"
LOG_FIELDS = ["ts", "source", "key", "url", "status", "latency_s", "bytes", "attempt", "outcome"]


class FetchError(Exception):
    pass


def redact(url):
    """Hide API keys in URLs before they reach logs or messages."""
    return re.sub(r"([?&]key=)[^&]+", r"\1REDACTED", str(url))


class CachedClient:
    def __init__(self, source, min_interval=1.5, cookies=None, compress=False, timeout=30):
        self.source = source              # also the cache sub-folder: storepage, appdetails, reviews, applist
        self.compress = compress          # gzip cached bodies (store pages: ~155 KB -> ~28 KB)
        self.min_interval = min_interval
        self.timeout = timeout
        self.cache_dir = RAW_DIR / source
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.session = requests.Session()
        self.session.headers.update({"User-Agent": C["user_agent"], "Accept-Language": "en-US,en;q=0.9"})
        for name, value in (cookies or {}).items():
            self.session.cookies.set(name, value)
        self._last = 0.0

    def cache_path(self, key, ext):
        safe = "".join(c if c.isalnum() or c in "-_." else "_" for c in str(key))
        if len(safe) > 100:
            safe = safe[:60] + "_" + hashlib.md5(safe.encode()).hexdigest()
        return self.cache_dir / f"{safe}.{ext}"

    def _log(self, **row):
        row["url"] = redact(row.get("url", ""))
        LOG_CSV.parent.mkdir(parents=True, exist_ok=True)
        new = not LOG_CSV.exists()
        with open(LOG_CSV, "a", newline="") as f:
            w = csv.DictWriter(f, fieldnames=LOG_FIELDS)
            if new:
                w.writeheader()
            w.writerow({"ts": datetime.now(timezone.utc).isoformat(), "source": self.source, **row})

    def _wait(self):
        delta = time.monotonic() - self._last
        if delta < self.min_interval:
            time.sleep(self.min_interval - delta)
        self._last = time.monotonic()

    def _sleep_backoff(self, attempt, retry_after=None):
        wait = int(retry_after) if retry_after and str(retry_after).isdigit() else C["backoff_base"] * 2 ** (attempt - 1)
        time.sleep(min(wait, C["max_backoff"]))

    def get(self, url, key, params=None, ext="json", is_throttled=None):
        """Response body (str), from the cache if present."""
        p = self.cache_path(key, ext)
        gz, err = p.with_suffix(p.suffix + ".gz"), p.with_suffix(p.suffix + ".err")
        if p.exists():
            return p.read_text(encoding="utf-8")
        if gz.exists():
            return gzip.decompress(gz.read_bytes()).decode("utf-8")
        if err.exists():
            raise FetchError(f"cached error {err.read_text()}")

        for attempt in range(1, C["max_retries"] + 1):
            self._wait()
            t0 = time.monotonic()
            try:
                r = self.session.get(url, params=params, timeout=self.timeout)
            except requests.RequestException as e:
                self._log(key=key, url=url, status="EXC", latency_s=round(time.monotonic() - t0, 3), bytes=0,
                          attempt=attempt, outcome=type(e).__name__)
                self._sleep_backoff(attempt)
                continue
            info = dict(key=key, url=r.url, status=r.status_code, latency_s=round(time.monotonic() - t0, 3),
                        bytes=len(r.content), attempt=attempt)
            body = r.text
            if r.status_code == 429 or r.status_code >= 500:
                self._log(**info, outcome="retry")
                self._sleep_backoff(attempt, r.headers.get("Retry-After"))
                continue
            if r.status_code == 200 and is_throttled and is_throttled(body):
                self._log(**info, outcome="empty_retry")
                self._sleep_backoff(attempt)
                continue
            if r.status_code == 200 and ext == "json":
                try:
                    json.loads(body)
                except json.JSONDecodeError:   # e.g. a redirect to the store front: logged, never cached
                    self._log(**info, outcome="not_json")
                    raise FetchError(f"non-JSON response (final URL {redact(r.url)})")
            self._log(**info, outcome="ok" if r.status_code == 200 else "http_error")
            if r.status_code != 200:
                err.write_text(json.dumps({"status": r.status_code, "url": redact(r.url)}), encoding="utf-8")
                raise FetchError(f"{r.status_code} for {redact(r.url)}")
            if self.compress:
                gz.write_bytes(gzip.compress(body.encode("utf-8")))
            else:
                p.write_text(body, encoding="utf-8")
            return body
        raise FetchError(f"gave up after {C['max_retries']} attempts: {redact(url)}")

    def get_json(self, url, key, params=None, **kw):
        return json.loads(self.get(url, key, params=params, ext="json", **kw))
