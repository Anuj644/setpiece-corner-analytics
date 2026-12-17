"""Download raw StatsBomb Open Data JSON at the pinned commit and cache it gzip-compressed."""

from __future__ import annotations

import gzip
import hashlib
import json
import os
import tempfile
import time
import zlib
from collections.abc import Callable
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import requests

from setpiece.config import Config, Slice, catalogue_path

# Network behaviour is infrastructure, not a method parameter, so it is not in the config register.
RETRY_BACKOFF_SECONDS = (1, 2, 4)  # one entry per retry: three retries after the first attempt
REQUEST_TIMEOUT_SECONDS = 60

MANIFEST_NAME = "download_manifest.json"

# The only 404 the pipeline tolerates (a match without 360 data), so the only one remembered.
_CACHED_404_PREFIX = "three-sixty/"

# What a damaged cache file looks like when read back: cut short, not gzip, bad deflate or not JSON.
_CORRUPT_CACHE = (gzip.BadGzipFile, EOFError, zlib.error, json.JSONDecodeError)


class NotFound(Exception):
    """The pinned revision has no file at this path (HTTP 404)."""


class FetchError(Exception):
    """A request kept failing (not a 404) after every retry."""


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _atomic_write(path: Path, data: bytes) -> None:
    """Write ``data`` to ``path`` via a temp file in the same directory, then ``os.replace``."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(dir=path.parent, prefix=f"{path.name}.", suffix=".tmp")
    try:
        with os.fdopen(fd, "wb") as handle:
            handle.write(data)
        os.replace(tmp_name, path)
    except BaseException:
        Path(tmp_name).unlink(missing_ok=True)
        raise


class Fetcher:
    """Read ``data/<rel_path>`` JSON files from the pinned commit, through a local gzip cache.

    A missing 360 file (404 under ``three-sixty/``) leaves a small ``<rel_path>.404`` marker
    beside where its cache file would go, so later reads raise ``NotFound`` without touching the
    network. Not every match has 360 data and the pinned commit never changes, so that 404 is
    permanent. Any other 404 raises ``NotFound`` but is not cached: the cache root does not
    include the URL, so a wrong ``base_url`` must not leave markers behind. Markers are not in
    the manifest.
    """

    def __init__(
        self,
        cfg: Config,
        session: requests.Session | None = None,
        sleep: Callable[[float], None] = time.sleep,
    ):
        self.cfg = cfg
        self.session = session if session is not None else requests.Session()
        self._sleep = sleep
        self._manifest: dict[str, str] = {}

    @property
    def _cache_root(self) -> Path:
        return self.cfg.raw_dir / self.cfg.sha

    def _missing_marker(self, rel_path: str) -> Path:
        """Where the note that ``rel_path`` is a 404 lives; it is never part of the manifest."""
        return self._cache_root / f"{rel_path}.404"

    def url(self, rel_path: str) -> str:
        return f"{self.cfg.base_url.rstrip('/')}/{self.cfg.sha}/data/{rel_path}"

    def get_json(self, rel_path: str) -> Any:
        """Return the parsed JSON for ``rel_path`` (relative to ``data/``), fetching it if uncached."""
        cached = self._read_cache(rel_path)
        if cached is None:
            marker = self._missing_marker(rel_path)
            if marker.exists():
                raise NotFound(
                    f"{rel_path} not found at pinned revision "
                    f"(cached 404; delete {marker} to retry)"
                )
            try:
                body = self._download(rel_path)
            except NotFound:
                # A missing 360 file is permanent at a pinned commit: remember it on disk. Other
                # 404s may be a wrong base_url, which the cache root cannot tell apart.
                if rel_path.startswith(_CACHED_404_PREFIX):
                    _atomic_write(marker, b"404\n")
                raise
            obj = json.loads(body)  # parse before caching, so a bad body never reaches the cache
            _atomic_write(self._cache_root / f"{rel_path}.gz", gzip.compress(body, mtime=0))
        else:
            body, obj = cached
        self._manifest[rel_path] = _sha256(body)
        return obj

    def manifest(self) -> dict[str, str]:
        """``rel_path`` -> sha256 of the decompressed bytes, for every file this fetcher has read."""
        return dict(self._manifest)

    def save_manifest(self) -> Path:
        """Merge this fetcher's manifest into ``download_manifest.json`` next to the cache."""
        path = self._cache_root / MANIFEST_NAME
        saved = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
        merged = {**saved, **self._manifest}
        text = json.dumps(merged, indent=2, sort_keys=True) + "\n"
        _atomic_write(path, text.encode("utf-8"))
        return path

    def _read_cache(self, rel_path: str) -> tuple[bytes, Any] | None:
        path = self._cache_root / f"{rel_path}.gz"
        try:
            body = gzip.decompress(path.read_bytes())
            return body, json.loads(body)
        except FileNotFoundError:
            return None
        except _CORRUPT_CACHE:
            path.unlink(missing_ok=True)
            return None

    def _download(self, rel_path: str) -> bytes:
        url = self.url(rel_path)
        last_problem = "no attempt made"
        for delay in (*RETRY_BACKOFF_SECONDS, None):
            try:
                response = self.session.get(url, timeout=REQUEST_TIMEOUT_SECONDS)
            except requests.RequestException as exc:
                last_problem = f"{type(exc).__name__}: {exc}"
            else:
                if response.status_code == 200:
                    return response.content
                if response.status_code == 404:
                    raise NotFound(f"{rel_path} not found at pinned revision ({url})")
                last_problem = f"HTTP {response.status_code}"
            if delay is not None:
                self._sleep(delay)
        raise FetchError(
            f"{rel_path}: gave up after {len(RETRY_BACKOFF_SECONDS)} retries ({last_problem})"
        )


@dataclass
class SliceRaw:
    matches: list[dict]
    events: dict[int, list[dict]]
    frames: dict[int, list[dict] | None]  # None: the slice has 360 data but not for this match


def fetch_slice(fetcher: Fetcher, slice: Slice) -> SliceRaw:
    """Fetch a slice's match list and each match's events (and 360 frames if the slice has them)."""
    matches = fetcher.get_json(f"matches/{slice.competition_id}/{slice.season_id}.json")
    events: dict[int, list[dict]] = {}
    frames: dict[int, list[dict] | None] = {}
    for match in matches:
        match_id = match["match_id"]
        events[match_id] = fetcher.get_json(f"events/{match_id}.json")
        if slice.has_360:
            try:
                frames[match_id] = fetcher.get_json(f"three-sixty/{match_id}.json")
            except NotFound:
                frames[match_id] = None
    return SliceRaw(matches=matches, events=events, frames=frames)


def discover_slices(fetcher: Fetcher) -> list[Slice]:
    """One ``Slice`` per entry of ``competitions.json``, in file order, without any overrides.

    ``name`` is ``"<competition_name> <season_name>"``; ``has_360`` is true if any match of the
    entry's match list has ``match_status_360 == "available"``. Every slice is ``kind="league"``,
    ``expected_matches=None``, ``tournament_matches=None`` and ``core=False``: the overrides file
    refines that at config load.
    Reads each entry's ``matches/<c>/<s>.json`` through the fetcher (so it is cached).
    """
    slices = []
    for entry in fetcher.get_json("competitions.json"):
        competition_id, season_id = entry["competition_id"], entry["season_id"]
        matches = fetcher.get_json(f"matches/{competition_id}/{season_id}.json")
        slices.append(
            Slice(
                competition_id=competition_id,
                season_id=season_id,
                name=f"{entry['competition_name']} {entry['season_name']}",
                kind="league",
                has_360=any(m.get("match_status_360") == "available" for m in matches),
                expected_matches=None,
                core=False,
                tournament_matches=None,
            )
        )
    return slices


def write_catalogue(cfg: Config, slices: list[Slice]) -> Path:
    """Save the discovered ``slices`` as ``catalogue.json`` in the pinned revision's cache.

    The write is atomic, so a reader never sees a half-written catalogue.
    """
    path = catalogue_path(cfg)
    text = json.dumps([asdict(slice) for slice in slices], indent=2) + "\n"
    _atomic_write(path, text.encode("utf-8"))
    return path
