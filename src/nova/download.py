"""Fetch only the parts of the public archives that the project needs.

The news file is 5.7 GB and the price archive 590 MB. HTTP range requests read
the first 330 MB of the news and the price files of the chosen stocks.
"""

from __future__ import annotations

import io
import logging
import time
import zipfile
from pathlib import Path

import requests

log = logging.getLogger(__name__)


def get_range(url: str, start: int, end: int, attempts: int = 4) -> bytes:
    """Return bytes `start` to `end` inclusive, retrying temporary failures."""
    for attempt in range(attempts):
        try:
            response = requests.get(url, headers={"Range": f"bytes={start}-{end}"}, timeout=120)
            response.raise_for_status()
            if response.status_code != 206:
                raise RuntimeError(f"{url} ignored the range request")
            return response.content
        except (requests.ConnectionError, requests.Timeout, requests.HTTPError):
            if attempt == attempts - 1:
                raise
            time.sleep(2**attempt)
    raise AssertionError("unreachable")


class RemoteFile(io.RawIOBase):
    """A read-only, seekable view of a remote file, enough for `zipfile`."""

    def __init__(self, url: str):
        self.url = url
        self.position = 0
        response = requests.get(url, headers={"Range": "bytes=0-0"}, timeout=120)
        response.raise_for_status()
        self.size = int(response.headers["Content-Range"].rsplit("/", 1)[1])

    def seekable(self) -> bool:
        return True

    def readable(self) -> bool:
        return True

    def tell(self) -> int:
        return self.position

    def seek(self, offset: int, whence: int = io.SEEK_SET) -> int:
        base = {io.SEEK_SET: 0, io.SEEK_CUR: self.position, io.SEEK_END: self.size}[whence]
        self.position = base + offset
        return self.position

    def readinto(self, buffer) -> int:  # type: ignore[override]
        if self.position >= self.size or len(buffer) == 0:
            return 0
        end = min(self.position + len(buffer), self.size) - 1
        content = get_range(self.url, self.position, end)
        buffer[: len(content)] = content
        self.position += len(content)
        return len(content)


def download_news(url: str, n_bytes: int, target: Path) -> Path:
    """Save the first `n_bytes` of the news file, cut at the last full line."""
    if target.exists():
        return target
    log.info("Downloading %.0f MB of news", n_bytes / 1e6)
    target.parent.mkdir(parents=True, exist_ok=True)
    partial = target.with_suffix(".part")
    chunk = 32 * 1024 * 1024
    with partial.open("wb") as file:
        for start in range(0, n_bytes, chunk):
            file.write(get_range(url, start, min(start + chunk, n_bytes) - 1))
    content = partial.read_bytes()
    partial.write_bytes(content[: content.rfind(b"\n") + 1])
    partial.rename(target)
    return target


def download_prices(url: str, tickers: list[str], folder: Path) -> list[str]:
    """Extract each ticker's price file from the remote archive.

    Returns the tickers that the archive does not contain.
    """
    folder.mkdir(parents=True, exist_ok=True)
    wanted = [t for t in tickers if not (folder / f"{t}.csv").exists()]
    if not wanted:
        return []
    log.info("Downloading prices for %d stocks", len(wanted))
    absent = []
    # A 1 MB buffer turns thousands of tiny reads into a few requests per file.
    with zipfile.ZipFile(io.BufferedReader(RemoteFile(url), 1024 * 1024)) as archive:
        members = {Path(name).stem.upper(): name for name in archive.namelist()
                   if name.startswith("full_history/") and name.endswith(".csv")}
        for ticker in wanted:
            if ticker not in members:
                absent.append(ticker)
                continue
            (folder / f"{ticker}.csv").write_bytes(archive.read(members[ticker]))
    return absent
