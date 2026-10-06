"""Download archived GTFS and GTFS-Realtime files for SL from Trafiklab's KoDa API.

KoDa builds each archive on request: the first call returns HTTP 202 while the
file is prepared, and the same URL returns HTTP 200 with the file once it is
ready. Trafiklab asks users to keep to two or three downloads at a time.

The API key is read from the environment variable ``KODA_API_KEY`` or from a
``.env`` file in the repository root, which git ignores.
"""

from __future__ import annotations

import os
import time
from datetime import date
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "data" / "raw"
BASE = "https://api.koda.trafiklab.se/KoDa/api/v2"
OPERATOR = "sl"


def api_key() -> str:
    key = os.environ.get("KODA_API_KEY")
    env = ROOT / ".env"
    if not key and env.exists():
        for line in env.read_text(encoding="utf-8-sig").splitlines():
            name, _, value = line.partition("=")
            if name.strip() == "KODA_API_KEY":
                key = value.strip().strip('"').strip("'")
    if not key:
        raise RuntimeError("Set KODA_API_KEY in the environment or in .env (see README).")
    return key


def _download(
    url: str, params: dict, dest: Path, poll: int = 30, max_wait: int = 3600, retries: int = 5
) -> Path | None:
    """Request a KoDa archive, wait until it is ready and save it to ``dest``.

    Returns None when KoDa has no data for that request.
    """
    if dest.exists() and dest.stat().st_size > 0:
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    params = {**params, "key": api_key()}
    waited = 0
    server_errors = 0
    while True:
        try:
            r = requests.get(url, params=params, timeout=300, stream=True)
        except requests.RequestException:
            if waited >= max_wait:
                raise
            time.sleep(poll)
            waited += poll
            continue
        if r.status_code == 200:
            tmp = dest.with_suffix(dest.suffix + ".part")
            with open(tmp, "wb") as f:
                for chunk in r.iter_content(1 << 20):
                    f.write(chunk)
            if tmp.stat().st_size < 1024:
                # KoDa answers with an empty archive for hours it has no snapshots for
                tmp.unlink()
                return None
            tmp.replace(dest)
            return dest
        if r.status_code == 202:
            if waited >= max_wait:
                raise TimeoutError(f"KoDa did not finish preparing {dest.name} in {max_wait} s")
            time.sleep(poll)
            waited += poll
            continue
        if r.status_code >= 500 and server_errors < retries:
            server_errors += 1
            time.sleep(20 * server_errors)
            continue
        if r.status_code in (204, 404) or (r.status_code == 400 and "does not exist" in r.text):
            return None
        raise RuntimeError(f"KoDa returned {r.status_code} for {dest.name}: {r.text[:300]}")


def download_static(day: date) -> Path | None:
    """The GTFS timetable as it was published on ``day``."""
    dest = RAW / "static" / f"{OPERATOR}_{day:%Y-%m-%d}.zip"
    # Some days' timetables fail on KoDa's side every time; ingest tries the next day instead
    return _download(f"{BASE}/gtfs-static/{OPERATOR}", {"date": f"{day:%Y-%m-%d}"}, dest, retries=1)


def download_trip_updates(day: date, hour: int) -> Path | None:
    """Every TripUpdates snapshot SL published during one hour of Swedish local time."""
    dest = RAW / "trip_updates" / f"{day:%Y-%m-%d}" / f"{OPERATOR}_{day:%Y-%m-%d}_{hour:02d}.7z"
    return _download(
        f"{BASE}/gtfs-rt/{OPERATOR}/TripUpdates",
        {"date": f"{day:%Y-%m-%d}", "hour": f"{hour:02d}"},
        dest,
    )
