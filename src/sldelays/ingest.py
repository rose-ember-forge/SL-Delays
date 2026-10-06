"""Download and parse a range of days of SL real-time data, plus the timetables.

For each day this fetches the TripUpdates archives for 04:00 to midnight Swedish
time (KoDa's ``hour`` parameter is local time), reduces every hour to one record per trip
and stop (see ``parse.py``) and writes one small Parquet file per day. The raw
archives, about 100 MB a day, are deleted once parsed unless ``--keep-raw`` is
given.

Timetables are fetched once a week; each covers the following three months.

Usage::

    python -m sldelays.ingest --start 2025-10-01 --end 2026-09-30
"""

from __future__ import annotations

import argparse
import shutil
import tempfile
import zipfile
import threading
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, as_completed
from datetime import date, timedelta
from pathlib import Path

import pandas as pd
import py7zr

from . import koda
from .parse import parse_hour, parse_hour_predictions
from .weather import fetch_weather

ROOT = koda.ROOT
INTERIM = ROOT / "data" / "interim"
HOURS = range(4, 24)
# Trafiklab asks for at most two or three simultaneous downloads
WORKERS = 3
AHEAD = 12
# SL's own live predictions are kept for every fifth day (see model.py)
PREDICTION_START = date(2025, 10, 1)


def is_prediction_day(day: date) -> bool:
    return day >= PREDICTION_START and (day - PREDICTION_START).days % 5 == 0


def ingest_day(day: date, keep_raw: bool = False) -> tuple[date, int, int]:
    out = INTERIM / "events" / f"{day:%Y-%m-%d}.parquet"
    with_predictions = is_prediction_day(day)
    if out.exists() and (not with_predictions or (INTERIM / "sl_predictions" / out.name).exists()):
        return day, -1, -1
    events, cancelled, predictions, hours = [], [], [], 0
    for hour in HOURS:
        parsed = None
        for attempt in range(2):
            archive = koda.download_trip_updates(day, hour)
            if archive is None:
                break
            # Extracting to disk first is much faster than reading members one at a time
            tmp = Path(tempfile.mkdtemp(dir=koda.RAW))
            try:
                parsed = parse_hour(archive, tmp)
                if with_predictions:
                    shutil.rmtree(tmp, ignore_errors=True)
                    predictions.append(parse_hour_predictions(archive, tmp))
                break
            except py7zr.exceptions.Bad7zFile:
                # A truncated download: fetch it once more, then give up on the hour
                archive.unlink()
            finally:
                shutil.rmtree(tmp, ignore_errors=True)
        if parsed is None:
            continue
        ev, ca = parsed
        events.append(ev)
        cancelled.append(ca)
        hours += 1
        if not keep_raw:
            archive.unlink()
    if not keep_raw:
        shutil.rmtree(koda.RAW / "trip_updates" / f"{day:%Y-%m-%d}", ignore_errors=True)
    if not events:
        return day, 0, 0
    ev = pd.concat(events, ignore_index=True)
    # A stop passed just after the hour turned shows up in both hours: keep the later record
    ev = ev.sort_values("feed_time").drop_duplicates(["trip_id", "start_date", "stop_sequence"], keep="last")
    ca = pd.concat(cancelled, ignore_index=True)
    ca = ca.sort_values("feed_time").drop_duplicates(["trip_id", "start_date"], keep="last")
    ev["hours_available"] = hours
    out.parent.mkdir(parents=True, exist_ok=True)
    (INTERIM / "cancelled").mkdir(parents=True, exist_ok=True)
    ev.to_parquet(out, index=False)
    if predictions:
        (INTERIM / "sl_predictions").mkdir(parents=True, exist_ok=True)
        pd.concat(predictions, ignore_index=True).to_parquet(
            INTERIM / "sl_predictions" / f"{day:%Y-%m-%d}.parquet", index=False
        )
    ca.to_parquet(INTERIM / "cancelled" / f"{day:%Y-%m-%d}.parquet", index=False)
    return day, hours, len(ev)


def ingest_static(day: date) -> Path | None:
    """Reduce one timetable to the columns the analysis needs."""
    out = INTERIM / "static" / f"{day:%Y-%m-%d}"
    if (out / "trips.parquet").exists():
        return out
    archive = koda.download_static(day)
    if archive is None:
        return None
    out.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(archive) as z:
        routes = pd.read_csv(z.open("routes.txt"), dtype=str)
        agency = pd.read_csv(z.open("agency.txt"), dtype=str)
        trips = pd.read_csv(z.open("trips.txt"), dtype=str)
        stops = pd.read_csv(z.open("stops.txt"), dtype={"stop_id": str, "parent_station": str})
        st = pd.read_csv(
            z.open("stop_times.txt"),
            usecols=["trip_id", "arrival_time", "departure_time", "stop_id", "stop_sequence", "shape_dist_traveled"],
            dtype={"trip_id": str, "stop_id": str},
        )
    routes = routes.merge(agency[["agency_id", "agency_name"]], on="agency_id", how="left")
    routes.to_parquet(out / "routes.parquet", index=False)
    trips[["trip_id", "route_id", "service_id", "direction_id", "trip_headsign"]].to_parquet(
        out / "trips.parquet", index=False
    )
    stops.to_parquet(out / "stops.parquet", index=False)
    st.to_parquet(out / "stop_times.parquet", index=False)
    archive.unlink()
    return out


def mondays(start: date, end: date) -> list[date]:
    first = start - timedelta(days=start.weekday())
    return [first + timedelta(weeks=i) for i in range((end - first).days // 7 + 1)]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--start", type=date.fromisoformat, default=date(2025, 10, 1))
    parser.add_argument("--end", type=date.fromisoformat, default=date(2026, 9, 30))
    parser.add_argument("--keep-raw", action="store_true", help="keep the raw 7z archives")
    parser.add_argument("--skip-static", action="store_true")
    parser.add_argument("--static-only", action="store_true")
    parser.add_argument("--download-workers", type=int, default=WORKERS, help="Trafiklab asks for 3 at most")
    parser.add_argument("--parse-workers", type=int, default=6)
    args = parser.parse_args()

    if not args.static_only:
        fetch_weather(args.start - timedelta(days=7), args.end)
        print("weather done", flush=True)

    if not args.skip_static:
        for monday in mondays(args.start, args.end):
            # If a day's timetable is missing or KoDa fails on it, try the next day of that week
            for offset in range(7):
                try:
                    if ingest_static(monday + timedelta(days=offset)) is not None:
                        print("static", monday + timedelta(days=offset), flush=True)
                        break
                except RuntimeError as e:
                    print(f"static {monday + timedelta(days=offset)} failed: {e}", flush=True)

    if args.static_only:
        return

    days = [args.start + timedelta(days=i) for i in range((args.end - args.start).days + 1)]
    days = [
        d for d in days
        if not (INTERIM / "events" / f"{d:%Y-%m-%d}.parquet").exists()
        or (is_prediction_day(d) and not (INTERIM / "sl_predictions" / f"{d:%Y-%m-%d}.parquet").exists())
    ]
    # Most recent first, so a partial run still covers the latest months
    days.sort(reverse=True)
    run_days(days, args.download_workers, args.parse_workers, args.keep_raw)


def download_day(day: date) -> None:
    for hour in HOURS:
        try:
            koda.download_trip_updates(day, hour)
        except Exception as e:  # ingest_day retries the hour once more
            print(f"{day} {hour:02d} download failed: {e!r}", flush=True)


def run_days(days: list[date], download_workers: int, parse_workers: int, keep_raw: bool) -> None:
    """Download with a few threads and parse with more processes.

    Downloading is light on the machine but Trafiklab asks for few parallel
    requests; parsing is CPU-bound. A semaphore keeps at most ``AHEAD`` days of
    raw files on disk at once.
    """
    ahead = threading.BoundedSemaphore(AHEAD)
    with ThreadPoolExecutor(download_workers) as downloads, ProcessPoolExecutor(parse_workers) as parsing:
        parse_futures = {}
        lock = threading.Lock()

        def fetch(day: date) -> None:
            ahead.acquire()
            download_day(day)
            future = parsing.submit(ingest_day, day, keep_raw)
            future.add_done_callback(lambda _: ahead.release())
            with lock:
                parse_futures[future] = day

        for f in [downloads.submit(fetch, d) for d in days]:
            f.result()
        for f in as_completed(list(parse_futures)):
            try:
                day, hours, rows = f.result()
                print(f"{day} hours={hours} rows={rows}", flush=True)
            except Exception as e:  # keep going; a rerun retries failed days
                print(f"{parse_futures[f]} failed: {e!r}", flush=True)

if __name__ == "__main__":
    main()
