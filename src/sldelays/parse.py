"""Turn an hour of archived TripUpdates snapshots into one delay per trip and stop.

SL publishes the whole network every 14 seconds or so. Each trip lists its stops
from roughly ten minutes back to the end of the trip: stops whose time is
already past carry the time the vehicle actually left, later ones a prediction.
A stop is recorded from the last snapshot in which it still appeared with a time
in the past, which is the most settled record of when the vehicle left it.

Stops a trip never reached before it vanished from the feed are not recorded,
so predictions never stand in for observations.

Cancelled trips are kept separately: one row per trip and day.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import py7zr
from google.transit import gtfs_realtime_pb2 as pb

SCHEDULED, CANCELED = 0, 3


def _snapshots(archive: Path, workdir: Path):
    """Yield the bytes of each .pb snapshot in time order."""
    with py7zr.SevenZipFile(archive) as z:
        z.extractall(path=workdir)
    for f in sorted(workdir.rglob("*.pb")):
        yield f.read_bytes()


def _times(stu):
    """Departure and arrival of one stop, each falling back on the other."""
    dep = stu.departure if stu.HasField("departure") else stu.arrival
    arr = stu.arrival if stu.HasField("arrival") else stu.departure
    return dep, arr


def parse_snapshot(data: bytes, last: dict, cancelled: dict) -> int:
    """Update ``last`` with every stop that running trips have already left."""
    feed = pb.FeedMessage()
    feed.ParseFromString(data)
    feed_ts = feed.header.timestamp
    for entity in feed.entity:
        tu = entity.trip_update
        trip = tu.trip
        if trip.schedule_relationship == CANCELED:
            cancelled[(trip.trip_id, trip.start_date)] = (trip.route_id, feed_ts)
            continue
        if trip.schedule_relationship != SCHEDULED:
            continue
        for stu in tu.stop_time_update:
            dep, arr = _times(stu)
            if dep.time > feed_ts:
                break  # stops are in order, so the rest are still ahead
            if stu.schedule_relationship != 0 or dep.time == 0:
                continue
            last[(trip.trip_id, trip.start_date, stu.stop_sequence)] = (
                stu.stop_id,
                arr.delay,
                dep.delay,
                dep.time,
                feed_ts,
                tu.vehicle.id,
            )
    return feed_ts


def parse_hour(archive: Path, workdir: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    last: dict = {}
    cancelled: dict = {}
    for data in _snapshots(archive, workdir):
        parse_snapshot(data, last, cancelled)
    rows = [(*k, *v) for k, v in last.items()]
    events = pd.DataFrame(
        rows,
        columns=[
            "trip_id",
            "start_date",
            "stop_sequence",
            "stop_id",
            "arrival_delay_s",
            "departure_delay_s",
            "departure_time",
            "feed_time",
            "vehicle_id",
        ],
    )
    canc = pd.DataFrame(
        [(*k, *v) for k, v in cancelled.items()],
        columns=["trip_id", "start_date", "route_id", "feed_time"],
    )
    return events, canc


def sample_trip(trip_id: str, share: int = 5) -> bool:
    """Deterministic one-in-``share`` sample of trips."""
    return int(trip_id[-3:]) % share == 0 if trip_id[-3:].isdigit() else False


def parse_hour_predictions(archive: Path, workdir: Path, every_s: int = 300) -> pd.DataFrame:
    """SL's own live predictions, to compare a model against on the same questions.

    Every ``every_s`` seconds, for a fifth of the running trips, record the last
    stop the vehicle has left (the origin), its delay there, and the delay SL
    predicted for every stop still ahead.
    """
    rows = []
    next_ts = 0
    for data in _snapshots(archive, workdir):
        feed = pb.FeedMessage()
        feed.ParseFromString(data)
        ts = feed.header.timestamp
        if ts < next_ts:
            continue
        next_ts = ts + every_s
        for entity in feed.entity:
            tu = entity.trip_update
            trip = tu.trip
            if trip.schedule_relationship != SCHEDULED or not sample_trip(trip.trip_id):
                continue
            origin = None
            for stu in tu.stop_time_update:
                dep, arr = _times(stu)
                if dep.time == 0 or stu.schedule_relationship != 0:
                    continue
                if dep.time <= ts:
                    origin = (stu.stop_sequence, dep.delay, dep.time)
                    continue
                if origin is None:
                    break  # the trip has not left its first listed stop yet
                rows.append((trip.trip_id, trip.start_date, ts, *origin, stu.stop_sequence, dep.delay, arr.delay))
    return pd.DataFrame(
        rows,
        columns=[
            "trip_id",
            "start_date",
            "query_time",
            "origin_sequence",
            "origin_delay_s",
            "origin_departure_time",
            "target_sequence",
            "sl_departure_delay_s",
            "sl_arrival_delay_s",
        ],
    )
