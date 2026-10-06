"""Questions and features for the delay prediction models.

A question is asked while a vehicle is between two stops: it left stop *k* with
a known delay and has not yet left stop *k+1*. How late will it be at stop *j*
further along the route?

There are two sources of questions:

- **Observed questions** come from the stop events: for a sample of trips, one
  origin stop per trip, a moment chosen at random between leaving *k* and
  leaving *k+1*, and every stop up to 30 stops ahead.
- **Live questions** come from SL's real-time feed (``parse_hour_predictions``):
  the same kind of question, at the moment SL answered it, with SL's answer.

Every feature uses only what was known at the moment of the question:

- the vehicle's delay when it left *k*, how it changed over the three stops
  before, how long ago it left, and how overdue it is at *k+1* (if the vehicle
  should have left *k+1* two minutes ago, its delay there is at least two minutes),
- the timetable: stops and scheduled minutes ahead, time of day, weekday, holiday,
- the vehicle on the same route and direction that passed stop *j* most recently
  before the question: its delay there and how much delay it gained between *k*
  and *j*,
- the weather that hour.
"""

from __future__ import annotations

from datetime import date

import duckdb
import holidays
import pandas as pd

from .koda import RAW, ROOT

INTERIM = ROOT / "data" / "interim"
MAX_AHEAD = 30
NUMERIC = [
    "origin_delay_s",
    "delay_trend_s",
    "elapsed_s",
    "next_overdue_s",
    "stops_ahead",
    "minutes_ahead",
    "origin_progress",
    "n_stops",
    "minute_of_day",
    "weekday",
    "holiday",
    "prev_delay_s",
    "prev_gain_s",
    "prev_age_min",
    "temperature_2m",
    "precipitation",
    "snowfall",
    "snow_depth",
]
CATEGORICAL = ["mode", "route_dir"]
FEATURES = NUMERIC + CATEGORICAL
SL_FEATURES = FEATURES + ["sl_prediction_s", "sl_change_s"]
WEATHER = ["temperature_2m", "precipitation", "snowfall", "snow_depth"]
TARGET = "delay_s"
# python-holidays counts every Sunday as a holiday in Sweden unless told not to
SE_HOLIDAYS = holidays.Sweden(years=range(2024, 2028), include_sundays=False)


def prepare_obs(con: duckdb.DuckDBPyConnection) -> None:
    """Narrow copy of stop_events with observed times, used by every query below."""
    con.execute(
        """
        CREATE OR REPLACE TABLE obs AS
        SELECT
            service_date, trip_id, route_id, direction_id, mode, stop_sequence, stop_id, n_stops,
            scheduled_time,
            scheduled_time + to_seconds(delay_s) AS observed_time,
            departure_delay_s, delay_s
        FROM stop_events
        WHERE n_stops IS NOT NULL
        """
    )


def observed_questions(con: duckdb.DuckDBPyConnection, start: date, end: date, share: float = 0.04) -> None:
    """Questions from observed trips between ``start`` and ``end`` (exclusive).

    The trip sample, the origin stop and the moment are all picked by hashes, so
    the sample is reproducible.
    """
    modulus = round(1 / share)
    con.execute(
        f"""
        CREATE OR REPLACE TABLE questions AS
        WITH period AS (
            -- the sampled trips' stop events only, so the joins below stay small
            SELECT * FROM obs
            WHERE service_date >= DATE '{start}' AND service_date < DATE '{end}'
              AND hash(trip_id, service_date) % {modulus} = 0
        ),
        trips AS (
            SELECT service_date, trip_id, any_value(n_stops) AS n_stops
            FROM period
            GROUP BY ALL
            HAVING any_value(n_stops) >= 3
        ),
        origins AS (
            SELECT
                t.service_date, t.trip_id,
                1 + hash(t.trip_id, t.service_date, 'origin') % (t.n_stops - 2) AS origin_sequence,
                (hash(t.trip_id, t.service_date, 'moment') % 1000) / 1000.0 AS fraction
            FROM trips t
        ),
        moments AS (
            SELECT
                o.*, k.route_id, k.direction_id, k.mode, k.n_stops, k.stop_id AS origin_stop,
                k.departure_delay_s AS origin_delay_s, k.scheduled_time AS origin_scheduled,
                k.scheduled_time + to_seconds(k.departure_delay_s) AS left_origin,
                n.scheduled_time + to_seconds(n.departure_delay_s) AS left_next
            FROM origins o
            JOIN period k ON k.service_date = o.service_date AND k.trip_id = o.trip_id AND k.stop_sequence = o.origin_sequence
            JOIN period n ON n.service_date = o.service_date AND n.trip_id = o.trip_id AND n.stop_sequence = o.origin_sequence + 1
            WHERE left_next > left_origin
        )
        SELECT
            m.service_date, m.trip_id, m.route_id, m.direction_id, m.mode, m.n_stops,
            m.origin_sequence, m.origin_stop, m.origin_delay_s, m.origin_scheduled,
            -- a random moment between leaving the origin and leaving the next stop
            m.left_origin + to_seconds(CAST(m.fraction * date_diff('second', m.left_origin, m.left_next) AS BIGINT)) AS query_time,
            j.stop_sequence AS target_sequence, j.stop_id AS target_stop,
            j.scheduled_time AS target_scheduled, j.delay_s,
            CAST(NULL AS DOUBLE) AS sl_prediction_s,
            0 AS sample_key
        FROM moments m
        JOIN period j ON j.service_date = m.service_date AND j.trip_id = m.trip_id
             AND j.stop_sequence > m.origin_sequence AND j.stop_sequence <= m.origin_sequence + {MAX_AHEAD}
        """
    )


def live_questions(con: duckdb.DuckDBPyConnection, start: date, end: date, share: float = 1.0) -> None:
    """Questions SL answered live, with the delay that was then observed."""
    modulus = round(1 / share)
    con.execute(
        f"""
        CREATE OR REPLACE TABLE questions AS
        WITH p AS (
            SELECT *, CAST(strptime(start_date, '%Y%m%d') AS DATE) AS service_date
            FROM read_parquet('{(INTERIM / "sl_predictions").as_posix()}/*.parquet')
            WHERE hash(trip_id, query_time) % {modulus} = 0
        )
        SELECT
            p.service_date, p.trip_id, k.route_id, k.direction_id, k.mode, k.n_stops,
            p.origin_sequence, k.stop_id AS origin_stop, p.origin_delay_s,
            k.scheduled_time AS origin_scheduled,
            timezone('Europe/Stockholm', to_timestamp(p.query_time)) AS query_time,
            p.target_sequence, j.stop_id AS target_stop,
            j.scheduled_time AS target_scheduled, j.delay_s,
            CAST(CASE WHEN j.stop_sequence = j.n_stops THEN p.sl_arrival_delay_s ELSE p.sl_departure_delay_s END AS DOUBLE)
                AS sl_prediction_s,
            -- lets a smaller sample be drawn later from the same questions
            hash(p.trip_id, p.query_time) % 10 AS sample_key
        FROM p
        JOIN obs k ON k.service_date = p.service_date AND k.trip_id = p.trip_id AND k.stop_sequence = p.origin_sequence
        JOIN obs j ON j.service_date = p.service_date AND j.trip_id = p.trip_id AND j.stop_sequence = p.target_sequence
        WHERE p.service_date >= DATE '{start}' AND p.service_date < DATE '{end}'
          AND p.target_sequence <= p.origin_sequence + {MAX_AHEAD}
        """
    )


def add_features(con: duckdb.DuckDBPyConnection) -> pd.DataFrame:
    """Join the time-safe features onto the current ``questions`` table."""
    return con.execute(
        """
        WITH q AS (SELECT row_number() OVER () AS qid, * FROM questions),
        near AS (
            -- stop events from the same days (and the day before, for early-morning questions)
            SELECT o.* FROM obs o
            WHERE o.service_date BETWEEN (SELECT min(service_date) - 1 FROM q) AND (SELECT max(service_date) FROM q)
        ),
        trend AS (
            -- delay three stops before the origin, passed before the question was asked
            SELECT q.qid, q.origin_delay_s - b.departure_delay_s AS delay_trend_s
            FROM q JOIN near b ON b.service_date = q.service_date AND b.trip_id = q.trip_id
                 AND b.stop_sequence = q.origin_sequence - 3
        ),
        nxt AS (
            -- the timetable for the next stop, which the vehicle has not left yet
            SELECT q.qid, date_diff('second', n.scheduled_time, q.query_time) AS next_overdue_s
            FROM q JOIN near n ON n.service_date = q.service_date AND n.trip_id = q.trip_id
                 AND n.stop_sequence = q.origin_sequence + 1
        ),
        prev AS (
            -- the latest other vehicle on the same route and direction to pass the target stop
            SELECT q.qid, p.service_date AS p_date, p.trip_id AS p_trip, p.delay_s AS prev_delay_s,
                   date_diff('second', p.observed_time, q.query_time) / 60.0 AS prev_age_min
            FROM q ASOF JOIN near p
              ON p.route_id = q.route_id AND p.direction_id = q.direction_id AND p.stop_id = q.target_stop
             AND p.observed_time < q.query_time
        ),
        prev_gain AS (
            SELECT prev.qid, prev.prev_delay_s - po.departure_delay_s AS prev_gain_s
            FROM prev
            JOIN q USING (qid)
            JOIN near po ON po.service_date = prev.p_date AND po.trip_id = prev.p_trip AND po.stop_id = q.origin_stop
        )
        SELECT
            q.*,
            trend.delay_trend_s,
            date_diff('second', q.origin_scheduled + to_seconds(q.origin_delay_s), q.query_time) AS elapsed_s,
            nxt.next_overdue_s,
            q.target_sequence - q.origin_sequence AS stops_ahead,
            date_diff('second', q.origin_scheduled, q.target_scheduled) / 60.0 AS minutes_ahead,
            q.origin_sequence / q.n_stops AS origin_progress,
            hour(q.query_time) * 60 + minute(q.query_time) AS minute_of_day,
            isodow(q.query_time) AS weekday,
            q.route_id || '_' || q.direction_id AS route_dir,
            -- ignore a "previous vehicle" that passed more than two hours earlier
            CASE WHEN prev.prev_age_min <= 120 THEN prev.prev_delay_s END AS prev_delay_s,
            CASE WHEN prev.prev_age_min <= 120 THEN prev_gain.prev_gain_s END AS prev_gain_s,
            CASE WHEN prev.prev_age_min <= 120 THEN prev.prev_age_min END AS prev_age_min,
            date_trunc('hour', q.query_time) AS weather_hour
        FROM q
        LEFT JOIN trend USING (qid)
        LEFT JOIN nxt USING (qid)
        LEFT JOIN prev USING (qid)
        LEFT JOIN prev_gain USING (qid)
        """
    ).df()


def finish(df: pd.DataFrame) -> pd.DataFrame:
    weather = pd.read_parquet(RAW / "weather.parquet").rename(columns={"time_local": "weather_hour"})
    df = df.merge(weather[["weather_hour", *WEATHER]], on="weather_hour", how="left")
    df["holiday"] = df["service_date"].map(lambda d: int(d in SE_HOLIDAYS))
    df["sl_change_s"] = df["sl_prediction_s"] - df["origin_delay_s"]
    for c in CATEGORICAL:
        df[c] = df[c].astype("category")
    return df


def build_questions(con: duckdb.DuckDBPyConnection, kind: str, start: date, end: date, **kw) -> pd.DataFrame:
    (observed_questions if kind == "observed" else live_questions)(con, start, end, **kw)
    return finish(add_features(con))
