"""Build the stop-level table and the summaries in DuckDB.

The full table (about 150 million stop events) stays in ``data/interim/sl.duckdb``,
which git ignores. The small summaries go to ``data/processed`` and are committed,
so the notebook, charts and dashboard work without downloading anything.

Usage::

    python -m sldelays.build
"""

from __future__ import annotations

import duckdb
import pandas as pd

from .koda import RAW, ROOT

SQL = ROOT / "sql"
DB = ROOT / "data" / "interim" / "sl.duckdb"
PROCESSED = ROOT / "data" / "processed"
SUMMARIES = ["mode_summary", "first_stop_summary", "daily", "by_hour", "by_weekday_hour", "lines", "by_progress", "stops_summary", "segments"]


def connect(read_only: bool = False) -> duckdb.DuckDBPyConnection:
    con = duckdb.connect(str(DB), read_only=read_only)
    con.execute("SET memory_limit = '8GB'")
    con.execute(f"SET temp_directory = '{(ROOT / 'data' / 'interim' / 'tmp').as_posix()}'")
    con.execute("SET preserve_insertion_order = false")
    return con


def run_sql(con: duckdb.DuckDBPyConnection, name: str) -> None:
    con.execute((SQL / name).read_text(encoding="utf-8"))


def daily_weather() -> pd.DataFrame:
    """Weather summed or averaged over 05:00-24:00, when the network is busy."""
    w = pd.read_parquet(RAW / "weather.parquet")
    w = w[w["time_local"].dt.hour >= 5]
    w["service_date"] = w["time_local"].dt.date
    return w.groupby("service_date").agg(
        temperature=("temperature_2m", "mean"),
        min_temperature=("temperature_2m", "min"),
        precipitation_mm=("precipitation", "sum"),
        rain_mm=("rain", "sum"),
        snowfall_cm=("snowfall", "sum"),
        snow_depth_m=("snow_depth", "max"),
        wind_speed=("wind_speed_10m", "mean"),
    ).reset_index()


def main() -> None:
    PROCESSED.mkdir(parents=True, exist_ok=True)
    DB.parent.mkdir(parents=True, exist_ok=True)
    with connect() as con:
        run_sql(con, "stop_events.sql")
        n = con.execute("SELECT count(*) FROM stop_events").fetchone()[0]
        print(f"stop_events: {n:,} rows")
        run_sql(con, "aggregates.sql")
        for table in SUMMARIES:
            df = con.execute(f"SELECT * FROM {table}").df()
            df.to_parquet(PROCESSED / f"{table}.parquet", index=False)
            print(f"{table}: {len(df):,} rows")
    weather = daily_weather()
    weather.to_parquet(PROCESSED / "weather_daily.parquet", index=False)


if __name__ == "__main__":
    main()
