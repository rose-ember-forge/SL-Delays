"""Hourly weather in central Stockholm from Open-Meteo's historical archive (ERA5 and
national weather models, CC BY 4.0). No key needed."""

from __future__ import annotations

from datetime import date

import pandas as pd
import requests

from .koda import RAW

URL = "https://archive-api.open-meteo.com/v1/archive"
# Sergels torg, the middle of SL's network
LAT, LON = 59.3326, 18.0649
VARIABLES = ["temperature_2m", "precipitation", "rain", "snowfall", "snow_depth", "wind_speed_10m"]


def fetch_weather(start: date, end: date) -> pd.DataFrame:
    r = requests.get(
        URL,
        params={
            "latitude": LAT,
            "longitude": LON,
            "start_date": f"{start:%Y-%m-%d}",
            "end_date": f"{end:%Y-%m-%d}",
            "hourly": ",".join(VARIABLES),
            "timezone": "Europe/Stockholm",
        },
        timeout=60,
    )
    r.raise_for_status()
    hourly = r.json()["hourly"]
    df = pd.DataFrame(hourly).rename(columns={"time": "time_local"})
    df["time_local"] = pd.to_datetime(df["time_local"])
    out = RAW / "weather.parquet"
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(out, index=False)
    return df
