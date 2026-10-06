"""What makes a day bad? Daily punctuality against weather and the calendar.

A linear regression of each day's on-time share for buses on the weather that
day, with weekday and month fixed effects. The month effects absorb the slow
seasonal swing (school terms, the summer timetable, dark winter evenings), so
the weather coefficients come from differences between days within the same
month. Most of the snow-depth signal comes from one cold, snowy fortnight in
January 2026, so treat its size as indicative. Standard errors are heteroskedasticity-robust (HC3).

Usage::

    python -m sldelays.drivers
"""

from __future__ import annotations

import pandas as pd
import statsmodels.formula.api as smf

from .build import PROCESSED
from .features import SE_HOLIDAYS

# KoDa misses some hours on some days; a day needs 18 of the 20 hours from 04:00
MIN_HOURS = 18


def daily_table(mode: str = "Bus") -> pd.DataFrame:
    daily = pd.read_parquet(PROCESSED / "daily.parquet")
    weather = pd.read_parquet(PROCESSED / "weather_daily.parquet")
    d = daily[daily["mode"] == mode].copy()
    # Drop days KoDa only partly covers, which would mix in different hours of the day
    d = d[d["hours_available"] >= MIN_HOURS]
    d["service_date"] = pd.to_datetime(d["service_date"]).dt.date
    d = d.merge(weather, on="service_date", how="left")
    ts = pd.to_datetime(d["service_date"])
    d["weekday"] = ts.dt.day_name()
    d["month"] = ts.dt.strftime("%Y-%m")
    d["holiday"] = d["service_date"].map(lambda x: int(x in SE_HOLIDAYS))
    d["on_time_pct"] = 100 * d["on_time"]
    d["snow_5cm"] = d["snowfall_cm"] / 5
    d["snow_depth_10cm"] = d["snow_depth_m"] * 10
    d["rain_5mm"] = d["rain_mm"] / 5
    d["wind_10kmh"] = d["wind_speed"] / 10
    d["below_minus_10"] = (d["min_temperature"] < -10).astype(int)
    return d


def fit(d: pd.DataFrame):
    formula = "on_time_pct ~ snow_5cm + snow_depth_10cm + rain_5mm + below_minus_10 + wind_10kmh + C(weekday) + holiday + C(month)"
    return smf.ols(formula, data=d).fit(cov_type="HC3")


def main() -> None:
    rows = []
    for mode in ["Bus", "Metro", "Tram and light rail", "Commuter rail"]:
        d = daily_table(mode)
        res = fit(d)
        for term, label in [
            ("snow_depth_10cm", "10 cm of snow on the ground"),
            ("snow_5cm", "5 cm of new snow"),
            ("rain_5mm", "5 mm of rain"),
            ("below_minus_10", "Colder than -10 °C"),
            ("wind_10kmh", "10 km/h more wind (daily mean)"),
            ("holiday", "Public holiday"),
        ]:
            ci = res.conf_int().loc[term]
            rows.append({"mode": mode, "effect": label, "pp": res.params[term], "low": ci[0], "high": ci[1],
                         "p_value": res.pvalues[term], "days": int(res.nobs)})
        if mode == "Bus":
            print(res.summary().tables[1])
    out = pd.DataFrame(rows)
    out.to_csv(PROCESSED / "weather_effects.csv", index=False)
    print(out.round(3))


if __name__ == "__main__":
    main()
