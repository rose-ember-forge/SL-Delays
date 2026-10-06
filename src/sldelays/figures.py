"""Static charts for the README, drawn from ``data/processed``.

Usage::

    python -m sldelays.figures
"""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.collections import LineCollection
from matplotlib.colors import LinearSegmentedColormap

from .build import PROCESSED
from .koda import ROOT

FIGURES = ROOT / "reports" / "figures"

# Validated categorical order (colour-blind safe on adjacent pairs), shared with the other portfolio projects.
SERIES = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#4a3aa7", "#e34948"]
INK, INK_2, MUTED, GRID, AXIS, SURFACE = "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7", "#fcfcfb"
NEUTRAL_BAR = "#c9c7bd"
GOOD, BAD = "#1baf7a", "#e34948"
MODE_ORDER = ["Metro", "Tram and light rail", "Commuter rail", "Bus", "Ferry"]
MODE_COLOURS = dict(zip(MODE_ORDER, SERIES))
PREDICTOR_COLOURS = {
    "Timetable": NEUTRAL_BAR,
    "Persistence": MUTED,
    "History only": SERIES[3],
    "SL live prediction": SERIES[0],
    "SL, bias-corrected": SERIES[4],
    "SL + history": SERIES[2],
}
WEEKDAYS = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]

plt.rcParams.update(
    {
        "font.family": ["Segoe UI", "DejaVu Sans", "sans-serif"],
        "font.size": 10,
        "text.color": INK,
        "axes.edgecolor": AXIS,
        "axes.labelcolor": INK_2,
        "axes.titlecolor": INK,
        "axes.titlesize": 11,
        "axes.titleweight": "bold",
        "axes.titlelocation": "left",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "axes.grid.axis": "y",
        "grid.color": GRID,
        "grid.linewidth": 0.6,
        "xtick.color": MUTED,
        "ytick.color": MUTED,
        "xtick.labelcolor": INK_2,
        "ytick.labelcolor": INK_2,
        "figure.facecolor": SURFACE,
        "axes.facecolor": SURFACE,
        "savefig.facecolor": SURFACE,
        "savefig.dpi": 160,
        "legend.frameon": False,
    }
)


def _title(fig, title: str, subtitle: str) -> None:
    h = fig.get_figheight()  # place text in inches from the top so spacing is the same on every chart
    fig.text(0.01, 1 - 0.12 / h, title, fontsize=14, fontweight="bold", va="top", color=INK)
    fig.text(0.01, 1 - 0.45 / h, subtitle, fontsize=10, va="top", color=INK_2)


def _source(fig, extra: str = "") -> None:
    note = "Data: SL real-time feed via Trafiklab KoDa, October 2025 to September 2026. " + extra
    fig.text(0.01, 0.01, note.strip(), fontsize=8, color=MUTED, va="bottom")


# The notebook sets this to True to show the charts inline instead of writing files
SHOW = False


def _save(fig, name: str) -> None:
    if SHOW:
        plt.show()
        return
    FIGURES.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGURES / f"{name}.png")
    plt.close(fig)


def read(name: str) -> pd.DataFrame:
    return pd.read_parquet(PROCESSED / f"{name}.parquet")


def punctuality_by_mode() -> None:
    m = read("mode_summary").set_index("mode").reindex(MODE_ORDER).dropna(subset=["on_time"])
    parts = [("early", "More than 1 min early", SERIES[0]), ("on_time", "On time", GOOD),
             ("late", "3 to 10 min late", SERIES[3]), ("very_late", "Over 10 min late", BAD)]
    fig, ax = plt.subplots(figsize=(9, 4.2))
    fig.subplots_adjust(top=0.72, bottom=0.14, left=0.2, right=0.97)
    left = np.zeros(len(m))
    y = np.arange(len(m))[::-1]
    for col, label, colour in parts:
        ax.barh(y, m[col] * 100, left=left, color=colour, height=0.62, label=label)
        for yi, l, v in zip(y, left, m[col] * 100):
            if v >= 6:
                ax.text(l + v / 2, yi, f"{v:.0f}%", ha="center", va="center", color="white", fontsize=9, fontweight="bold")
        left += m[col].to_numpy() * 100
    ax.set_yticks(y, m.index)
    ax.set_xlim(0, 100)
    ax.set_xlabel("Share of departures from a stop (%)")
    ax.grid(False)
    ax.legend(ncol=4, loc="lower left", bbox_to_anchor=(0, 1.0), fontsize=9)
    _title(fig, "The metro runs to time, buses much less so",
           "Departure delay at every stop. On time = between 1 minute early and 3 minutes late.")
    _source(fig)
    _save(fig, "punctuality_by_mode")


def heatmap_weekday_hour(mode: str = "Bus") -> None:
    h = read("by_weekday_hour")
    h = h[(h["mode"] == mode) & h["hour"].between(5, 23)]
    grid = h.pivot(index="weekday", columns="hour", values="on_time").reindex(range(1, 8)) * 100
    fig, ax = plt.subplots(figsize=(10, 4))
    fig.subplots_adjust(top=0.78, bottom=0.16, left=0.07, right=0.93)
    cmap = LinearSegmentedColormap.from_list("ontime", [BAD, "#f6d58a", GOOD])
    im = ax.imshow(grid.to_numpy(), aspect="auto", cmap=cmap, vmin=np.nanpercentile(grid, 2), vmax=np.nanpercentile(grid, 98))
    ax.set_yticks(range(7), WEEKDAYS)
    ax.set_xticks(range(len(grid.columns)), [f"{c:02d}" for c in grid.columns])
    ax.set_xlabel("Scheduled hour of departure")
    ax.grid(False)
    for s in ax.spines.values():
        s.set_visible(False)
    cb = fig.colorbar(im, ax=ax, fraction=0.03, pad=0.02)
    cb.set_label("On time (%)")
    cb.outline.set_visible(False)
    worst = h.loc[h["on_time"].idxmin()]
    _title(fig, f"{mode}es are least punctual on weekday afternoons",
           f"Share of {mode.lower()} departures on time, by weekday and hour. "
           f"Lowest: {WEEKDAYS[int(worst['weekday']) - 1]} {int(worst['hour']):02d}:00, {worst['on_time']:.0%}.")
    _source(fig)
    _save(fig, "heatmap_weekday_hour")


def delay_along_route() -> None:
    p = read("by_progress")
    fig, ax = plt.subplots(figsize=(9, 4.4))
    fig.subplots_adjust(top=0.8, bottom=0.15, left=0.09, right=0.8)
    for mode in MODE_ORDER:
        d = p[p["mode"] == mode]
        if d.empty:
            continue
        x = (d["progress_decile"] + 0.5) * 10
        ax.plot(x, d["mean_delay_s"] / 60, color=MODE_COLOURS[mode], lw=2.2, marker="o", ms=4)
        ax.text(x.iloc[-1] + 2, d["mean_delay_s"].iloc[-1] / 60, mode, color=MODE_COLOURS[mode], va="center", fontsize=9)
    ax.set_xlim(0, 100)
    ax.set_xlabel("How far along the trip (% of stops)")
    ax.set_ylabel("Mean delay (minutes)")
    _title(fig, "Delays build up along the route, and the timetable's slack wins some back",
           "Mean departure delay by position on the trip, from the first stop to the last.")
    _source(fig)
    _save(fig, "delay_along_route")


def daily_punctuality() -> None:
    d = read("daily")
    d = d[d["mode"] == "Bus"].copy()
    d["service_date"] = pd.to_datetime(d["service_date"])
    w = read("weather_daily")
    w["service_date"] = pd.to_datetime(w["service_date"])
    d = d[d["hours_available"] >= 18].merge(w, on="service_date", how="left")
    # Reindex to every day so days KoDa lacks show as gaps rather than straight lines
    d = d.set_index("service_date").reindex(pd.date_range(d["service_date"].min(), d["service_date"].max()))
    fig, (ax, ax2) = plt.subplots(2, 1, figsize=(10, 5.4), sharex=True, gridspec_kw={"height_ratios": [3, 1]})
    fig.subplots_adjust(top=0.84, bottom=0.1, left=0.08, right=0.97, hspace=0.08)
    ax.plot(d.index, d["on_time"] * 100, color=SERIES[0], lw=1, marker="o", ms=2.5)
    snowy = d["snow_depth_m"] >= 0.1
    ax.scatter(d.index[snowy], d.loc[snowy, "on_time"] * 100, s=28, color=BAD, zorder=3,
               label="10 cm or more of snow on the ground")
    ax.set_ylabel("Buses on time (%)")
    ax.legend(loc="lower left", fontsize=9)
    ax2.fill_between(w["service_date"], w["snow_depth_m"] * 100, color=SERIES[6], alpha=0.8, lw=0)
    ax2.set_ylabel("Snow depth (cm)")
    ax2.set_xlim(d.index.min(), d.index.max())
    _title(fig, "A snowy fortnight in January was the worst stretch of the year",
           "Share of bus departures on time each day, with snow on the ground in central Stockholm below.")
    _source(fig, "Weather: Open-Meteo. Days KoDa only partly covers are left out.")
    _save(fig, "daily_punctuality")


def weather_effects() -> None:
    e = pd.read_csv(PROCESSED / "weather_effects.csv")
    e = e[e["mode"] == "Bus"].iloc[::-1]
    fig, ax = plt.subplots(figsize=(9, 3.8))
    fig.subplots_adjust(top=0.76, bottom=0.17, left=0.3, right=0.96)
    y = np.arange(len(e))
    colours = [BAD if h < 0 else (GOOD if l > 0 else MUTED) for l, h in zip(e["low"], e["high"])]
    ax.hlines(y, e["low"], e["high"], color=colours, lw=2.5)
    ax.scatter(e["pp"], y, color=colours, s=40, zorder=3)
    ax.axvline(0, color=AXIS, lw=1)
    ax.set_yticks(y, e["effect"])
    ax.set_xlabel("Change in buses on time (percentage points), with 95% interval")
    ax.grid(axis="x")
    ax.grid(axis="y", visible=False)
    _title(fig, "Snow on the ground is what hurts buses, not rain",
           "Regression of daily bus punctuality on weather, with weekday and month effects.")
    _source(fig, "Weather: Open-Meteo.")
    _save(fig, "weather_effects")


MAP_LON, MAP_LAT = (17.82, 18.2), (59.25, 59.42)
# Stretches used by at least this many trips in the year, so a handful of odd trips cannot top the list
MIN_TRAVERSALS = 2000


def _mercator(lon, lat):
    """Longitude and latitude to Web Mercator metres, to sit on map tiles."""
    lon, lat = np.asarray(lon, float), np.asarray(lat, float)
    r = 6378137.0
    return np.radians(lon) * r, np.log(np.tan(np.pi / 4 + np.radians(lat) / 2)) * r


def worst_segments(top: int = 12) -> pd.DataFrame:
    """Short urban stretches where buses lose the most time in the rush hour.

    Long motorway stretches between distant stops gain delay simply because they
    are long, so only stretches under 1.2 km count.
    """
    s = read("segments")
    s = s[(s["mode"] == "Bus") & s["rush_gain_s"].notna() & (s["distance_m"] < 1200) & (s["traversals"] >= MIN_TRAVERSALS)]
    s = s[s["from_lat"].between(*MAP_LAT) & s["from_lon"].between(*MAP_LON)]
    s = s.sort_values("rush_gain_s", ascending=False)
    # Different lines can use different stop ids for the same pair of stops: keep the worst
    return s.drop_duplicates(["from_name", "to_name"])


def hotspots_map(top: int = 12) -> None:
    import contextily as cx

    s = read("segments")
    s = s[(s["mode"] == "Bus") & s["from_lat"].between(59.15, 59.55) & s["from_lon"].between(17.6, 18.4)]
    worst = worst_segments(top)
    bad = worst[worst["rush_gain_s"] >= worst["rush_gain_s"].quantile(0.85)]

    def lines(df):
        x0, y0 = _mercator(df["from_lon"], df["from_lat"])
        x1, y1 = _mercator(df["to_lon"], df["to_lat"])
        return np.stack([np.c_[x0, y0], np.c_[x1, y1]], axis=1)

    fig, ax = plt.subplots(figsize=(9, 9.6))
    fig.subplots_adjust(top=0.9, bottom=0.05, left=0.02, right=0.98)
    (xmin, xmax), (ymin, ymax) = _mercator(MAP_LON, MAP_LAT)
    ax.set_xlim(xmin, xmax)
    ax.set_ylim(ymin, ymax)
    cx.add_basemap(ax, source=cx.providers.Esri.WorldGrayCanvas, zoom=12, attribution=False)
    ax.add_collection(LineCollection(lines(s), colors="#9b9a92", linewidths=0.5, alpha=0.6, zorder=2))
    norm = plt.Normalize(bad["rush_gain_s"].min(), bad["rush_gain_s"].quantile(0.95))
    cmap = LinearSegmentedColormap.from_list("gain", [SERIES[3], SERIES[1], BAD])
    ax.add_collection(LineCollection(lines(bad), colors=cmap(norm(bad["rush_gain_s"])), linewidths=3, zorder=3))
    mx, my = _mercator((worst["from_lon"] + worst["to_lon"]) / 2, (worst["from_lat"] + worst["to_lat"]) / 2)
    for i, (x, y) in enumerate(zip(mx[:top], my[:top]), 1):
        ax.scatter(x, y, s=170, color=INK, zorder=4, edgecolor="white", linewidth=1)
        ax.text(x, y, str(i), color="white", fontsize=7.5, fontweight="bold", ha="center", va="center", zorder=5)
    ax.axis("off")
    _title(fig, "Where buses lose time in the rush hour",
           f"The 15% of short stretches (under 1.2 km) where buses fall furthest behind, weekdays 07-09 and 16-18.\n"
           f"Numbers mark the {top} worst, listed in the README. Grey: every other bus stretch.")
    _source(fig, "Basemap: Esri, HERE, Garmin, © OpenStreetMap contributors.")
    _save(fig, "hotspots_map")
    worst.head(top)[["from_name", "to_name", "lines", "distance_m", "scheduled_s", "rush_gain_s", "offpeak_gain_s",
                     "weekend_gain_s", "traversals"]].to_csv(PROCESSED / "worst_segments.csv", index=False)


def worst_lines(n: int = 12) -> None:
    lines = read("lines")
    bus = lines[(lines["mode"] == "Bus") & (lines["trips"] >= 2000)].sort_values("on_time")
    shown = pd.concat([bus.head(n), bus.tail(5)])
    fig, ax = plt.subplots(figsize=(9, 6))
    fig.subplots_adjust(top=0.85, bottom=0.1, left=0.12, right=0.95)
    y = np.arange(len(shown))[::-1]
    colours = [BAD] * n + [GOOD] * 5
    ax.barh(y, shown["on_time"] * 100, color=colours, height=0.65)
    for yi, v in zip(y, shown["on_time"] * 100):
        ax.text(v + 0.8, yi, f"{v:.0f}%", va="center", fontsize=8.5, color=INK_2)
    ax.set_yticks(y, [f"Bus {l}" for l in shown["line"]])
    ax.set_xlim(0, 100)
    ax.set_xlabel("Departures on time (%)")
    ax.grid(axis="x")
    ax.grid(axis="y", visible=False)
    _title(fig, f"The {n} least and 5 most punctual bus lines",
           "Lines with at least 2,000 trips in the year.")
    _source(fig)
    _save(fig, "bus_lines")


def model_comparison() -> None:
    s = pd.read_csv(PROCESSED / "test_scores.csv", index_col=0).sort_values("mae_s", ascending=False)
    fig, ax = plt.subplots(figsize=(9, 4.2))
    fig.subplots_adjust(top=0.78, bottom=0.15, left=0.22, right=0.95)
    y = np.arange(len(s))
    ax.barh(y, s["mae_s"], color=[PREDICTOR_COLOURS[i] for i in s.index], height=0.62)
    ax.errorbar(s["mae_s"], y, xerr=[s["mae_s"] - s["mae_low"], s["mae_high"] - s["mae_s"]], fmt="none",
                ecolor=INK_2, capsize=3, lw=1)
    for yi, v in zip(y, s["mae_s"]):
        ax.text(v + s["mae_s"].max() * 0.015, yi + 0.22, f"{v:.0f} s", fontsize=9, color=INK_2)
    ax.set_yticks(y, s.index)
    ax.set_xlabel("Mean absolute error of the predicted delay (seconds), with 95% interval")
    ax.grid(axis="x")
    ax.grid(axis="y", visible=False)
    best = s["vs_sl"].idxmax()
    _title(fig, "History makes SL's live predictions better",
           f"Error on {int(pd.read_csv(PROCESSED / 'mae_by_horizon.csv')['questions'].sum()):,} live questions, "
           f"February to September 2026. {best}: {s.loc[best, 'vs_sl']:.0%} below SL's own prediction.")
    _source(fig)
    _save(fig, "model_comparison")


def mae_by_horizon() -> None:
    h = pd.read_csv(PROCESSED / "mae_by_horizon.csv", index_col=0)
    fig, ax = plt.subplots(figsize=(9, 4.4))
    fig.subplots_adjust(top=0.8, bottom=0.15, left=0.09, right=0.8)
    x = np.arange(len(h))
    for name, colour in PREDICTOR_COLOURS.items():
        if name == "Timetable":
            continue
        ax.plot(x, h[name], color=colour, lw=2.2, marker="o", ms=4)
        ax.text(x[-1] + 0.1, h[name].iloc[-1], name, color=colour, va="center", fontsize=9)
    ax.set_xticks(x, h.index)
    ax.set_xlabel("Stops ahead of the vehicle")
    ax.set_ylabel("Mean absolute error (s)")
    ax.set_ylim(0, None)
    _title(fig, "The further ahead, the more history helps", "Error by how many stops ahead the target stop is.")
    _source(fig)
    _save(fig, "mae_by_horizon")


def feature_importance() -> None:
    fi = pd.read_csv(PROCESSED / "feature_importance.csv")
    fi = fi[fi["model"] == "SL + history"].groupby("feature")["gain"].mean()
    fi = (fi / fi.sum()).sort_values().tail(12)
    labels = {
        "sl_prediction_s": "SL's prediction", "sl_change_s": "SL's predicted change", "origin_delay_s": "Current delay",
        "delay_trend_s": "Delay trend (last 3 stops)", "elapsed_s": "Time since last stop",
        "next_overdue_s": "Overdue at next stop", "stops_ahead": "Stops ahead", "minutes_ahead": "Scheduled minutes ahead",
        "origin_progress": "Position on trip", "n_stops": "Stops on trip", "minute_of_day": "Time of day",
        "weekday": "Weekday", "holiday": "Holiday", "prev_delay_s": "Previous vehicle's delay at the stop",
        "prev_gain_s": "Delay the previous vehicle gained", "prev_age_min": "Minutes since previous vehicle",
        "temperature_2m": "Temperature", "precipitation": "Precipitation", "snowfall": "Snowfall",
        "snow_depth": "Snow depth", "mode": "Mode", "route_dir": "Route and direction",
    }
    fig, ax = plt.subplots(figsize=(9, 4.8))
    fig.subplots_adjust(top=0.82, bottom=0.12, left=0.33, right=0.95)
    ax.barh([labels.get(i, i) for i in fi.index], fi * 100, color=SERIES[2], height=0.65)
    ax.set_xlabel("Share of total gain (%)")
    ax.grid(axis="x")
    ax.grid(axis="y", visible=False)
    _title(fig, "What the correction model looks at", "LightGBM gain importance, averaged over the monthly models.")
    _source(fig)
    _save(fig, "feature_importance")


def main() -> None:
    for chart in [punctuality_by_mode, heatmap_weekday_hour, delay_along_route, daily_punctuality, weather_effects,
                  hotspots_map, worst_lines, model_comparison, mae_by_horizon, feature_importance]:
        try:
            chart()
            print("drew", chart.__name__)
        except FileNotFoundError as e:
            print(f"skipped {chart.__name__}: {e}")


if __name__ == "__main__":
    main()
