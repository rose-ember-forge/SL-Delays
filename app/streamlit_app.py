"""Dashboard for SL punctuality: where and when vehicles run late, and how well delays can be predicted.

Run with::

    streamlit run app/streamlit_app.py
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import pydeck as pdk
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
PROCESSED = ROOT / "data" / "processed"

SERIES = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#4a3aa7", "#e34948"]
GRID = "#e1e0d9"
MODE_ORDER = ["Metro", "Tram and light rail", "Commuter rail", "Bus", "Ferry"]
MODE_COLOURS = dict(zip(MODE_ORDER, SERIES))
WEEKDAYS = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
PERIODS = {"Weekday rush (07-09, 16-18)": "rush_gain_s", "Weekday off-peak": "offpeak_gain_s",
           "Weekend": "weekend_gain_s", "All": "mean_gain_s"}

st.set_page_config(page_title="SL delays", layout="wide")


@st.cache_data
def load(name: str) -> pd.DataFrame:
    path = PROCESSED / name
    return pd.read_csv(path) if path.suffix == ".csv" else pd.read_parquet(path)


def style(fig: go.Figure, height: int = 400) -> go.Figure:
    fig.update_layout(height=height, margin=dict(l=10, r=10, t=30, b=10), plot_bgcolor="rgba(0,0,0,0)",
                      legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0, title=None))
    fig.update_yaxes(gridcolor=GRID, zeroline=False)
    fig.update_xaxes(showgrid=False)
    return fig


st.title("Why is my SL bus late?")
st.caption("Every departure on Stockholm's public transport, October 2025 to September 2026, "
           "from SL's real-time feed archived by Trafiklab (KoDa). On time = between 1 minute early and 3 minutes late.")

summary = load("mode_summary.parquet").set_index("mode").reindex(MODE_ORDER).dropna(subset=["on_time"])
cols = st.columns(len(summary))
for col, (mode, row) in zip(cols, summary.iterrows()):
    col.metric(f"{mode}: on time", f"{row['on_time']:.0%}", f"{row['mean_delay_s'] / 60:.1f} min mean delay",
               delta_color="off", delta_arrow="off")

tab_map, tab_when, tab_lines, tab_weather, tab_model = st.tabs(
    ["Where", "When", "Lines", "Weather", "Predicting delays"]
)

with tab_map:
    st.subheader("Where vehicles lose time")
    st.write("Each stretch between two consecutive stops, coloured by how much further behind schedule the "
             "vehicle falls on it on average (time standing at stops left out).")
    segments = load("segments.parquet")
    c1, c2, c3 = st.columns(3)
    options = [m for m in MODE_ORDER if m in set(segments["mode"])]
    mode = c1.selectbox("Mode", options, index=options.index("Bus") if "Bus" in options else 0)
    period = c2.selectbox("When", list(PERIODS))
    threshold = c3.slider("Show stretches losing at least (s)", 0, 120, 20, step=5)
    col = PERIODS[period]
    seg = segments[(segments["mode"] == mode) & segments[col].notna()].copy()
    seg["gain"] = seg[col].round(0)
    short = st.checkbox("Only short, busy stretches (under 1.2 km, 2,000+ trips a year)", value=True,
                        help="Long stretches between distant stops lose time just by being long.")
    shown = seg[seg["gain"] >= threshold].copy()
    if short:
        shown = shown[(shown["distance_m"] < 1200) & (shown["traversals"] >= 2000)]
    top = shown["gain"].quantile(0.95) if len(shown) else 1
    shown["colour"] = [
        [235, int(200 - 150 * min(g / max(top, 1), 1)), 52, 220] for g in shown["gain"]
    ]
    layers = [
        pdk.Layer("LineLayer", seg, get_source_position=["from_lon", "from_lat"],
                  get_target_position=["to_lon", "to_lat"], get_color=[150, 150, 145, 90], get_width=1),
        pdk.Layer("LineLayer", shown, get_source_position=["from_lon", "from_lat"],
                  get_target_position=["to_lon", "to_lat"], get_color="colour", get_width=4, pickable=True),
    ]
    st.pydeck_chart(pdk.Deck(
        layers=layers,
        initial_view_state=pdk.ViewState(latitude=59.33, longitude=18.05, zoom=10.5),
        map_style="light",
        tooltip={"text": "{from_name} → {to_name}\nLines {lines}\nLoses {gain} s on average\n{traversals} trips"},
    ))
    st.dataframe(
        shown.sort_values("gain", ascending=False)[["from_name", "to_name", "lines", "gain", "traversals"]]
        .rename(columns={"from_name": "From", "to_name": "To", "lines": "Lines", "gain": "Seconds lost",
                         "traversals": "Trips"}).head(50),
        hide_index=True, use_container_width=True,
    )

with tab_when:
    st.subheader("When vehicles run late")
    h = load("by_weekday_hour.parquet")
    mode_w = st.selectbox("Mode ", [m for m in MODE_ORDER if m in set(h["mode"])], index=0, key="when_mode")
    grid = (h[(h["mode"] == mode_w) & h["hour"].between(5, 23)]
            .pivot(index="weekday", columns="hour", values="on_time").reindex(range(1, 8)) * 100)
    fig = px.imshow(grid, x=[f"{c:02d}" for c in grid.columns], y=WEEKDAYS, color_continuous_scale="RdYlGn",
                    labels=dict(x="Scheduled hour", y="", color="On time (%)"), aspect="auto")
    st.plotly_chart(style(fig, 360), use_container_width=True)
    daily = load("daily.parquet")
    daily = daily[daily["hours_available"] >= 18]
    fig = px.line(daily, x="service_date", y=daily["on_time"] * 100, color="mode", color_discrete_map=MODE_COLOURS,
                  labels={"y": "On time (%)", "service_date": ""})
    st.plotly_chart(style(fig), use_container_width=True)

with tab_lines:
    st.subheader("Every line")
    lines = load("lines.parquet")
    line_modes = [x for x in MODE_ORDER if x in set(lines["mode"])]
    m = st.selectbox("Mode  ", line_modes, index=line_modes.index("Bus") if "Bus" in line_modes else 0,
                     key="lines_mode")
    min_trips = st.slider("Minimum trips in the year", 0, 10000, 1000, step=500)
    t = lines[(lines["mode"] == m) & (lines["trips"] >= min_trips)].sort_values("on_time")
    st.dataframe(
        t.assign(on_time=t["on_time"] * 100, late=t["late"] * 100, mean_delay_min=t["mean_delay_s"] / 60,
                 p90_delay_min=t["p90_delay_s"] / 60)[
            ["line", "trips", "on_time", "late", "mean_delay_min", "p90_delay_min", "cancelled_trips"]]
        .rename(columns={"line": "Line", "trips": "Trips", "on_time": "On time (%)", "late": "Over 3 min late (%)",
                         "mean_delay_min": "Mean delay (min)", "p90_delay_min": "90th percentile delay (min)",
                         "cancelled_trips": "Cancelled trips"}),
        hide_index=True, use_container_width=True,
        column_config={c: st.column_config.NumberColumn(format="%.1f") for c in
                       ["On time (%)", "Over 3 min late (%)", "Mean delay (min)", "90th percentile delay (min)"]},
    )

with tab_weather:
    st.subheader("Weather and punctuality")
    effects = load("weather_effects.csv")
    w = load("weather_daily.parquet")
    d = load("daily.parquet")
    d = d[d["hours_available"] >= 18].assign(service_date=lambda x: pd.to_datetime(x["service_date"]))
    d = d.merge(w.assign(service_date=pd.to_datetime(w["service_date"])), on="service_date")
    mode_x = st.selectbox("Mode   ", ["Bus", "Tram and light rail", "Commuter rail", "Metro"], key="weather_mode")
    dd = d[d["mode"] == mode_x]
    fig = px.scatter(dd, x=dd["snow_depth_m"] * 100, y=dd["on_time"] * 100, color="temperature",
                     color_continuous_scale="RdBu_r",
                     labels={"x": "Snow on the ground (cm)", "y": "On time (%)", "temperature": "°C"},
                     hover_data={"service_date": True})
    st.plotly_chart(style(fig), use_container_width=True)
    st.write("Effect on the daily on-time share, holding weekday and month fixed (linear regression, 95% intervals):")
    st.dataframe(effects[effects["mode"] == mode_x][["effect", "pp", "low", "high", "p_value"]]
                 .rename(columns={"effect": "", "pp": "Percentage points", "low": "Low", "high": "High",
                                  "p_value": "p-value"}).round(3), hide_index=True)

with tab_model:
    st.subheader("Can a year of history improve SL's live predictions?")
    st.write("Each question: a vehicle is between two stops. How late will it be at a stop further along? "
             "Scored on live questions SL answered in real time, February to September 2026.")
    scores = load("test_scores.csv").rename(columns={"Unnamed: 0": "Predictor"})
    # Best at the top: plotly draws the first row at the bottom
    scores = scores.sort_values("mae_s", ascending=False)
    fig = px.bar(scores, x="mae_s", y="Predictor", orientation="h", error_x=scores["mae_high"] - scores["mae_s"],
                 labels={"mae_s": "Mean absolute error (s)", "Predictor": ""})
    fig.update_traces(marker_color=SERIES[0])
    st.plotly_chart(style(fig, 320), use_container_width=True)
    horizon = load("mae_by_horizon.csv").set_index("stops_ahead").drop(columns=["questions", "Timetable"])
    fig = px.line(horizon, markers=True, labels={"value": "Mean absolute error (s)", "stops_ahead": "Stops ahead",
                                                  "variable": ""})
    st.plotly_chart(style(fig), use_container_width=True)
