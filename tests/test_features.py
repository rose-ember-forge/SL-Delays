"""The features of a question must only use what was known when it was asked."""

from datetime import date, datetime, timedelta

import duckdb
import pandas as pd

from sldelays.features import NUMERIC, add_features, observed_questions

# Features computed in SQL; the rest (weather, holiday) are joined on by date and hour
SQL_FEATURES = [f for f in NUMERIC if f not in ("holiday", "temperature_2m", "precipitation", "snowfall", "snow_depth")]

DAY = date(2026, 1, 15)
START = datetime(2026, 1, 15, 8, 0)


def trip(trip_id: str, start: datetime, delays: list[int]) -> list[dict]:
    """A 10-stop trip, two minutes between stops, with the given departure delays."""
    rows = []
    for i, d in enumerate(delays, 1):
        sched = start + timedelta(minutes=2 * (i - 1))
        rows.append(dict(
            service_date=DAY, trip_id=trip_id, route_id="R1", direction_id=0, mode="Bus", stop_sequence=i,
            stop_id=f"S{i}", n_stops=len(delays), scheduled_time=sched,
            observed_time=sched + timedelta(seconds=d), departure_delay_s=d, delay_s=d,
        ))
    return rows


def features_for(obs: pd.DataFrame) -> pd.DataFrame:
    con = duckdb.connect()
    con.register("obs_df", obs)
    con.execute("CREATE TABLE obs AS SELECT * FROM obs_df")
    observed_questions(con, DAY, DAY + timedelta(days=1), share=1.0)
    out = add_features(con)
    return out[out["trip_id"] == "T2"].sort_values("target_sequence").reset_index(drop=True)


def base() -> pd.DataFrame:
    return pd.DataFrame(
        trip("T1", START, [0, 20, 40, 60, 80, 100, 120, 140, 160, 180])     # earlier bus on the route
        + trip("T2", START + timedelta(minutes=10), [30, 30, 60, 60, 90, 90, 120, 150, 150, 180])
    )


def test_future_of_the_trip_does_not_change_features():
    obs = base()
    before = features_for(obs)
    # Leaving the next stop bounds the moment of the question, so change only the stops after it
    later = obs["trip_id"].eq("T2") & obs["stop_sequence"].gt(before["origin_sequence"].iloc[0] + 1)
    obs.loc[later, ["departure_delay_s", "delay_s"]] += 1000
    obs.loc[later, "observed_time"] += pd.Timedelta(seconds=1000)
    after = features_for(obs)
    pd.testing.assert_frame_equal(before[SQL_FEATURES], after[SQL_FEATURES])
    changed = after["target_sequence"] > after["origin_sequence"] + 1
    assert (after["delay_s"] - before["delay_s"])[changed].eq(1000).all()


def test_vehicles_passing_after_the_question_are_ignored():
    obs = base()
    before = features_for(obs)
    # a third bus that reaches the stops only after the question was asked
    late = pd.DataFrame(trip("T3", START + timedelta(minutes=10), [900] * 10))
    after = features_for(pd.concat([obs, late], ignore_index=True))
    pd.testing.assert_frame_equal(before[["prev_delay_s", "prev_gain_s"]], after[["prev_delay_s", "prev_gain_s"]])


def test_previous_vehicle_is_the_earlier_bus():
    f = features_for(base())
    assert f["prev_delay_s"].notna().all()
    assert (f["prev_age_min"] > 0).all()
