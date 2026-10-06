import numpy as np
import pandas as pd

from sldelays.evaluation import PREDICTORS, bootstrap, dm_test, late_warnings


def fake_predictions(n_days: int = 30, per_day: int = 200, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    n = n_days * per_day
    y = rng.normal(120, 200, n)
    df = pd.DataFrame({
        "service_date": np.repeat(pd.date_range("2026-02-01", periods=n_days, freq="5D"), per_day),
        "delay_s": y,
        "origin_delay_s": y + rng.normal(0, 80, n),
    })
    df["pred_timetable"] = 0.0
    df["pred_persistence"] = df["origin_delay_s"]
    df["sl_prediction_s"] = y + rng.normal(0, 50, n)
    df["pred_sl_bias"] = y + rng.normal(0, 45, n)
    df["pred_history"] = y + rng.normal(0, 70, n)
    df["pred_sl_history"] = y + rng.normal(0, 40, n)
    return df


def test_dm_detects_a_clearly_better_model():
    rng = np.random.default_rng(1)
    worse = rng.normal(10, 1, 50)
    better = worse - 2 + rng.normal(0, 0.5, 50)
    assert dm_test(better, worse)[1] < 0.001
    assert dm_test(worse, better)[1] > 0.99


def test_bootstrap_point_estimate_is_the_overall_mae():
    df = fake_predictions()
    b = bootstrap(df, n_boot=200)
    for name, col in PREDICTORS.items():
        assert np.isclose(b.loc[name, "mae_s"], (df[col] - df["delay_s"]).abs().mean())
        assert b.loc[name, "mae_low"] <= b.loc[name, "mae_s"] <= b.loc[name, "mae_high"]
    assert b.loc["SL live prediction", "vs_sl"] == 0
    assert b.loc["SL + history", "vs_sl"] > 0


def test_late_warnings_are_perfect_for_a_perfect_predictor():
    df = fake_predictions()
    df["pred_sl_history"] = df["delay_s"]
    w = late_warnings(df)
    assert w.loc["SL + history", ["precision", "recall", "accuracy"]].eq(1).all()
