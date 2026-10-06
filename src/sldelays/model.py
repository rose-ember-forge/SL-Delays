"""Train and test the delay prediction models, month by month.

Two LightGBM models answer the same live questions SL answered:

- **History only** knows what the timetable, the vehicle's own recent delays,
  the previous vehicle on the route and the weather say, but not SL's prediction.
  It is trained on observed questions from every day before the test month.
- **SL + history** also sees SL's live prediction and learns how to correct it.
  It is trained on live questions from the earlier days on which SL's predictions
  were kept (every fifth day).

Benchmarks: SL's own prediction, and two simple baselines:

- **Timetable**: the vehicle will be on time (delay 0), what a printed
  timetable says.
- **Persistence**: the vehicle keeps the delay it had when it left the last stop.
- **SL, bias-corrected**: SL's prediction plus its median error for that many
  stops ahead on the training days.

Validation: January 2026, with models trained on October to December 2025.
Settings and feature sets were chosen there. Test: February to September 2026,
retraining at the start of each month on everything before it.

Usage::

    python -m sldelays.model --validation
    python -m sldelays.model
"""

from __future__ import annotations

import argparse
from datetime import date

import lightgbm as lgb
import numpy as np
import pandas as pd

from .build import PROCESSED, connect
from .features import CATEGORICAL, FEATURES, INTERIM, SL_FEATURES, TARGET, WEATHER, build_questions, prepare_obs

TRAIN_START = date(2025, 10, 1)
VALIDATION = (date(2026, 1, 1), date(2026, 2, 1))
TEST_MONTHS = [date(2026, m, 1) for m in range(2, 11)]
# Sampling keeps each training set to a few million rows
OBSERVED_SHARE = 0.04
LIVE_TEST_SHARE = 0.2
PARAMS = dict(
    objective="l1",  # the error that matters is the absolute one, in seconds
    learning_rate=0.05,
    num_leaves=127,
    min_child_samples=200,
    feature_fraction=0.8,
    bagging_fraction=0.8,
    bagging_freq=1,
    cat_smooth=50,
    verbose=-1,
)
N_ROUNDS = 600
# Validation showed weather adds nothing once the model knows the current delays
# (January 2026: 135.0 s without it, 136.0 s with it), so the final models leave it out.
FINAL_FEATURES = [f for f in FEATURES if f not in WEATHER]
FINAL_SL_FEATURES = [f for f in SL_FEATURES if f not in WEATHER]
OUT_COLUMNS = [
    "service_date", "trip_id", "mode", "route_dir", "origin_sequence", "target_sequence",
    "stops_ahead", "minutes_ahead", "query_time", "origin_delay_s", "delay_s",
    "sl_prediction_s", "pred_timetable", "pred_persistence", "pred_sl_bias", "pred_history", "pred_sl_history",
]


def fit(train: pd.DataFrame, features: list[str], residual: bool = False) -> lgb.Booster:
    """Fit LightGBM; with ``residual`` it learns the error of SL's prediction instead."""
    y = train[TARGET] - train["sl_prediction_s"] if residual else train[TARGET]
    data = lgb.Dataset(train[features], y, categorical_feature=[c for c in CATEGORICAL if c in features])
    return lgb.train(PARAMS, data, num_boost_round=N_ROUNDS)


def predict(model: lgb.Booster, df: pd.DataFrame, features: list[str], residual: bool = False) -> np.ndarray:
    p = model.predict(df[features])
    return df["sl_prediction_s"].to_numpy() + p if residual else p


def add_baselines(df: pd.DataFrame) -> pd.DataFrame:
    df["pred_timetable"] = 0.0
    df["pred_persistence"] = df["origin_delay_s"].astype(float)
    return df


def add_bias_correction(df: pd.DataFrame, live_train: pd.DataFrame) -> pd.DataFrame:
    """SL's prediction shifted by its typical error for that many stops ahead.

    The median error per number of stops ahead, learned on the training days. This
    checks how much of the model's gain a one-line fix to SL's bias would give.
    """
    err = (live_train[TARGET] - live_train["sl_prediction_s"]).groupby(live_train["stops_ahead"]).median()
    df["pred_sl_bias"] = df["sl_prediction_s"] + df["stops_ahead"].map(err).fillna(0)
    return df


def month_questions(con, kind: str, month: date) -> pd.DataFrame:
    """Questions for one calendar month, cached so later months reuse them."""
    path = INTERIM / "questions" / f"{kind}_{month:%Y-%m}.parquet"
    if path.exists():
        return pd.read_parquet(path)
    end = (pd.Timestamp(month) + pd.offsets.MonthBegin(1)).date()
    share = OBSERVED_SHARE if kind == "observed" else LIVE_TEST_SHARE
    df = build_questions(con, kind, month, end, share=share)
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(path, index=False)
    return df


def questions_between(con, kind: str, start: date, end: date) -> pd.DataFrame:
    months = pd.date_range(start, end, freq="MS", inclusive="left").date
    df = pd.concat([month_questions(con, kind, m) for m in months], ignore_index=True)
    for c in CATEGORICAL:  # categories differ between months once concatenated
        df[c] = df[c].astype(str).astype("category")
    return df


def load_month(con, start: date, end: date) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    observed = questions_between(con, "observed", TRAIN_START, start)
    live = questions_between(con, "live", TRAIN_START, start)
    # The training sample of live questions is half the test sample (one in ten against one in five)
    live_train = live[live["sample_key"] == 0].reset_index(drop=True)
    live_test = questions_between(con, "live", start, end)
    return observed, live_train, add_baselines(live_test)


def mae(df: pd.DataFrame, col: str) -> float:
    return float(np.abs(df[TARGET] - df[col]).mean())


def validation() -> pd.DataFrame:
    """Compare feature sets on January 2026."""
    with connect() as con:
        prepare_obs(con)
        observed, live_train, valid = load_month(con, *VALIDATION)
    rows = [(name, mae(valid, col)) for name, col in
            [("Timetable", "pred_timetable"), ("Persistence", "pred_persistence"), ("SL live prediction", "sl_prediction_s")]]
    without = lambda feats, drop: [f for f in feats if f not in drop]  # noqa: E731
    prev = ["prev_delay_s", "prev_gain_s", "prev_age_min"]
    for name, train, feats, residual in [
        ("History only", observed, FEATURES, False),
        ("History only, without previous vehicle", observed, without(FEATURES, prev), False),
        ("History only, without weather", observed, without(FEATURES, WEATHER), False),
        ("SL + history", live_train, SL_FEATURES, True),
        ("SL + history, without previous vehicle", live_train, without(SL_FEATURES, prev), True),
        ("SL + history, without weather", live_train, without(SL_FEATURES, WEATHER), True),
        ("SL + history, trained on observed questions", observed.assign(sl_prediction_s=observed["origin_delay_s"].astype(float), sl_change_s=0.0), SL_FEATURES, True),
    ]:
        model = fit(train, feats, residual)
        valid["p"] = predict(model, valid, feats, residual)
        rows.append((name, mae(valid, "p")))
        print(f"{name}: {rows[-1][1]:.1f}", flush=True)
    out = pd.DataFrame(rows, columns=["model", "mae_s"])
    out["questions"] = len(valid)
    out.to_csv(PROCESSED / "validation.csv", index=False)
    print(out)
    return out


def test() -> pd.DataFrame:
    results, importances = [], []
    with connect() as con:
        prepare_obs(con)
        for start, end in zip(TEST_MONTHS[:-1], TEST_MONTHS[1:]):
            observed, live_train, questions = load_month(con, start, end)
            if questions.empty:
                continue
            history = fit(observed, FINAL_FEATURES)
            sl_history = fit(live_train, FINAL_SL_FEATURES, residual=True)
            questions = add_bias_correction(questions, live_train)
            questions["pred_history"] = predict(history, questions, FINAL_FEATURES)
            questions["pred_sl_history"] = predict(sl_history, questions, FINAL_SL_FEATURES, residual=True)
            results.append(questions[OUT_COLUMNS])
            for name, model, feats in [("History only", history, FINAL_FEATURES),
                                       ("SL + history", sl_history, FINAL_SL_FEATURES)]:
                importances.append(pd.DataFrame(
                    {"model": name, "feature": feats, "gain": model.feature_importance("gain"), "month": start}
                ))
            print(
                f"{start:%Y-%m}: observed {len(observed):,} live train {len(live_train):,} test {len(questions):,} | "
                f"persistence {mae(questions, 'pred_persistence'):.1f} SL {mae(questions, 'sl_prediction_s'):.1f} "
                f"history {mae(questions, 'pred_history'):.1f} SL+history {mae(questions, 'pred_sl_history'):.1f}",
                flush=True,
            )
    out = pd.concat(results, ignore_index=True)
    out.to_parquet(INTERIM / "test_predictions.parquet", index=False)
    pd.concat(importances).to_csv(PROCESSED / "feature_importance.csv", index=False)
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--validation", action="store_true")
    args = parser.parse_args()
    validation() if args.validation else test()


if __name__ == "__main__":
    main()
