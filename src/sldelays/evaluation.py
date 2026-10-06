"""Is the improvement real? Scores for the test months in ``test_predictions.parquet``.

- **Mean absolute error** of every predictor, overall and by how far ahead the
  target stop is, by mode and by time of day.
- **Bootstrap confidence intervals** for each MAE and its improvement over SL's
  live prediction. Test days are five days apart, so whole days are resampled.
- **Diebold-Mariano tests** on daily mean absolute errors, with the Harvey,
  Leybourne and Newbold small-sample correction.
- **Late warnings**: treating "more than 3 minutes late at my stop" as a yes/no
  question, how often each predictor raises the alarm correctly.

Usage::

    python -m sldelays.evaluation
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

from .build import PROCESSED
from .features import INTERIM

PREDICTORS = {
    "Timetable": "pred_timetable",
    "Persistence": "pred_persistence",
    "History only": "pred_history",
    "SL live prediction": "sl_prediction_s",
    "SL, bias-corrected": "pred_sl_bias",
    "SL + history": "pred_sl_history",
}
REFERENCE = "SL live prediction"
HORIZONS = [0, 2, 5, 10, 20, 30]
LATE_S = 180


def load() -> pd.DataFrame:
    return pd.read_parquet(INTERIM / "test_predictions.parquet")


def daily_loss(df: pd.DataFrame) -> pd.DataFrame:
    err = pd.DataFrame({name: (df[col] - df["delay_s"]).abs() for name, col in PREDICTORS.items()})
    err["service_date"] = df["service_date"].to_numpy()
    return err.groupby("service_date").mean()


def dm_test(loss_a: np.ndarray, loss_b: np.ndarray) -> tuple[float, float]:
    """One-sided Diebold-Mariano test of H0: A is not more accurate than B (HLN-corrected)."""
    d = np.asarray(loss_b, float) - np.asarray(loss_a, float)
    n = len(d)
    var = d.var() / n
    if var <= 0:
        return 0.0, 0.5
    stat = d.mean() / np.sqrt(var) * np.sqrt((n - 1) / n)
    return float(stat), float(stats.t.sf(stat, df=n - 1))


def dm_matrix(loss: pd.DataFrame) -> pd.DataFrame:
    out = pd.DataFrame(np.nan, index=loss.columns, columns=loss.columns)
    for a in loss.columns:
        for b in loss.columns:
            if a != b:
                out.loc[a, b] = dm_test(loss[a].to_numpy(), loss[b].to_numpy())[1]
    return out


def bootstrap(df: pd.DataFrame, n_boot: int = 2000, seed: int = 0) -> pd.DataFrame:
    """95% intervals for MAE and improvement over SL, resampling whole days.

    Days are weighted by their number of questions, so the point estimate equals
    the overall MAE.
    """
    rng = np.random.default_rng(seed)
    err = pd.DataFrame({name: (df[col] - df["delay_s"]).abs() for name, col in PREDICTORS.items()})
    err["service_date"] = df["service_date"].to_numpy()
    sums = err.groupby("service_date").sum()
    counts = err.groupby("service_date").size().to_numpy()
    values = sums.to_numpy()
    idx = rng.integers(0, len(values), size=(n_boot, len(values)))
    boot = values[idx].sum(axis=1) / counts[idx].sum(axis=1)[:, None]
    point = values.sum(axis=0) / counts.sum()
    ref = list(PREDICTORS).index(REFERENCE)
    improvement = 1 - boot / boot[:, [ref]]
    return pd.DataFrame(
        {
            "mae_s": point,
            "mae_low": np.percentile(boot, 2.5, axis=0),
            "mae_high": np.percentile(boot, 97.5, axis=0),
            "vs_sl": 1 - point / point[ref],
            "vs_sl_low": np.percentile(improvement, 2.5, axis=0),
            "vs_sl_high": np.percentile(improvement, 97.5, axis=0),
        },
        index=list(PREDICTORS),
    )


def breakdown(df: pd.DataFrame, by: pd.Series) -> pd.DataFrame:
    err = pd.DataFrame({name: (df[col] - df["delay_s"]).abs() for name, col in PREDICTORS.items()})
    out = err.groupby(by, observed=True).mean()
    out["questions"] = err.groupby(by, observed=True).size()
    return out


def late_warnings(df: pd.DataFrame) -> pd.DataFrame:
    late = df["delay_s"] > LATE_S
    rows = {}
    for name, col in PREDICTORS.items():
        if name == "Timetable":
            continue
        warn = df[col] > LATE_S
        tp = (warn & late).sum()
        precision = tp / max(warn.sum(), 1)
        recall = tp / max(late.sum(), 1)
        rows[name] = {
            "precision": precision,
            "recall": recall,
            "f1": 2 * precision * recall / max(precision + recall, 1e-9),
            "accuracy": (warn == late).mean(),
        }
    out = pd.DataFrame(rows).T
    out.attrs["late_share"] = late.mean()
    return out


def main() -> None:
    df = load()
    print(f"{len(df):,} questions on {df['service_date'].nunique()} days")
    boot = bootstrap(df)
    boot.to_csv(PROCESSED / "test_scores.csv")
    print(boot.round(3))

    loss = daily_loss(df)
    dm = dm_matrix(loss)
    dm.to_csv(PROCESSED / "dm_pvalues.csv")
    print(dm.round(4))

    horizon = pd.cut(df["stops_ahead"], HORIZONS, labels=["1-2", "3-5", "6-10", "11-20", "21-30"])
    breakdown(df, horizon).to_csv(PROCESSED / "mae_by_horizon.csv")
    breakdown(df, df["mode"]).to_csv(PROCESSED / "mae_by_mode.csv")
    breakdown(df, pd.to_datetime(df["query_time"]).dt.hour.rename("hour")).to_csv(PROCESSED / "mae_by_hour.csv")
    breakdown(df, pd.to_datetime(df["service_date"]).dt.to_period("M").astype(str).rename("month")).to_csv(
        PROCESSED / "mae_by_month.csv"
    )
    warnings = late_warnings(df)
    warnings.to_csv(PROCESSED / "late_warnings.csv")
    print(f"late share {warnings.attrs['late_share']:.3f}")
    print(warnings.round(3))
    # A small sample of individual predictions for the notebook
    df.sample(n=min(50_000, len(df)), random_state=0).to_parquet(PROCESSED / "test_sample.parquet", index=False)


if __name__ == "__main__":
    main()
