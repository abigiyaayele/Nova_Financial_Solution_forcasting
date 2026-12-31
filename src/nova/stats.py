"""Accuracy measures and tests that allow for correlated days and stocks."""

from __future__ import annotations

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import stats


def mean_test(daily: pd.Series, lags: int = 10) -> dict[str, float]:
    """Test whether a daily series averages zero, with Newey-West errors.

    Stocks move together, so 60 stocks on one day are not 60 separate results.
    Averaging by day first and then allowing for correlation between nearby
    days avoids overstating the evidence.
    """
    values = daily.dropna()
    fit = sm.OLS(values.to_numpy(), np.ones(len(values))).fit(
        cov_type="HAC", cov_kwds={"maxlags": lags})
    error = float(fit.bse[0])
    mean = float(fit.params[0])
    t = mean / error if error > 0 else 0.0
    return {"mean": mean, "low": mean - 1.96 * error, "high": mean + 1.96 * error,
            "t": t, "p": float(2 * stats.norm.sf(abs(t))), "days": len(values)}


def compare_losses(first: pd.Series, second: pd.Series, lags: int = 10) -> dict[str, float]:
    """Diebold-Mariano test. A negative mean says the first forecast is better."""
    return mean_test((first - second).groupby(level="session").mean(), lags)


def qlike(actual_var: pd.Series, forecast_var: pd.Series) -> pd.Series:
    """Volatility loss that stays reliable when the actual variance is noisy."""
    ratio = actual_var / forecast_var
    return ratio - np.log(ratio) - 1


def daily_rank_correlation(signal: pd.Series, outcome: pd.Series, min_stocks: int = 10
                           ) -> pd.Series:
    """Spearman correlation across stocks, for each session with enough stocks."""
    both = pd.DataFrame({"signal": signal, "outcome": outcome}).dropna()
    ranks = both.groupby(level="session").rank()
    size = ranks.groupby(level="session").size()
    ranks = ranks[size.reindex(ranks.index.get_level_values("session")).to_numpy() >= min_stocks]
    centred = ranks - ranks.groupby(level="session").transform("mean")
    products = pd.DataFrame({
        "xy": centred["signal"] * centred["outcome"],
        "xx": centred["signal"] ** 2, "yy": centred["outcome"] ** 2,
    }).groupby(level="session").sum()
    spread = np.sqrt(products["xx"] * products["yy"])
    return (products["xy"] / spread.where(spread > 0)).dropna()


def holm(p_values: pd.Series) -> pd.Series:
    """Holm's correction for running several tests at once."""
    ordered = p_values.sort_values()
    steps = ordered * np.arange(len(ordered), 0, -1)
    return steps.cummax().clip(upper=1).reindex(p_values.index)
