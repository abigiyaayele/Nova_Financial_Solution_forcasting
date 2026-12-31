"""Describe the market: trend, seasonality, and how sentiment lines up with returns."""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
import statsmodels.api as sm
from statsmodels.tsa.stattools import adfuller

from nova.features import assign_session, wide
from nova.risk import performance
from nova.stats import daily_rank_correlation, holm, mean_test

WEEKDAYS = ["Mon", "Tue", "Wed", "Thu", "Fri"]


def market_returns(panel: pd.DataFrame) -> pd.Series:
    """Simple daily return of an equal holding in every stock."""
    return np.expm1(wide(panel, "ret_close")).mean(axis=1).iloc[1:].rename("market")


def trend(panel: pd.DataFrame) -> dict:
    """Growth and risk of the group, and unit-root tests on its price and returns."""
    market = market_returns(panel)
    level = np.log1p(market).cumsum()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        p_level = adfuller(level, regression="ct", autolag="AIC")[1]
        p_return = adfuller(market, autolag="AIC")[1]
    return {**performance(market), "annual_volatility": float(market.std() * np.sqrt(252)),
            "unit_root_p_price": float(p_level), "unit_root_p_return": float(p_return)}


def calendar_effect(series: pd.Series, groups: pd.Series, lags: int = 10) -> float:
    """P-value for "every group has the same mean", allowing for correlated days."""
    dummies = pd.get_dummies(groups, drop_first=True, dtype=float).to_numpy()
    fit = sm.OLS(series.to_numpy(), sm.add_constant(dummies)).fit(
        cov_type="HAC", cov_kwds={"maxlags": lags})
    return float(fit.wald_test(np.eye(dummies.shape[1] + 1)[1:], scalar=True).pvalue)


def seasonality(panel: pd.DataFrame, news: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Weekday and month effects in returns, volatility and news volume."""
    sessions = pd.DatetimeIndex(panel.index.unique("date")).sort_values()
    single = news[~news["roundup"]]
    daily = pd.DataFrame({
        "return": market_returns(panel),
        "log_variance": np.log(wide(panel, "variance")).mean(axis=1),
        "articles": single.groupby("date").size().reindex(sessions).fillna(0),
    }).dropna()
    tests, weekday = [], {}
    dates = pd.DatetimeIndex(daily.index)
    for name in daily:
        weekday[name] = daily[name].groupby(dates.day_of_week).mean()
        for period, groups in (("weekday", dates.day_of_week), ("month", dates.month)):
            tests.append({"measure": name, "period": period,
                          "p": calendar_effect(daily[name], pd.Series(groups))})
    table = pd.DataFrame(tests)
    table["p_adjusted"] = holm(table["p"])
    means = pd.DataFrame(weekday)
    means.index = pd.Index(WEEKDAYS, name="weekday")
    return table, means


def sentiment_timing(panel: pd.DataFrame, news: pd.DataFrame, signals: list[str],
                     min_stocks: int = 10) -> pd.DataFrame:
    """Rank correlation between news tone and three differently timed returns.

    Only the last one could be traded. The first includes stories written about
    a price move after it happened, and the second includes the overnight jump
    that follows results published after the close.
    """
    sessions = pd.DatetimeIndex(panel.index.unique("date")).sort_values()
    single = news[~news["roundup"]]
    outcomes = {
        "same_day": (True, "ret_close"),
        "next_day": (False, "ret_close"),
        "next_open_to_close": (False, "ret_intraday"),
    }
    rows = []
    for timing, (same_day, column) in outcomes.items():
        session = assign_session(single["date"], sessions, same_day)
        returns = panel[column].rename_axis(["ticker", "session"]).swaplevel()
        for signal in signals:
            tone = single.assign(session=session).dropna(subset="session")
            tone = tone.groupby(["session", "ticker"])[signal].mean()
            daily = daily_rank_correlation(tone, returns.reindex(tone.index), min_stocks)
            rows.append({"timing": timing, "signal": signal, **mean_test(daily)})
    table = pd.DataFrame(rows)
    table["p_adjusted"] = holm(table["p"])
    return table
