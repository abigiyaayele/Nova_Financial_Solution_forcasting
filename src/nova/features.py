"""Features that were known before each session opened, and what they forecast.

One rule prevents look-ahead: the row for session `s` uses prices up to the
previous session's close and news dated on an earlier calendar day than `s`.
Most headlines have no time, so news dated `s` may have appeared after the open.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from pandas.tseries.holiday import USFederalHolidayCalendar
from pandas.tseries.offsets import CustomBusinessDay

from nova import indicators

PRICE_FEATURES = [
    "var_day", "var_week", "var_month", "market_var_day", "market_var_week",
    "ret_1", "ret_5", "ret_21", "overnight_1", "rsi", "macd", "bollinger", "volume_ratio",
]
HAR_FEATURES = PRICE_FEATURES[:5]
NEWS_FEATURES = [
    "articles_1", "articles_5", "articles_unusual", "roundups_1", "sentiment_1", "sentiment_5",
    "sentiment_strength", "action_1", "action_5", "results_1", "scheduled_1",
]
NEWS_GROUPS = {
    "volume": ["articles_1", "articles_5", "articles_unusual", "roundups_1"],
    "tone": ["sentiment_1", "sentiment_5", "sentiment_strength"],
    "events": ["action_1", "action_5", "results_1", "scheduled_1"],
}


def wide(panel: pd.DataFrame, column: str) -> pd.DataFrame:
    """One column of the panel with sessions as rows and stocks as columns."""
    return panel[column].unstack("ticker")


def next_session(last: pd.Timestamp) -> pd.Timestamp:
    """The next weekday that is not a US federal holiday."""
    return last + CustomBusinessDay(calendar=USFederalHolidayCalendar())


def assign_session(dates: pd.Series, sessions: pd.DatetimeIndex, same_day: bool) -> pd.Series:
    """The first session on or after each date, or strictly after it.

    Weekend news belongs to Monday either way. Dates past the last session give
    a missing value.
    """
    position = sessions.searchsorted(dates, side="left" if same_day else "right")
    padded = sessions.append(pd.DatetimeIndex([pd.NaT]))
    return pd.Series(padded[np.minimum(position, len(sessions))], index=dates.index)


def price_features(panel: pd.DataFrame, sessions: pd.DatetimeIndex) -> dict[str, pd.DataFrame]:
    """Price history up to the previous close."""
    variance, close = wide(panel, "variance"), wide(panel, "adj_close")
    returns, volume = wide(panel, "ret_close"), wide(panel, "volume")
    market = np.log(variance).mean(axis=1)

    def spread(series: pd.Series) -> pd.DataFrame:
        return pd.DataFrame({ticker: series for ticker in close.columns})

    known = {
        "var_day": np.log(variance),
        "var_week": np.log(variance.rolling(5, min_periods=4).mean()),
        "var_month": np.log(variance.rolling(22, min_periods=20).mean()),
        "market_var_day": spread(market),
        "market_var_week": spread(market.rolling(5).mean()),
        "ret_1": returns,
        "ret_5": returns.rolling(5, min_periods=4).sum(),
        "ret_21": returns.rolling(21, min_periods=19).sum(),
        "overnight_1": wide(panel, "ret_overnight"),
        "rsi": indicators.rsi(close),
        "macd": indicators.macd_histogram(close),
        "bollinger": indicators.bollinger_position(close),
        "volume_ratio": np.log(volume / volume.rolling(20, min_periods=18).mean()),
    }
    return {name: values.reindex(sessions).shift(1) for name, values in known.items()}


def news_features(news: pd.DataFrame, sessions: pd.DatetimeIndex, tickers: pd.Index,
                  model: str = "finbert") -> dict[str, pd.DataFrame]:
    """News since the previous session began, up to the day before each session."""
    news = news.assign(session=assign_session(news["date"], sessions, same_day=False))
    news = news.dropna(subset="session")
    single = news[~news["roundup"]]

    def total(rows: pd.DataFrame, column: str | None = None) -> pd.DataFrame:
        groups = rows.groupby(["session", "ticker"])
        values = groups.size() if column is None else groups[column].sum()
        return values.unstack("ticker").reindex(index=sessions, columns=tickers).fillna(0.0)

    count, tone = total(single), total(single, model)
    strength = total(single.assign(size=single[model].abs()), "size")
    action = total(single, "action")
    week, week_tone = count.rolling(5, min_periods=1).sum(), tone.rolling(5, min_periods=1).sum()
    usual = count.rolling(60, min_periods=20).mean() * 5
    return {
        "articles_1": np.log1p(count),
        "articles_5": np.log1p(week),
        "articles_unusual": np.log1p(week) - np.log1p(usual),
        "roundups_1": np.log1p(total(news[news["roundup"]])),
        # Zero stands for "no news" as well as "neutral". The counts tell them apart.
        "sentiment_1": tone / count.clip(lower=1),
        "sentiment_5": week_tone / week.clip(lower=1),
        "sentiment_strength": strength / count.clip(lower=1),
        "action_1": action.clip(-3, 3),
        "action_5": action.rolling(5, min_periods=1).sum().clip(-5, 5),
        "results_1": total(single, "results").clip(upper=1),
        "scheduled_1": total(news, "scheduled").clip(upper=1),
    }


def targets(panel: pd.DataFrame, sessions: pd.DatetimeIndex, horizon: int) -> dict:
    """What is forecast. These values are only known after session `s` opens."""
    variance = wide(panel, "variance").reindex(sessions)
    # Mean variance over sessions s to s + horizon - 1.
    ahead = variance.rolling(horizon, min_periods=horizon).mean().shift(1 - horizon)
    return {
        "target_ret": wide(panel, "ret_intraday").reindex(sessions),
        "target_close_ret": wide(panel, "ret_close").reindex(sessions),
        "target_log_var": np.log(ahead),
    }


def build_features(panel: pd.DataFrame, news: pd.DataFrame, horizon: int) -> pd.DataFrame:
    """One row per stock and session, including the next session to forecast."""
    history = pd.DatetimeIndex(panel.index.unique("date")).sort_values()
    sessions = history.append(pd.DatetimeIndex([next_session(history[-1])])).rename("session")
    tickers = panel.index.unique("ticker")
    parts = {
        **price_features(panel, sessions),
        **news_features(news, sessions, tickers),
        **targets(panel, sessions, horizon),
    }
    table = pd.concat({name: values.stack(future_stack=True) for name, values in parts.items()},
                      axis=1)
    table.index = table.index.set_names(["session", "ticker"])
    return table.dropna(subset=PRICE_FEATURES).sort_index()
