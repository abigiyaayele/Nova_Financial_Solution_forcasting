"""Turn volatility forecasts into loss limits, and test a simple trading rule."""

from __future__ import annotations

import numpy as np
import pandas as pd

from nova.stats import mean_test


def loss_limits(returns: pd.Series, variance: pd.Series, levels: list[float],
                first_year: int) -> pd.DataFrame:
    """Value at risk: the return that should be undercut `level` of the time.

    Each return is divided by its forecast volatility. The quantiles of that
    ratio in earlier years, all out-of-sample forecasts, set the limits for the
    next year, so no bell-curve assumption is needed.
    """
    volatility = np.sqrt(variance)
    ratio = (returns / volatility).dropna()
    years = volatility.index.get_level_values("session").year
    parts = []
    for year in sorted(set(years[years >= first_year])):
        past = ratio[ratio.index.get_level_values("session").year < year]
        current = volatility[years == year]
        parts.append(pd.DataFrame({level: current * past.quantile(level) for level in levels}))
    return pd.concat(parts)


def historical_limits(returns: pd.Series, levels: list[float], window: int) -> pd.DataFrame:
    """The usual baseline: quantiles of each stock's own last `window` returns."""
    table = returns.unstack("ticker").sort_index()
    rolling = table.rolling(window, min_periods=int(window * 0.95))
    limits = {level: rolling.quantile(level).shift(1).stack(future_stack=True) for level in levels}
    return pd.DataFrame(limits)


def pinball(returns: pd.Series, limit: pd.Series, level: float) -> pd.Series:
    """Quantile loss, the proper score for a loss limit. Lower is better."""
    gap = returns - limit
    return np.maximum(level * gap, (level - 1) * gap)


def breach_test(returns: pd.Series, limit: pd.Series, level: float) -> dict[str, float]:
    """Share of returns below the limit, tested against the intended level."""
    both = pd.DataFrame({"returns": returns, "limit": limit}).dropna()
    hit = (both["returns"] < both["limit"]).astype(float)
    result = mean_test(hit.groupby(level="session").mean() - level)
    return {"level": level, "breach_rate": float(hit.mean()),
            "low": result["low"] + level, "high": result["high"] + level, "p": result["p"]}


def long_short(signal: pd.Series, returns: pd.Series, names: int, cost_bps: float
               ) -> pd.DataFrame:
    """Each day buy the top-ranked stocks at the open, short the bottom, exit at the close.

    Every position is opened and closed daily, so each side pays two trades.
    """
    table = pd.DataFrame({"signal": signal, "returns": returns}).dropna()
    # The ticker breaks ties, which keeps the result reproducible.
    table = table.reset_index().sort_values(["session", "signal", "ticker"])
    groups = table.groupby("session")["returns"]
    size = groups.size()
    simple = table.assign(returns=np.expm1(table["returns"])).groupby("session")["returns"]
    gross = simple.apply(lambda r: (r.iloc[-names:].mean() - r.iloc[:names].mean()) / 2)
    gross = gross[size >= 2 * names]
    return pd.DataFrame({"gross": gross, "net": gross - 2 * cost_bps / 1e4})


def performance(daily: pd.Series) -> dict[str, float]:
    """Yearly return, Sharpe ratio (no cash rate) and worst fall of daily returns."""
    wealth = (1 + daily).cumprod()
    return {
        "annual_return": float(wealth.iloc[-1] ** (252 / len(daily)) - 1),
        "sharpe": float(daily.mean() / daily.std() * np.sqrt(252)),
        "max_drawdown": float((wealth / wealth.cummax().clip(lower=1) - 1).min()),
    }
