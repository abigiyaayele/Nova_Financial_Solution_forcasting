"""Load daily prices, check them, and line them up on one calendar."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

FIELDS = ["open", "high", "low", "close", "adj_close", "volume"]


def read_prices(path: Path, start: str, end: str) -> pd.DataFrame:
    """Load one stock, oldest day first."""
    frame = pd.read_csv(path).rename(columns=lambda c: c.strip().lower().replace(" ", "_"))
    absent = {"date", *FIELDS} - set(frame.columns)
    if absent:
        raise ValueError(f"{path.name} is missing columns: {sorted(absent)}")
    frame["date"] = pd.to_datetime(frame["date"])
    frame = frame.drop_duplicates("date").set_index("date").sort_index()
    return frame.loc[start:end, FIELDS].astype(float)  # type: ignore[misc]


def invalid_rows(prices: pd.DataFrame, tolerance: float = 1e-3) -> pd.Series:
    """Flag days with gaps, non-positive values, or a high/low that cannot be right."""
    body = prices[["open", "close"]]
    return (
        prices[FIELDS].isna().any(axis=1)
        | (prices[["open", "high", "low", "close", "adj_close", "volume"]] <= 0).any(axis=1)
        | (prices["high"] < body.max(axis=1) - tolerance)
        | (prices["low"] > body.min(axis=1) + tolerance)
    )


def load_panel(folder: Path, candidates: list[str], size: int, start: str, end: str,
               min_sessions: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Take the first `size` candidates with complete prices.

    Returns the long price table and one quality record per stock examined.
    """
    kept: list[pd.DataFrame] = []
    checks: list[dict] = []
    for ticker in candidates:
        path = folder / f"{ticker}.csv"
        if len(kept) == size:
            break
        if not path.exists():
            checks.append({"ticker": ticker, "sessions": 0, "removed_rows": 0, "used": False})
            continue
        prices = read_prices(path, start, end)
        bad = invalid_rows(prices)
        clean = prices[~bad]
        used = len(clean) >= min_sessions
        checks.append({"ticker": ticker, "sessions": len(clean), "removed_rows": int(bad.sum()),
                       "used": used})
        if used:
            kept.append(clean.assign(ticker=ticker))
    if len(kept) < size:
        raise ValueError(f"Only {len(kept)} of {size} stocks have complete prices")
    panel = pd.concat(kept).reset_index().set_index(["ticker", "date"]).sort_index()

    # A day on which few stocks traded is an error in the source, not a session.
    traded = panel.groupby("date").size()
    sessions = traded.index[traded >= 0.5 * size]
    panel = panel[panel.index.get_level_values("date").isin(sessions)]
    return panel, pd.DataFrame(checks)


def add_returns(panel: pd.DataFrame) -> pd.DataFrame:
    """Add the returns and the daily variance that the forecasts use."""
    panel = panel.copy()
    log_adjusted = np.log(panel["adj_close"])
    panel["ret_close"] = log_adjusted.groupby(level="ticker").diff()
    panel["ret_intraday"] = np.log(panel["close"] / panel["open"])
    panel["ret_overnight"] = panel["ret_close"] - panel["ret_intraday"]
    panel["variance"] = garman_klass(panel)
    return panel


def garman_klass(prices: pd.DataFrame) -> pd.Series:
    """Daily variance from open, high, low and close (Garman and Klass, 1980).

    It is far less noisy than a squared daily return. The floor keeps the
    logarithm finite on the rare day when the price hardly moved.
    """
    spread = np.log(prices["high"] / prices["low"]) ** 2
    body = np.log(prices["close"] / prices["open"]) ** 2
    return (0.5 * spread - (2 * np.log(2) - 1) * body).clip(lower=1e-6)
