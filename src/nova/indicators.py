"""Technical indicators. Every function takes prices with dates as rows."""

from __future__ import annotations

import pandas as pd


def rsi(close: pd.DataFrame, window: int = 14) -> pd.DataFrame:
    """Relative Strength Index from 0 to 100, with Wilder's smoothing."""
    change = close.diff()
    smooth = {"alpha": 1 / window, "adjust": False, "min_periods": window}
    gain = change.clip(lower=0).ewm(**smooth).mean()
    loss = (-change.clip(upper=0)).ewm(**smooth).mean()
    return 100 * gain / (gain + loss)


def macd_histogram(close: pd.DataFrame, fast: int = 12, slow: int = 26,
                   signal: int = 9) -> pd.DataFrame:
    """MACD minus its signal line, as a share of the price so stocks compare."""
    line = (close.ewm(span=fast, adjust=False).mean()
            - close.ewm(span=slow, adjust=False, min_periods=slow).mean())
    return (line - line.ewm(span=signal, adjust=False).mean()) / close


def bollinger_position(close: pd.DataFrame, window: int = 20) -> pd.DataFrame:
    """Distance from the moving average, in rolling standard deviations."""
    rolling = close.rolling(window)
    return (close - rolling.mean()) / rolling.std()
