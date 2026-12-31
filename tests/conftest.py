"""A small invented market, so tests need no download."""

from __future__ import annotations

import copy

import numpy as np
import pandas as pd
import pytest

from nova.config import Config, load_config
from nova.prices import add_returns
from nova.sentiment import add_signals

TICKERS = [f"S{i:02d}" for i in range(12)]


def make_market(news_effect: float, seed: int = 0) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Prices and news in which news raises the next session's variance by `news_effect`."""
    rng = np.random.default_rng(seed)
    sessions = pd.bdate_range("2010-01-04", "2016-12-30")
    prices, articles = [], []
    for ticker in TICKERS:
        has_news = rng.random(len(sessions)) < 0.15
        state = np.zeros(len(sessions))
        for i in range(1, len(sessions)):
            state[i] = 0.95 * state[i - 1] + rng.normal(0, 0.15)
            state[i] += news_effect * has_news[i - 1]
        volatility = 0.012 * np.exp((state - state.mean()) / 2)
        steps = rng.normal(0, 1, (len(sessions), 40)) * volatility[:, None] / np.sqrt(40)
        paths = np.cumsum(steps, axis=1)
        close = 50 * np.exp(np.cumsum(paths[:, -1]))
        opening = close / np.exp(paths[:, -1])
        prices.append(pd.DataFrame({
            "ticker": ticker, "date": sessions, "open": opening,
            "high": opening * np.exp(np.maximum(paths.max(axis=1), 0)),
            "low": opening * np.exp(np.minimum(paths.min(axis=1), 0)),
            "close": close, "adj_close": close,
            "volume": rng.integers(1_000_000, 2_000_000, len(sessions)).astype(float)}))
        tone = rng.choice(["Upgrades", "Downgrades"], has_news.sum())
        articles.append(pd.DataFrame({
            "ticker": ticker, "date": sessions[has_news],
            "headline": [f"Bank {word} {ticker} #{i}" for i, word in enumerate(tone)],
            "url": [f"https://example.com/{ticker}/{i}" for i in range(len(tone))],
            "publisher": "Test", "has_time": False, "hour": np.nan, "roundup": False,
            "finbert": np.where(tone == "Upgrades", 0.8, -0.8),
            "vader": np.where(tone == "Upgrades", 0.1, -0.1)}))
    panel = pd.concat(prices).set_index(["ticker", "date"]).sort_index()
    return add_returns(panel), add_signals(pd.concat(articles, ignore_index=True))


@pytest.fixture(scope="session")
def market() -> tuple[pd.DataFrame, pd.DataFrame]:
    return make_market(news_effect=0.5)


@pytest.fixture(scope="session")
def config(tmp_path_factory) -> Config:
    """The real settings, moved to a temporary folder and to the invented years."""
    settings = copy.deepcopy(load_config("configs/default.yaml").settings)
    settings["forecast"] |= {"development_years": [2012, 2013], "test_years": [2014, 2015, 2016]}
    settings["forecast"]["min_stocks"] = 3
    settings["backtest"]["names_per_side"] = 3
    return Config(root=tmp_path_factory.mktemp("project"), settings=settings)
