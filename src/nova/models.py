"""Forecasting models and the year-by-year test that compares them."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from nova.features import HAR_FEATURES, NEWS_FEATURES, PRICE_FEATURES

ALL_FEATURES = PRICE_FEATURES + NEWS_FEATURES
RIDGE_GRID = [{"alpha": a} for a in (1.0, 1e3, 1e5)]
TREE_GRID = [{"num_leaves": leaves, "n_estimators": trees}
             for leaves, trees in ((7, 150), (15, 300), (31, 300))]


def ridge(alpha: float = 1.0):
    return make_pipeline(StandardScaler(), Ridge(alpha=alpha))


def trees(num_leaves: int = 15, n_estimators: int = 300, seed: int = 7) -> lgb.LGBMRegressor:
    return lgb.LGBMRegressor(
        num_leaves=num_leaves, n_estimators=n_estimators, learning_rate=0.03,
        min_child_samples=500, subsample=0.8, subsample_freq=1, colsample_bytree=0.8,
        random_state=seed, deterministic=True, force_row_wise=True, n_jobs=4, verbose=-1)


@dataclass(frozen=True)
class Candidate:
    """A model, the features it may use, and the settings to choose between."""

    name: str
    build: Callable
    features: list[str]
    grid: list[dict]


VOLATILITY_MODELS = [
    Candidate("har", ridge, HAR_FEATURES, [{"alpha": 1.0}]),
    Candidate("har_news", ridge, HAR_FEATURES + NEWS_FEATURES, [{"alpha": 1.0}]),
    Candidate("trees_price", trees, PRICE_FEATURES, TREE_GRID),
    Candidate("trees_news", trees, ALL_FEATURES, TREE_GRID),
]
RETURN_MODELS = [
    Candidate("ridge_price", ridge, PRICE_FEATURES, RIDGE_GRID),
    Candidate("ridge_news", ridge, ALL_FEATURES, RIDGE_GRID),
    Candidate("trees_price", trees, PRICE_FEATURES, TREE_GRID),
    Candidate("trees_news", trees, ALL_FEATURES, TREE_GRID),
]


def split_year(table: pd.DataFrame, year: int, horizon: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Training rows whose target ended before the test year began, and the test year."""
    sessions = table.index.unique("session").sort_values()
    first = sessions.searchsorted(pd.Timestamp(year, 1, 1))
    if first <= horizon:
        raise ValueError(f"No training data before {year}")
    last_train = sessions[first - horizon]
    dates = table.index.get_level_values("session")
    return table[dates <= last_train], table[dates.year == year]


def fit(candidate: Candidate, settings: dict, train: pd.DataFrame, target: str):
    """Fit on rows with a known target, limiting extreme returns to the 0.5% tails."""
    train = train.dropna(subset=target)
    y = train[target]
    if target == "target_ret":
        y = y.clip(*y.quantile([0.005, 0.995]))
    return candidate.build(**settings).fit(train[candidate.features], y)


def walk_forward(table: pd.DataFrame, candidate: Candidate, settings: dict, target: str,
                 years: list[int], horizon: int) -> pd.Series:
    """Refit at the start of each year on everything known by then."""
    parts = []
    for year in years:
        train, test = split_year(table, year, horizon)
        model = fit(candidate, settings, train, target)
        forecast = model.predict(test[candidate.features])
        if target == "target_log_var":
            known = train.dropna(subset=target)
            residual = known[target] - model.predict(known[candidate.features])
            # Half the error variance turns a mean log variance into a mean variance.
            forecast = np.exp(forecast + residual.var() / 2)
        parts.append(pd.Series(forecast, index=test.index))
    return pd.concat(parts).rename(candidate.name)


def choose_settings(table: pd.DataFrame, candidate: Candidate, target: str, years: list[int],
                    horizon: int) -> dict:
    """Pick the settings with the lowest squared error in the development years."""
    if len(candidate.grid) == 1:
        return candidate.grid[0]
    errors = []
    for settings in candidate.grid:
        forecast = walk_forward(table, candidate, settings, target, years, horizon)
        if target == "target_log_var":
            forecast = np.log(forecast)
        errors.append(((forecast - table[target].reindex(forecast.index)) ** 2).mean())
    return candidate.grid[int(np.argmin(errors))]


def volatility_baselines(table: pd.DataFrame, years: list[int]) -> pd.DataFrame:
    """Forecasts that need no model: last week's and last month's variance."""
    rows = table[table.index.get_level_values("session").year.isin(years)]
    return pd.DataFrame({"last_week": np.exp(rows["var_week"]),
                         "last_month": np.exp(rows["var_month"])})
