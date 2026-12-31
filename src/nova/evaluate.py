"""Run every forecast comparison on years the models never saw."""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd

from nova import models, risk
from nova.config import Config
from nova.features import HAR_FEATURES, NEWS_GROUPS
from nova.stats import compare_losses, daily_rank_correlation, holm, mean_test, qlike

log = logging.getLogger(__name__)


def session_year(index: pd.Index) -> np.ndarray:
    return index.get_level_values("session").year


def volatility(table: pd.DataFrame, config: Config) -> tuple[dict, pd.DataFrame]:
    """Compare next-week volatility forecasts. Returns results and all forecasts."""
    settings = config["forecast"]
    dev, test, horizon = settings["development_years"], settings["test_years"], settings["horizon"]
    target, chosen = "target_log_var", {}
    forecasts = models.volatility_baselines(table, dev + test)
    for candidate in models.VOLATILITY_MODELS:
        chosen[candidate.name] = models.choose_settings(table, candidate, target, dev, horizon)
        forecasts[candidate.name] = models.walk_forward(
            table, candidate, chosen[candidate.name], target, dev + test, horizon)
        log.info("Volatility model %s done", candidate.name)

    actual = np.exp(table[target].reindex(forecasts.index))
    known = actual.notna()
    forecasts, actual = forecasts[known], actual[known]
    losses = forecasts.apply(lambda column: qlike(actual, column))
    years = session_year(forecasts.index)
    in_test = np.isin(years, test)
    log_error = np.log(forecasts).sub(np.log(actual), axis=0)
    calm = in_test & (years < 2020)
    scores = pd.DataFrame({
        "qlike": losses[in_test].mean(),
        "qlike_before_2020": losses[calm].mean(),
        "log_rmse": np.sqrt((log_error[in_test] ** 2).mean()),
        "qlike_development": losses[~in_test].mean(),
    })
    pairs = [("har", "last_week"), ("har", "last_month"), ("har_news", "har"),
             ("trees_price", "har"), ("trees_news", "trees_price"), ("trees_news", "har")]
    tests = []
    for first, second in pairs:
        result = compare_losses(losses.loc[in_test, first], losses.loc[in_test, second])
        tests.append({"model": first, "against": second,
                      "change_pct": 100 * result["mean"] / losses.loc[in_test, second].mean(),
                      "low_pct": 100 * result["low"] / losses.loc[in_test, second].mean(),
                      "high_pct": 100 * result["high"] / losses.loc[in_test, second].mean(),
                      "p": result["p"]})
    comparison = pd.DataFrame(tests)
    comparison["p_adjusted"] = holm(comparison["p"])
    parts = []
    for group, columns in NEWS_GROUPS.items():
        candidate = models.Candidate(group, models.ridge, HAR_FEATURES + columns, [{}])
        forecast = models.walk_forward(table, candidate, {}, target, test, horizon)
        loss = qlike(actual, forecast).dropna()
        base = losses.loc[loss.index, "har"]
        result = compare_losses(loss, base)
        parts.append({"news_group": group, "change_pct": 100 * result["mean"] / base.mean(),
                      "p": result["p"]})
    # The final model is the best one in the development years, not the test years.
    learned = [c.name for c in models.VOLATILITY_MODELS]
    return {
        "settings": chosen, "selected": str(scores.loc[learned, "qlike_development"].idxmin()),
        "scores": scores, "tests": comparison,
        "news_groups": pd.DataFrame(parts),
        "by_year": losses.groupby(years).mean().rename_axis("year"),
    }, forecasts


def returns(table: pd.DataFrame, config: Config) -> tuple[dict, pd.DataFrame]:
    """Compare next-session open-to-close return forecasts with a forecast of zero."""
    settings = config["forecast"]
    dev, test, horizon = settings["development_years"], settings["test_years"], settings["horizon"]
    target, chosen, columns = "target_ret", {}, {}
    for candidate in models.RETURN_MODELS:
        chosen[candidate.name] = models.choose_settings(table, candidate, target, dev, horizon)
        columns[candidate.name] = models.walk_forward(
            table, candidate, chosen[candidate.name], target, test, horizon)
        log.info("Return model %s done", candidate.name)
    forecasts = pd.DataFrame(columns)
    past_mean = {year: models.split_year(table, year, horizon)[0][target].mean() for year in test}
    forecasts.insert(0, "past_mean", pd.Series(session_year(forecasts.index)).map(
        past_mean).to_numpy())
    actual = table[target].reindex(forecasts.index)
    forecasts, actual = forecasts[actual.notna()], actual.dropna()

    rows = []
    for name in forecasts:
        error, zero = (actual - forecasts[name]) ** 2, actual**2
        moved = actual != 0
        hit = (np.sign(forecasts.loc[moved, name]) == np.sign(actual[moved])).astype(float)
        direction = mean_test(hit.groupby(level="session").mean() - 0.5)
        row = {"model": name, "r2_vs_zero_pct": 100 * (1 - error.sum() / zero.sum()),
               "p_vs_zero": compare_losses(error, zero)["p"],
               "direction_pct": 100 * hit.mean(), "p_direction": direction["p"]}
        if name != "past_mean":
            rank = mean_test(daily_rank_correlation(forecasts[name], actual))
            row |= {"rank_corr": rank["mean"], "rank_low": rank["low"],
                    "rank_high": rank["high"], "p_rank": rank["p"]}
        rows.append(row)
    scores = pd.DataFrame(rows).set_index("model")
    scores["p_rank_adjusted"] = holm(scores["p_rank"].dropna())

    rule = config["backtest"]
    trading = {}
    for name in ("ridge_price", "ridge_news", "trees_price", "trees_news"):
        result = risk.long_short(forecasts[name], actual, rule["names_per_side"],
                                 rule["cost_bps"])
        trading[name] = {
            "gross_sharpe": risk.performance(result["gross"])["sharpe"],
            "net_sharpe": risk.performance(result["net"])["sharpe"],
            "gross_annual": risk.performance(result["gross"])["annual_return"],
            "net_annual": risk.performance(result["net"])["annual_return"],
            "break_even_bps": float(result["gross"].mean() * 1e4 / 2),
            "p_gross": mean_test(result["gross"])["p"],
        }
    return {"settings": chosen, "scores": scores,
            "trading": pd.DataFrame(trading).T}, forecasts


def loss_limits(table: pd.DataFrame, variance: pd.Series, config: Config
                ) -> tuple[dict, pd.DataFrame]:
    """Test one-day loss limits from the volatility forecast against history."""
    levels, first = config["risk"]["levels"], config["forecast"]["test_years"][0]
    actual = table["target_close_ret"].dropna()
    ours = risk.loss_limits(actual.reindex(variance.index), variance, levels, first)
    usual = risk.historical_limits(actual, levels, config["risk"]["history"]).reindex(ours.index)
    rows, yearly = [], {}
    for level in levels:
        both = pd.DataFrame({"r": actual.reindex(ours.index), "ours": ours[level],
                             "usual": usual[level]}).dropna()
        loss = {k: risk.pinball(both["r"], both[k], level) for k in ("ours", "usual")}
        gain = compare_losses(loss["ours"], loss["usual"])
        for name, label in (("ours", "volatility_forecast"), ("usual", "past_year")):
            rows.append({"method": label, **risk.breach_test(both["r"], both[name], level),
                         "loss_change_pct": 100 * gain["mean"] / loss["usual"].mean()
                         if name == "ours" else np.nan,
                         "p_loss": gain["p"] if name == "ours" else np.nan})
            yearly[f"{label}_{level}"] = (both["r"] < both[name]).groupby(
                session_year(both.index)).mean()
    limits = pd.concat({"forecast": ours, "history": usual}, axis=1)
    limits.columns = [f"{name}_{level}" for name, level in limits.columns]
    by_year = pd.DataFrame(yearly).rename_axis("year")
    return {"tests": pd.DataFrame(rows), "by_year": by_year}, limits
