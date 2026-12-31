"""Run the whole project: data, analysis, forecasts, report and saved model."""

from __future__ import annotations

import json
import logging

import numpy as np
import pandas as pd

from nova import analysis, evaluate, figures, models, news, sentiment, serve
from nova.config import Config
from nova.dataset import build_dataset
from nova.features import NEWS_FEATURES, build_features

log = logging.getLogger(__name__)
SIGNALS = ["finbert", "vader", "action"]


def plain(value):
    """Convert results to rounded values that JSON can hold."""
    if isinstance(value, pd.DataFrame):
        value = value if isinstance(value.index, pd.RangeIndex) else value.reset_index()
        return [plain(row) for row in value.to_dict("records")]
    if isinstance(value, dict):
        return {str(key): plain(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [plain(item) for item in value]
    if isinstance(value, (float, np.floating)):
        return None if np.isnan(value) else float(f"{value:.5g}")
    return value.item() if isinstance(value, np.generic) else value


def shap_importance(table: pd.DataFrame, settings: dict, year: int, horizon: int) -> pd.Series:
    """Mean absolute SHAP value of each feature in the last test year."""
    candidate = next(c for c in models.VOLATILITY_MODELS if c.name == "trees_news")
    train, test = models.split_year(table, year, horizon)
    model = models.fit(candidate, settings, train, "target_log_var")
    effects = model.predict(test[candidate.features], pred_contrib=True)[:, :-1]
    return pd.Series(np.abs(effects).mean(axis=0), index=candidate.features)


def analyse(panel: pd.DataFrame, articles: pd.DataFrame, config: Config) -> dict:
    """Everything after the data step. Writes the report files and the model."""
    horizon, levels = config["forecast"]["horizon"], config["risk"]["levels"]
    folder = config.reports_dir / "figures"
    table = build_features(panel, articles, horizon)
    season, weekday = analysis.seasonality(panel, articles)
    timing = analysis.sentiment_timing(panel, articles, SIGNALS,
                                       config["forecast"]["min_stocks"])
    volatility, variance = evaluate.volatility(table, config)
    returns, return_forecasts = evaluate.returns(table, config)
    selected = volatility["selected"]
    risk, limits = evaluate.loss_limits(table, variance[selected], config)
    importance = shap_importance(table, volatility["settings"]["trees_news"],
                                 config["forecast"]["test_years"][-1], horizon)

    results = {
        "trend": analysis.trend(panel),
        "seasonality": season,
        "sentiment_benchmark": sentiment.benchmark(articles, ["finbert", "vader"]),
        "sentiment_timing": timing,
        "volatility": volatility, "returns": returns, "risk": risk,
        "drivers": importance.sort_values(ascending=False).to_dict(),
    }
    config.reports_dir.mkdir(exist_ok=True)
    text = json.dumps(plain(results), indent=2)
    (config.reports_dir / "results.json").write_text(text + "\n")

    figures.market_trend(analysis.market_returns(panel), folder)
    figures.seasonality(weekday, folder)
    figures.sentiment_timing(timing, folder)
    figures.volatility_models(volatility["scores"], folder)
    figures.loss_limit_breaches(risk["by_year"], levels[-1], folder)
    figures.drivers(importance, NEWS_FEATURES, folder)
    ticker = articles[~articles["roundup"]]["ticker"].value_counts().index[0]
    yearly = pd.DataFrame({"actual": np.exp(table["target_log_var"]),
                           "forecast": variance[selected]}).dropna()
    yearly = 100 * np.sqrt(252 * yearly.xs(ticker, level="ticker")).loc["2018":]
    figures.forecast_example(yearly["actual"], yearly["forecast"], ticker, folder)

    ratios = table["target_close_ret"] / np.sqrt(variance[selected])
    bundle = serve.train_final(table, selected, volatility["settings"][selected],
                               ratios.dropna(), levels)
    serve.save(bundle, config.models_dir / "volatility.joblib")
    processed = config.data_dir / "processed"
    processed.mkdir(parents=True, exist_ok=True)
    table.to_parquet(processed / "features.parquet")
    pd.concat({"variance": variance[selected].rename("variance").to_frame(), "limit": limits,
               "return": return_forecasts}, axis=1).droplevel(0, axis=1).to_parquet(
                   processed / "forecasts.parquet")
    log.info("Results saved in %s", config.reports_dir)
    return results


def run(config: Config) -> dict:
    """Build the dataset, then analyse it."""
    panel, articles = build_dataset(config)
    source = news.read_news(config.data_dir / "raw" / "news.csv", config["data"]["news_rows"])
    figures.coverage(news.coverage_by_year(source), config.reports_dir / "figures")
    return analyse(panel, articles, config)
