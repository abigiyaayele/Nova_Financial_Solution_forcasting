"""Build the two clean tables that every later step reads: prices and news."""

from __future__ import annotations

import json
import logging

import pandas as pd

from nova import download, news, prices, sentiment
from nova.config import Config

log = logging.getLogger(__name__)


def build_dataset(config: Config) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Download, clean and validate the data, then save it as Parquet."""
    data, universe = config["data"], config["universe"]
    raw = config.data_dir / "raw"
    path = download.download_news(f"{data['base_url']}/{data['news_path']}",
                                  data["news_bytes"], raw / "news.csv")
    source = news.read_news(path, data["news_rows"])
    articles = news.mark_roundups(source)
    first, last = pd.Timestamp(data["start"]).year, pd.Timestamp(data["end"]).year
    coverage = news.coverage_by_year(articles)
    # Some candidates have incomplete prices, so fetch more than are needed.
    candidates = news.rank_candidates(coverage, universe, first, last)[: universe["size"] * 3 // 2]
    download.download_prices(f"{data['base_url']}/{data['prices_path']}", candidates,
                             raw / "prices")
    panel, checks = prices.load_panel(raw / "prices", candidates, universe["size"],
                                      data["start"], data["end"], universe["min_sessions"])
    panel = prices.add_returns(panel)

    tickers = panel.index.unique("ticker")
    selected = articles[articles["ticker"].isin(tickers)].reset_index(drop=True)
    selected = sentiment.add_signals(selected)
    selected["vader"] = sentiment.vader_scores(selected["headline"])
    # Only stories about one company feed the forecasts, so only those are scored.
    settings, single = config["sentiment"], ~selected["roundup"]
    selected["finbert"] = float("nan")
    selected.loc[single, "finbert"] = sentiment.finbert_scores(
        selected.loc[single, "headline"], settings["finbert_url"], config.data_dir / "finbert",
        settings["batch_size"], settings["max_tokens"])

    processed = config.data_dir / "processed"
    processed.mkdir(parents=True, exist_ok=True)
    panel.to_parquet(processed / "prices.parquet")
    selected.to_parquet(processed / "news.parquet")
    quality = {
        "news_rows": len(source),
        "news_tickers": int(source["ticker"].nunique()),
        "news_publishers": int(source["publisher"].nunique()),
        "share_with_time": float(source["has_time"].mean()),
        "repeats_removed": len(source) - len(articles),
        "tickers_covered_every_year": len(
            news.rank_candidates(coverage, universe, first, last)),
        "universe": sorted(tickers),
        "universe_articles": len(selected),
        "universe_roundup_share": float(selected["roundup"].mean()),
        "price_rows": len(panel),
        "price_rows_removed": int(checks.loc[checks["used"], "removed_rows"].sum()),
        "stocks_rejected_for_prices": checks.loc[~checks["used"], "ticker"].tolist(),
        "first_session": str(panel.index.get_level_values("date").min().date()),
        "last_session": str(panel.index.get_level_values("date").max().date()),
    }
    config.reports_dir.mkdir(exist_ok=True)
    (config.reports_dir / "data_quality.json").write_text(json.dumps(quality, indent=2) + "\n")
    log.info("Dataset ready: %d stocks, %d articles", len(tickers), len(selected))
    return panel, selected
