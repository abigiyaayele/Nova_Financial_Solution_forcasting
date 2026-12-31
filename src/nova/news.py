"""Clean the headline file and choose stocks with continuous coverage."""

from __future__ import annotations

import html
import logging
from pathlib import Path

import pandas as pd

log = logging.getLogger(__name__)

COLUMNS = {"Date": "published", "Article_title": "headline", "Stock_symbol": "ticker",
           "Url": "url", "Publisher": "publisher"}


def read_news(path: Path, expected_rows: int | None = None) -> pd.DataFrame:
    """Load the headlines and give each its New York calendar date.

    The public copy shifted times the wrong way. A headline stamped
    10:30:54-04:00 in the original file reads 06:30:54 UTC here, when the true
    value is 14:30:54 UTC. Adding four hours recovers the New York time. Rows
    at exactly midnight never had a time, so their date is already right.
    """
    raw = pd.read_csv(path, usecols=list(COLUMNS), dtype=str, nrows=expected_rows)
    news = raw.rename(columns=COLUMNS)
    if expected_rows is not None and len(news) != expected_rows:
        raise ValueError(f"Expected {expected_rows:,} news rows, found {len(news):,}")
    if news[["published", "headline", "ticker"]].isna().any(axis=None):
        raise ValueError("The news file has rows without a date, headline or ticker")

    news["headline"] = news["headline"].map(html.unescape).str.strip()
    stamp = pd.to_datetime(news["published"].str.removesuffix(" UTC"), format="%Y-%m-%d %H:%M:%S")
    news["has_time"] = stamp != stamp.dt.normalize()
    local = stamp.where(~news["has_time"], stamp + pd.Timedelta(hours=4))
    news["date"] = local.dt.normalize()
    news["hour"] = local.dt.hour.where(news["has_time"])
    return news.drop(columns="published")


def mark_roundups(news: pd.DataFrame) -> pd.DataFrame:
    """Drop repeats and flag stories that were filed under several stocks.

    A list such as "46 Stocks Moving In Friday's Session" says little about any
    one company and usually describes a price move that has already happened.
    """
    news = news.drop_duplicates(["ticker", "date", "headline"]).copy()
    listed = news.groupby("url")["ticker"].transform("nunique") > 1
    pattern = r"\b\d+\s+(?:biggest|stocks?)\b|\bstocks? (?:that|moving|to watch)\b|\bmovers\b"
    news["roundup"] = listed | news["headline"].str.contains(pattern, case=False, regex=True)
    return news.reset_index(drop=True)


def coverage_by_year(news: pd.DataFrame) -> pd.DataFrame:
    """Articles per ticker (rows) and year (columns)."""
    return news.groupby(["ticker", news["date"].dt.year]).size().unstack(fill_value=0)


def rank_candidates(coverage: pd.DataFrame, settings: dict, first: int, last: int) -> list[str]:
    """Tickers covered in every year, most covered first.

    The file keeps only the latest articles of many large companies. AAPL starts
    in 2020, for example, so an earlier day without news is missing data and not
    a quiet day. Requiring articles in every year removes those stocks.
    """
    coverage = coverage.reindex(columns=range(first, last + 1), fill_value=0)
    every_year = coverage.loc[:, first:last - 1].min(axis=1) >= settings["min_articles_per_year"]
    final_year = coverage[last] >= settings["min_articles_final_year"]
    start, end = settings["rank_years"]
    ranking = coverage.loc[every_year & final_year, start:end].sum(axis=1)
    ranking = ranking.drop(settings["exclude"], errors="ignore")
    order = ranking.rename_axis("ticker").reset_index(name="n")
    order = order.sort_values(["n", "ticker"], ascending=[False, True])
    return order["ticker"].tolist()
