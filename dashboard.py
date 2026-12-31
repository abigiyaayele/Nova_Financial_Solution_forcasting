"""Interactive view of the finished results. Start it with `make dashboard`."""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import streamlit as st

from nova import cli
from nova.config import Config, load_config
from nova.figures import BLUE, GREY, NAMES

YEARLY = 100 * np.sqrt(252)


@st.cache_data
def load(folder: str) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Features, forecasts and headlines saved by the pipeline."""
    names = ("features", "forecasts", "news")
    features, forecasts, news = (pd.read_parquet(f"{folder}/{name}.parquet") for name in names)
    return features, forecasts, news


def stock_page(config: Config) -> None:
    features, forecasts, news = load(str(config.data_dir / "processed"))
    ticker = st.selectbox("Stock", sorted(features.index.unique("ticker")))
    latest = cli.show_forecast(config, [ticker]).iloc[0]
    session = features.index.get_level_values("session").max()
    st.caption(f"Forecast for the session of {session:%d %B %Y}, the first after the data ends")
    columns = st.columns(3)
    columns[0].metric("Next-week volatility (yearly rate)", f"{latest['volatility_pct']:.0f}%")
    columns[1].metric("Loss passed 1 day in 20", f"{latest['loss_limit_5%']:.1f}%")
    columns[2].metric("Loss passed 1 day in 100", f"{latest['loss_limit_1%']:.1f}%")

    chart = pd.DataFrame({
        "What happened": YEARLY * np.exp(features["target_log_var"] / 2),
        "Forecast": YEARLY * np.sqrt(forecasts["variance"]),
    }).xs(ticker, level="ticker").dropna()
    years = st.slider("Years", 2013, 2020, (2018, 2020))
    st.subheader("Next-week volatility, %")
    st.line_chart(chart.loc[str(years[0]):str(years[1])], color=[GREY, BLUE])

    st.subheader("Latest headlines about this company")
    rows = news[(news["ticker"] == ticker) & ~news["roundup"]].nlargest(15, "date")
    shown = rows.assign(date=rows["date"].dt.date)[["date", "headline", "finbert"]]
    st.dataframe(shown.rename(columns={"finbert": "tone (-1 to 1)"}).round(2),
                 hide_index=True, width="stretch")


def results_page(config: Config) -> None:
    results = json.loads((config.reports_dir / "results.json").read_text())
    st.subheader("Does news improve the volatility forecast?")
    tests = pd.DataFrame(results["volatility"]["tests"])
    st.dataframe(pd.DataFrame({
        "Forecast": tests["model"].map(NAMES), "Compared with": tests["against"].map(NAMES),
        "Change in error, %": tests["change_pct"].round(2),
        "95% range": [f"{a:.2f} to {b:.2f}" for a, b in
                      zip(tests["low_pct"], tests["high_pct"], strict=True)],
        "p, adjusted": tests["p_adjusted"].map(
            lambda p: "below 0.0001" if p < 0.0001 else f"{p:.4f}")}),
        hide_index=True, width="stretch")
    st.caption("A negative change means a smaller error. Test period: 2015 to June 2020.")
    for name in ("volatility_models", "sentiment_timing", "loss_limit_breaches", "drivers"):
        st.image(str(config.reports_dir / "figures" / f"{name}.png"))


def main() -> None:
    st.set_page_config(page_title="Nova risk forecasts", layout="wide")
    st.title("Nova: news and stock risk")
    st.caption("Historical research on 2010 to 2020 data. Not investment advice.")
    config = load_config()
    if not (config.models_dir / "volatility.joblib").exists():
        st.info("Run `make pipeline` first to create the forecasts.")
        return
    stock, results = st.tabs(["Stock", "Results"])
    with stock:
        stock_page(config)
    with results:
        results_page(config)


main()
