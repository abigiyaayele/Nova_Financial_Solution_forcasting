"""Charts for the report. One style, one colour per meaning."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

BLUE, ORANGE, GREY = "#257de0", "#f47230", "#c2c2c2"
INK, MUTED, GRID = "#191919", "#666666", "#e7e7e7"
plt.rcParams.update({
    "font.size": 10, "text.color": INK, "axes.labelcolor": MUTED, "xtick.color": MUTED,
    "ytick.color": MUTED, "axes.edgecolor": GREY, "axes.spines.top": False,
    "axes.spines.right": False, "axes.grid": True, "grid.color": GRID, "axes.axisbelow": True,
    "axes.titlelocation": "left", "axes.titlesize": 12, "axes.titleweight": "bold",
    "legend.frameon": False, "savefig.dpi": 160, "savefig.bbox": "tight",
})

NAMES = {
    "last_month": "Last month's volatility", "last_week": "Last week's volatility",
    "har": "Linear, prices only", "har_news": "Linear, prices + news",
    "trees_price": "Trees, prices only", "trees_news": "Trees, prices + news",
    "ridge_price": "Linear, prices only", "ridge_news": "Linear, prices + news",
}


def _save(figure: plt.Figure, folder: Path, name: str) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    figure.savefig(folder / f"{name}.png")
    plt.close(figure)


def coverage(counts: pd.DataFrame, folder: Path) -> None:
    """Why a day without news can be missing data."""
    figure, axes = plt.subplots(1, 2, figsize=(9, 3.2), sharey=True)
    for axis, ticker, note in zip(axes, ("AAPL", "MRK"),
                                  ("file starts in 2020, not used", "covered every year"),
                                  strict=True):
        axis.bar(counts.columns, counts.loc[ticker], color=BLUE, width=0.7)
        axis.set_title(f"{ticker}: {note}")
        axis.grid(axis="x", visible=False)
    axes[0].set_ylabel("Articles in the file")
    _save(figure, folder, "news_coverage")


def market_trend(market: pd.Series, folder: Path) -> None:
    wealth = (1 + market).cumprod()
    figure, axes = plt.subplots(2, 1, figsize=(9, 5), sharex=True, height_ratios=[2, 1])
    axes[0].plot(wealth, color=BLUE, linewidth=1.5)
    axes[0].set_yscale("log", base=2)
    axes[0].yaxis.set_major_formatter(lambda value, _: f"${value:g}")
    axes[0].set_title("Value of $1 held equally in the 60 stocks")
    axes[1].plot(100 * market.rolling(22).std() * np.sqrt(252), color=BLUE, linewidth=1.2)
    axes[1].set_title("Yearly volatility over the past month, %")
    _save(figure, folder, "market_trend")


def seasonality(weekday: pd.DataFrame, folder: Path) -> None:
    figure, axes = plt.subplots(1, 3, figsize=(10, 3))
    shown = {"return": ("Average return, basis points", 1e4 * weekday["return"]),
             "variance": ("Volatility against average, %", 100 * (np.exp(
                 (weekday["log_variance"] - weekday["log_variance"].mean()) / 2) - 1)),
             "articles": ("Company articles per day", weekday["articles"])}
    for axis, (title, values) in zip(axes, shown.values(), strict=True):
        axis.bar(range(len(values)), values, color=BLUE, width=0.65)
        axis.set_xticks(range(len(values)), values.index)
        axis.axhline(0, color=GREY, linewidth=1)
        axis.set_title(title, fontsize=10)
        axis.grid(axis="x", visible=False)
    figure.tight_layout()
    _save(figure, folder, "seasonality")


def sentiment_timing(table: pd.DataFrame, folder: Path) -> None:
    labels = {"same_day": "Same day\n(price may move first)",
              "next_day": "Next day\n(includes the overnight jump)",
              "next_open_to_close": "Next open to close\n(could be traded)"}
    figure, axis = plt.subplots(figsize=(8.5, 3.8))
    for offset, signal, color, name in ((-0.1, "finbert", BLUE, "FinBERT"),
                                        (0.1, "vader", ORANGE, "VADER")):
        rows = table[table["signal"] == signal].set_index("timing").loc[list(labels)]
        axis.errorbar(np.arange(3) + offset, rows["mean"], fmt="o", color=color, label=name,
                      yerr=[rows["mean"] - rows["low"], rows["high"] - rows["mean"]],
                      markersize=8, linewidth=2)
    axis.axhline(0, color=INK, linewidth=1)
    axis.set_xticks(range(3), labels.values())
    axis.set_xlim(-0.5, 2.5)
    axis.set_ylabel("Rank correlation with returns")
    axis.set_title("Headline tone follows prices more than it predicts them")
    axis.grid(axis="x", visible=False)
    axis.legend()
    _save(figure, folder, "sentiment_timing")


def volatility_models(scores: pd.DataFrame, folder: Path) -> None:
    order = ["last_week", "last_month", "har", "har_news", "trees_price", "trees_news"]
    values = scores.loc[order[::-1], "qlike"]
    colors = [BLUE if "news" in name else GREY for name in values.index]
    figure, axis = plt.subplots(figsize=(8, 3.4))
    axis.barh([NAMES[name] for name in values.index], values, color=colors, height=0.65)
    for row, value in enumerate(values):
        axis.text(value, row, f" {value:.3f}", va="center")
    axis.set_title("Error of next-week volatility forecasts, 2015 to June 2020")
    axis.set_xlabel("QLIKE loss (lower is better). Blue models read the news.")
    axis.grid(axis="y", visible=False)
    _save(figure, folder, "volatility_models")


def forecast_example(actual: pd.Series, forecast: pd.Series, ticker: str, folder: Path) -> None:
    figure, axis = plt.subplots(figsize=(9, 3.4))
    axis.plot(actual, color=GREY, linewidth=1.5, label="What happened")
    axis.plot(forecast, color=BLUE, linewidth=1.8, label="Forecast made before the week")
    axis.set_yscale("log")
    axis.set_yticks([10, 20, 40, 80, 160], ["10%", "20%", "40%", "80%", "160%"])
    axis.minorticks_off()
    axis.set_title(f"{ticker}: next-week volatility, yearly rate")
    axis.legend()
    _save(figure, folder, "forecast_example")


def loss_limit_breaches(by_year: pd.DataFrame, level: float, folder: Path) -> None:
    figure, axis = plt.subplots(figsize=(8.5, 3.4))
    years = np.arange(len(by_year))
    for offset, method, color, name in ((-0.2, "past_year", GREY, "Past year of returns"),
                                        (0.2, "volatility_forecast", BLUE, "Volatility forecast")):
        axis.bar(years + offset, 100 * by_year[f"{method}_{level}"], width=0.37, color=color,
                 label=name)
    axis.axhline(100 * level, color=INK, linewidth=1.2, linestyle="--",
                 label=f"Intended ({level:.0%})")
    axis.set_xticks(years, by_year.index)
    axis.set_ylabel("Days beyond the limit, %")
    axis.set_title(f"How often losses passed the {level:.0%} daily limit")
    axis.grid(axis="x", visible=False)
    axis.legend(ncols=3, loc="upper left")
    axis.set_ylim(top=axis.get_ylim()[1] * 1.2)
    _save(figure, folder, "loss_limit_breaches")


def drivers(importance: pd.Series, news_features: list[str], folder: Path) -> None:
    top = importance.nlargest(12)[::-1]
    figure, axis = plt.subplots(figsize=(8, 4))
    axis.barh(top.index, top, height=0.65,
              color=[BLUE if name in news_features else GREY for name in top.index])
    axis.set_title("What moves the tree model's volatility forecast")
    axis.set_xlabel("Average size of effect on log variance (SHAP). Blue is news.")
    axis.grid(axis="y", visible=False)
    _save(figure, folder, "drivers")
