"""Command line: `nova run`, `nova analyse` and `nova forecast`."""

from __future__ import annotations

import argparse
import logging
import sys

import pandas as pd

from nova import serve
from nova.config import Config, load_config
from nova.pipeline import analyse, run


def show_forecast(config: Config, tickers: list[str]) -> pd.DataFrame:
    """Forecast the session after the last one in the data, from the saved model."""
    bundle = serve.load(config.models_dir / "volatility.joblib")
    table = pd.read_parquet(config.data_dir / "processed" / "features.parquet")
    latest = table.loc[[table.index.get_level_values("session").max()]]
    known = latest.index.get_level_values("ticker")
    unknown = sorted(set(tickers) - set(known))
    if unknown:
        raise ValueError(f"No forecast for {', '.join(unknown)}. Choose from: {' '.join(known)}")
    rows = latest[known.isin(tickers)] if tickers else latest
    return serve.forecast(bundle, rows).round(2)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="nova", description=__doc__)
    parser.add_argument("--config", default="configs/default.yaml")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("run", help="download the data and run every step")
    commands.add_parser("analyse", help="repeat the analysis on data already prepared")
    forecast = commands.add_parser("forecast", help="forecast risk from the saved model")
    forecast.add_argument("tickers", nargs="*", type=str.upper, help="default: every stock")
    options = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%H:%M:%S")
    try:
        config = load_config(options.config)
        if options.command == "run":
            run(config)
        elif options.command == "analyse":
            processed = config.data_dir / "processed"
            analyse(pd.read_parquet(processed / "prices.parquet"),
                    pd.read_parquet(processed / "news.parquet"), config)
        else:
            print(show_forecast(config, options.tickers).to_string())
    except (FileNotFoundError, ValueError) as error:
        print(f"Error: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
