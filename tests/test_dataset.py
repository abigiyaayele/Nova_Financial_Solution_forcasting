"""The data step from raw files to clean tables, with the downloads replaced."""

import json

import numpy as np
import pandas as pd

from nova import dataset


def test_raw_files_become_clean_tables(config, tmp_path, monkeypatch):
    from nova.config import Config

    settings = {**config.settings}
    settings["data"] = settings["data"] | {"start": "2015-01-01", "end": "2016-12-31",
                                           "news_rows": 9}
    settings["universe"] = {"size": 1, "rank_years": [2015, 2015], "min_articles_per_year": 1,
                            "min_articles_final_year": 1, "min_sessions": 400, "exclude": []}
    small = Config(root=tmp_path, settings=settings)

    def fake_news(url, n_bytes, target):
        target.parent.mkdir(parents=True)
        rows = [("2015-03-02", "Bank Upgrades AAA", "AAA", "u1"),
                ("2015-03-02", "Bank Upgrades AAA", "AAA", "u2"),          # repeat
                ("2015-03-03", "20 Biggest Movers From Monday", "AAA", "u3"),
                ("2016-03-02", "Bank Downgrades AAA", "AAA", "u4"),
                ("2016-03-02", "Only this year", "LATE", "u5"),            # no 2015 coverage
                *[("2015-03-02", f"Story {i}", "NOPX", f"n{i}") for i in range(3)],   # no prices
                ("2016-03-02", "Story", "NOPX", "n3")]
        table = pd.DataFrame(rows, columns=["Date", "Article_title", "Stock_symbol", "Url"])
        table.assign(Date=table["Date"] + " 00:00:00 UTC", Publisher="p").to_csv(target)
        return target

    def fake_prices(url, tickers, folder):
        folder.mkdir(parents=True)
        days = pd.bdate_range("2015-01-01", "2016-12-30")
        pd.DataFrame({"date": days, "open": 10.0, "high": 11.0, "low": 9.0, "close": 10.5,
                      "adj close": 10.5, "volume": 5.0}).to_csv(folder / "AAA.csv")
        return ["NOPX"]

    monkeypatch.setattr(dataset.download, "download_news", fake_news)
    monkeypatch.setattr(dataset.download, "download_prices", fake_prices)
    monkeypatch.setattr(dataset.sentiment, "finbert_scores",
                        lambda headlines, *_: np.full(len(headlines), 0.5))
    panel, news = dataset.build_dataset(small)

    assert panel.index.unique("ticker").tolist() == ["AAA"]
    assert news["action"].tolist() == [1, 0, -1]
    assert news["finbert"].isna().tolist() == [False, True, False]    # lists are not scored
    quality = json.loads((small.reports_dir / "data_quality.json").read_text())
    assert quality["repeats_removed"] == 1
    assert quality["stocks_rejected_for_prices"] == ["NOPX"]
    saved = pd.read_parquet(small.data_dir / "processed" / "prices.parquet")
    pd.testing.assert_frame_equal(saved, panel, check_freq=False)
