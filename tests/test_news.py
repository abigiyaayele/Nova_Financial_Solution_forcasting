import numpy as np
import pandas as pd
import pytest

from nova import news

HEADER = "Date,Article_title,Stock_symbol,Url,Publisher\n"


def write(tmp_path, *rows):
    path = tmp_path / "news.csv"
    path.write_text(HEADER + "\n".join(rows) + "\n")
    return path


def test_times_are_restored_to_new_york_dates(tmp_path):
    path = write(tmp_path,
                 "2020-06-05 06:30:54 UTC,Morning,A,u1,p",    # 10:30 in the original file
                 "2020-05-21 20:30:00 UTC,Late,A,u2,p",       # 00:30 on the 22nd originally
                 "2011-08-29 00:00:00 UTC,Date only,A,u3,p")
    table = news.read_news(path, 3)
    assert table["date"].dt.strftime("%Y-%m-%d").tolist() == [
        "2020-06-05", "2020-05-22", "2011-08-29"]
    assert table["has_time"].tolist() == [True, True, False]
    assert table["hour"].tolist()[:2] == [10, 0]
    assert np.isnan(table["hour"].iloc[2])


def test_html_codes_are_decoded(tmp_path):
    table = news.read_news(write(tmp_path, "2011-01-03 00:00:00 UTC,Keefe &amp; Co,A,u,p"))
    assert table["headline"].iloc[0] == "Keefe & Co"


def test_a_short_or_incomplete_file_is_rejected(tmp_path):
    path = write(tmp_path, "2011-01-03 00:00:00 UTC,Title,A,u,p")
    with pytest.raises(ValueError, match="Expected 2"):
        news.read_news(path, 2)
    with pytest.raises(ValueError, match="without a date"):
        news.read_news(write(tmp_path, "2011-01-03 00:00:00 UTC,Title,,u,p"))


def test_roundups_and_repeats():
    rows = pd.DataFrame({
        "ticker": ["A", "B", "A", "A", "A"],
        "date": pd.Timestamp("2015-01-05"),
        "headline": ["Joint story", "Joint story", "46 Stocks Moving In Friday's Session",
                     "Bank Upgrades A", "Bank Upgrades A"],
        "url": ["u1", "u1", "u2", "u3", "u4"]})
    table = news.mark_roundups(rows)
    assert len(table) == 4
    assert table["roundup"].tolist() == [True, True, True, False]


def test_only_stocks_covered_every_year_are_candidates():
    settings = {"min_articles_per_year": 5, "min_articles_final_year": 2, "exclude": ["FUND"],
                "rank_years": [2010, 2011]}
    coverage = pd.DataFrame(
        {2010: [9, 0, 20, 50, 9], 2011: [9, 0, 20, 50, 9], 2012: [9, 0, 4, 50, 9],
         2013: [3, 400, 9, 50, 3]}, index=["B", "LATE", "GAP", "FUND", "A"])
    assert news.rank_candidates(coverage, settings, 2010, 2013) == ["A", "B"]
