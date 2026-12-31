import numpy as np
import pandas as pd
import pytest

from nova import indicators
from nova.features import (
    HAR_FEATURES,
    NEWS_FEATURES,
    PRICE_FEATURES,
    assign_session,
    build_features,
    next_session,
)

FEATURES = PRICE_FEATURES + NEWS_FEATURES


def test_news_is_assigned_to_a_later_session():
    sessions = pd.DatetimeIndex(["2015-01-02", "2015-01-05", "2015-01-06"])   # Fri, Mon, Tue
    dates = pd.Series(pd.to_datetime(["2015-01-02", "2015-01-03", "2015-01-05", "2015-01-06"]))
    later = assign_session(dates, sessions, same_day=False)
    assert later.iloc[:3].tolist() == [sessions[1], sessions[1], sessions[2]]
    assert pd.isna(later.iloc[3])
    same = assign_session(dates, sessions, same_day=True)
    assert same.tolist() == [sessions[0], sessions[1], sessions[1], sessions[2]]


def test_features_do_not_use_the_forecast_day_or_later(market):
    """Changing prices and news from day `s` onward must not change row `s`."""
    panel, news = market
    before = build_features(panel, news, 5)
    cut = pd.Timestamp("2014-06-10")
    panel, news = panel.copy(), news.copy()
    late = panel.index.get_level_values("date") >= cut
    panel.loc[late] = panel.loc[late].abs() * 3 + 1
    news.loc[news["date"] >= cut, "finbert"] = -0.99
    extra = news[news["date"] >= cut].assign(headline="Another story", action=1)
    after = build_features(panel, pd.concat([news, extra], ignore_index=True), 5)

    def upto(table):
        return table.loc[table.index.get_level_values("session") <= cut, FEATURES]

    pd.testing.assert_frame_equal(upto(before), upto(after))
    # The change does reach the next session, so the check above is able to fail.
    row = (cut + pd.offsets.BDay(1), "S00")
    assert not np.allclose(before.loc[row, HAR_FEATURES], after.loc[row, HAR_FEATURES])


def test_targets_start_on_the_forecast_day(market):
    panel, news = market
    table = build_features(panel, news, 5)
    days = panel.index.unique("date").sort_values()
    start = days.get_loc(pd.Timestamp("2014-06-10"))
    row, stock = table.loc[(days[start], "S03")], panel.loc["S03"]
    assert row["target_ret"] == pytest.approx(stock["ret_intraday"].iloc[start])
    window = stock["variance"].iloc[start : start + 5]
    assert row["target_log_var"] == pytest.approx(np.log(window.mean()))
    assert row["var_day"] == pytest.approx(np.log(stock["variance"].iloc[start - 1]))


def test_the_next_session_has_features_but_no_target(market):
    table = build_features(*market, 5)
    last = table.loc[pd.Timestamp("2017-01-03")]     # 2 January 2017 was a holiday
    assert len(last) == 12
    assert last[FEATURES].notna().all(axis=None)
    assert last[["target_ret", "target_log_var"]].isna().all(axis=None)


def test_next_session_skips_weekends_and_holidays():
    assert next_session(pd.Timestamp("2020-06-11")) == pd.Timestamp("2020-06-12")
    assert next_session(pd.Timestamp("2020-07-02")) == pd.Timestamp("2020-07-06")


def test_indicators_on_simple_prices():
    rising = pd.DataFrame({"A": np.linspace(10, 20, 60)})
    assert indicators.rsi(rising).iloc[-1, 0] == pytest.approx(100)
    alternating = pd.DataFrame({"A": [10.0, 11.0] * 100})
    assert indicators.rsi(alternating).iloc[-1, 0] == pytest.approx(50, abs=4)
    turning_up = pd.DataFrame({"A": [10.0] * 40 + list(np.linspace(10, 12, 10))})
    assert indicators.macd_histogram(turning_up).iloc[-1, 0] > 0
    assert indicators.bollinger_position(rising).iloc[-1, 0] == pytest.approx(1.6, abs=0.1)
