import numpy as np
import pandas as pd
import pytest

from nova import prices

ROW = {"open": 10.0, "high": 11.0, "low": 9.0, "close": 10.5, "adj_close": 10.0, "volume": 100.0}


def test_invalid_rows_are_found():
    frame = pd.DataFrame([ROW, ROW | {"open": 0.0}, ROW | {"high": 10.0}, ROW | {"low": 10.4},
                          ROW | {"volume": np.nan}])
    assert prices.invalid_rows(frame).tolist() == [False, True, True, True, True]


def test_files_are_sorted_and_checked(tmp_path):
    path = tmp_path / "A.csv"
    path.write_text("date,open,high,low,close,adj close,volume\n"
                    "2015-01-06,1,1,1,1,1,5\n2015-01-05,2,2,2,2,2,5\n2015-01-05,2,2,2,2,2,5\n")
    table = prices.read_prices(path, "2015-01-01", "2015-12-31")
    assert table["open"].tolist() == [2, 1]
    path.write_text("date,open\n2015-01-05,1\n")
    with pytest.raises(ValueError, match="missing columns"):
        prices.read_prices(path, "2015-01-01", "2015-12-31")


def test_stocks_with_short_histories_are_skipped(tmp_path):
    days = pd.bdate_range("2015-01-01", periods=30)
    for ticker, n in (("LONG", 30), ("SHORT", 10)):
        pd.DataFrame([ROW] * n).assign(date=days[:n]).to_csv(tmp_path / f"{ticker}.csv")
    panel, checks = prices.load_panel(tmp_path, ["SHORT", "ABSENT", "LONG"], 1,
                                      "2015-01-01", "2015-12-31", 25)
    assert panel.index.unique("ticker").tolist() == ["LONG"]
    assert checks["used"].tolist() == [False, False, True]
    with pytest.raises(ValueError, match="Only 1 of 2"):
        prices.load_panel(tmp_path, ["SHORT", "LONG"], 2, "2015-01-01", "2015-12-31", 25)


def test_returns_add_up_and_never_cross_stocks(market):
    panel, _ = market
    total = panel["ret_overnight"] + panel["ret_intraday"]
    np.testing.assert_allclose(total.dropna(), panel["ret_close"].dropna())
    # Exactly one missing return per stock: its own first day.
    assert panel["ret_close"].isna().sum() == panel.index.unique("ticker").size


def test_garman_klass_recovers_a_known_variance():
    rng = np.random.default_rng(1)
    paths = np.cumsum(rng.normal(0, 0.02 / np.sqrt(500), (4000, 500)), axis=1)
    frame = pd.DataFrame({"open": 1.0, "close": np.exp(paths[:, -1]),
                          "high": np.exp(paths.max(axis=1).clip(0)),
                          "low": np.exp(paths.min(axis=1).clip(max=0))})
    assert prices.garman_klass(frame).mean() == pytest.approx(0.02**2, rel=0.08)
