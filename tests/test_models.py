import numpy as np
import pandas as pd
import pytest
from scipy.stats import spearmanr

from nova import evaluate, models, risk, stats
from nova.features import build_features

from .conftest import make_market


def series(values, start="2015-01-01"):
    index = pd.MultiIndex.from_product([pd.bdate_range(start, periods=len(values)), ["A"]],
                                       names=["session", "ticker"])
    return pd.Series(values, index=index, dtype=float)


def test_training_targets_end_before_the_test_year(market):
    table = build_features(*market, 5)
    train, test = models.split_year(table, 2014, 5)
    sessions = table.index.unique("session").sort_values()
    last = sessions.get_loc(train.index.get_level_values("session").max())
    assert sessions[last + 4] < pd.Timestamp("2014-01-01") <= sessions[last + 5]
    assert set(test.index.get_level_values("session").year) == {2014}
    with pytest.raises(ValueError, match="No training data"):
        models.split_year(table, 2010, 5)


def har_with_and_without_news(effect: float) -> dict:
    table = build_features(*make_market(effect, seed=3), 5)
    actual = np.exp(table["target_log_var"].dropna())
    losses = {}
    for candidate in models.VOLATILITY_MODELS[:2]:
        forecast = models.walk_forward(table, candidate, {"alpha": 1.0}, "target_log_var",
                                       [2014, 2015, 2016], 5)
        losses[candidate.name] = stats.qlike(actual, forecast).dropna()
    return stats.compare_losses(losses["har_news"], losses["har"])


def test_the_comparison_finds_a_real_news_effect_and_no_false_one():
    real, absent = har_with_and_without_news(0.5), har_with_and_without_news(0.0)
    assert real["mean"] < 0 and real["p"] < 0.001
    assert not (absent["mean"] < 0 and absent["p"] < 0.01)


def test_qlike_is_lowest_at_the_true_variance():
    actual = pd.Series([1.0, 2.0])
    assert stats.qlike(actual, actual).tolist() == [0, 0]
    assert (stats.qlike(actual, actual * 2) > 0).all()


def test_mean_test_allows_for_correlated_days():
    rng = np.random.default_rng(0)
    values = np.zeros(2000)
    for i in range(1, 2000):
        values[i] = 0.8 * values[i - 1] + rng.normal()
    naive = values.std() / np.sqrt(len(values))
    result = stats.mean_test(pd.Series(values))
    assert (result["high"] - result["low"]) / 3.92 > 1.8 * naive


def test_rank_correlation_matches_scipy():
    rng = np.random.default_rng(2)
    index = pd.MultiIndex.from_product([pd.bdate_range("2015-01-01", periods=2), range(15)],
                                       names=["session", "ticker"])
    a, b = pd.Series(rng.normal(size=30), index), pd.Series(rng.normal(size=30), index)
    ours = stats.daily_rank_correlation(a, b)
    expected = [spearmanr(a.iloc[s], b.iloc[s]).statistic for s in (slice(15), slice(15, 30))]
    np.testing.assert_allclose(ours, expected)
    assert stats.daily_rank_correlation(a.iloc[:5], b.iloc[:5]).empty


def test_holm_correction():
    adjusted = stats.holm(pd.Series([0.01, 0.04, 0.03]))
    np.testing.assert_allclose(adjusted, [0.03, 0.06, 0.06])


def test_loss_limits_use_earlier_years_only():
    returns = series(np.random.default_rng(4).normal(0, 0.01, 520))
    variance = series(np.full(520, 0.01**2))
    limits = risk.loss_limits(returns, variance, [0.05], 2016)
    assert limits.index.get_level_values("session").min().year == 2016
    changed = returns.where(returns.index.get_level_values("session").year == 2015, returns * 50)
    pd.testing.assert_frame_equal(limits, risk.loss_limits(changed, variance, [0.05], 2016))
    test = risk.breach_test(returns, limits[0.05], 0.05)
    assert test["breach_rate"] == pytest.approx(0.05, abs=0.03)


def test_historical_limit_excludes_the_day_itself():
    limits = risk.historical_limits(series([0.01] * 30 + [-0.5]), [0.05], 20)
    assert limits[0.05].iloc[-1] == pytest.approx(0.01)


def test_long_short_profit_and_costs():
    index = pd.MultiIndex.from_product([pd.bdate_range("2015-01-01", periods=3), list("ABCD")],
                                       names=["session", "ticker"])
    returns = pd.Series(np.log([1.02, 1.0, 1.0, 0.98] * 3), index)
    result = risk.long_short(returns, returns, names=1, cost_bps=5)
    np.testing.assert_allclose(result["gross"], 0.02)
    np.testing.assert_allclose(result["net"], 0.02 - 0.001)


def test_worst_fall_includes_a_loss_on_the_first_day():
    assert risk.performance(pd.Series([-0.1, 0.05]))["max_drawdown"] == pytest.approx(-0.1)


def test_settings_are_chosen_without_the_test_years(market, config):
    table = build_features(*market, 5)
    changed = table.copy()
    late = changed.index.get_level_values("session").year >= 2014
    changed.loc[late, "target_log_var"] = -5.0
    first, _ = evaluate.volatility(table, config)
    second, _ = evaluate.volatility(changed, config)
    assert first["selected"] == second["selected"]
    assert first["settings"] == second["settings"]
