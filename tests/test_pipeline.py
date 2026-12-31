import json
import shutil

import pandas as pd
import pytest

from nova import cli, serve
from nova.config import load_config
from nova.pipeline import analyse


@pytest.fixture(scope="module")
def results(market, config):
    """One complete analysis of the invented market."""
    return analyse(*market, config)


def test_every_output_is_written(results, config):
    saved = json.loads((config.reports_dir / "results.json").read_text())
    assert set(saved) == {"trend", "seasonality", "sentiment_benchmark", "sentiment_timing",
                          "volatility", "returns", "risk", "drivers"}
    assert len(saved["volatility"]["tests"]) == 6
    assert len(list((config.reports_dir / "figures").glob("*.png"))) == 7


def test_results_match_how_the_market_was_built(results):
    tests = results["volatility"]["tests"].set_index(["model", "against"])
    assert tests.loc[("har_news", "har"), "p_adjusted"] < 0.01
    # Returns were random, so no model may claim skill and costs must lose money.
    assert (results["returns"]["scores"]["p_rank_adjusted"].dropna() > 0.01).all()
    assert (results["returns"]["trading"]["net_annual"] < 0).all()


def test_the_saved_model_forecasts_the_next_session(results, config):
    table = cli.show_forecast(config, ["S01", "S02"])
    assert len(table) == 2
    assert table["volatility_pct"].between(5, 80).all()
    assert (table["loss_limit_1%"] < table["loss_limit_5%"]).all()
    assert (table["loss_limit_5%"] < 0).all()
    with pytest.raises(ValueError, match="No forecast for AAPL"):
        cli.show_forecast(config, ["AAPL"])


def test_bad_model_input_is_refused(results, config):
    bundle = serve.load(config.models_dir / "volatility.joblib")
    first = bundle["features"][0]
    rows = pd.DataFrame({name: [0.0] for name in bundle["features"]})
    with pytest.raises(ValueError, match="missing these features"):
        serve.forecast(bundle, rows.drop(columns=first))
    with pytest.raises(ValueError, match="missing feature values"):
        serve.forecast(bundle, rows.assign(**{first: float("nan")}))


def test_the_command_line_explains_a_missing_model(tmp_path, capsys):
    (tmp_path / "configs").mkdir()
    copied = shutil.copy("configs/default.yaml", tmp_path / "configs")
    assert cli.main(["--config", str(copied), "forecast"]) == 1
    assert "nova run" in capsys.readouterr().err
    assert cli.main(["--config", str(tmp_path / "none.yaml"), "forecast"]) == 1


def test_an_incomplete_config_is_refused(tmp_path):
    (tmp_path / "bad.yaml").write_text("data: {}\n")
    with pytest.raises(ValueError, match="missing these sections"):
        load_config(tmp_path / "bad.yaml")
