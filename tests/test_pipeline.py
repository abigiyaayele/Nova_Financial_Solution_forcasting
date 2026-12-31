import json
import shutil
from pathlib import Path

import pandas as pd
import pytest
import yaml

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


def test_the_dashboard_shows_a_forecast_and_the_results(results, market, config, monkeypatch):
    from streamlit.testing.v1 import AppTest

    app_file = str(Path("dashboard.py").resolve())
    (config.root / "configs").mkdir()
    (config.root / "configs" / "default.yaml").write_text(yaml.safe_dump(config.settings))
    market[1].to_parquet(config.data_dir / "processed" / "news.parquet")
    monkeypatch.chdir(config.root)
    app = AppTest.from_file(app_file, default_timeout=60).run()
    assert not app.exception
    app.selectbox[0].select("S03").run()
    expected = cli.show_forecast(config, ["S03"]).iloc[0]["volatility_pct"]
    assert app.metric[0].value == f"{expected:.0f}%"

    (config.models_dir / "volatility.joblib").rename(config.root / "moved")
    try:
        assert "make pipeline" in app.run().info[0].value
    finally:
        (config.root / "moved").rename(config.models_dir / "volatility.joblib")
