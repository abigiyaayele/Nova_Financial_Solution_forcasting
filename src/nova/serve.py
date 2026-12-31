"""Train the final volatility model, save it, and forecast from the saved file."""

from __future__ import annotations

from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from nova import models


def train_final(table: pd.DataFrame, name: str, settings: dict, ratios: pd.Series,
                levels: list[float]) -> dict:
    """Fit the selected model on all known data.

    `ratios` are past returns divided by the volatility forecast for that day.
    """
    candidate = next(c for c in models.VOLATILITY_MODELS if c.name == name)
    known = table.dropna(subset="target_log_var")
    model = models.fit(candidate, settings, known, "target_log_var")
    residual = known["target_log_var"] - model.predict(known[candidate.features])
    return {
        "name": name, "model": model, "features": candidate.features,
        "residual_variance": float(residual.var()),
        "quantiles": {level: float(ratios.quantile(level)) for level in levels},
        "trained_to": str(known.index.get_level_values("session").max().date()),
    }


def forecast(bundle: dict, rows: pd.DataFrame) -> pd.DataFrame:
    """Next-week yearly volatility and next-day loss limits, in percent."""
    absent = set(bundle["features"]) - set(rows.columns)
    if absent:
        raise ValueError(f"The input is missing these features: {sorted(absent)}")
    inputs = rows[bundle["features"]]
    if inputs.isna().any(axis=None):
        raise ValueError("The input has missing feature values")
    daily = np.sqrt(np.exp(bundle["model"].predict(inputs) + bundle["residual_variance"] / 2))
    result = pd.DataFrame({"volatility_pct": 100 * daily * np.sqrt(252)}, index=rows.index)
    for level, ratio in bundle["quantiles"].items():
        result[f"loss_limit_{level:.0%}"] = 100 * np.expm1(ratio * daily)
    return result


def save(bundle: dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, path)


def load(path: Path) -> dict:
    if not path.exists():
        raise FileNotFoundError(f"No trained model at {path}. Run `nova run` first.")
    return joblib.load(path)
