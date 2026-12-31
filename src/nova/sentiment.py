"""Score headlines with two models and check them against analyst actions."""

from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import pandas as pd

log = logging.getLogger(__name__)

CHUNK = 5000  # headlines scored between saves, so an interrupted run can resume

RAISED = (r"\bupgrade[sd]?\b|\brais(?:es|ed|ing)\s+(?:its\s+)?(?:price\s+)?(?:target|pt)\b"
          r"|\b(?:target|pt)\s+rais(?:es|ed)\b")
LOWERED = (r"\bdowngrade[sd]?\b|\b(?:lower|cut)(?:s|ed|ing)?\s+(?:its\s+)?(?:price\s+)?"
           r"(?:target|pt)\b|\b(?:target|pt)\s+(?:lowered|cut)\b")
RESULTS = r"\bEPS\b|\bearnings\b|\bQ[1-4]\b"
SCHEDULED = r"\bearnings (?:scheduled|preview|expectations)\b|\bexpected to report\b"


def vader_scores(headlines: pd.Series) -> np.ndarray:
    """General-purpose sentiment from -1 to 1. This is the original notebooks' model."""
    from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer

    analyzer = SentimentIntensityAnalyzer()
    return np.array([analyzer.polarity_scores(text)["compound"] for text in headlines])


class FinBert:
    """FinBERT, a model trained on financial text, run on the CPU with ONNX.

    This uses the full-precision weights. The 8-bit version is four times faster
    but scored many downgrades as positive (55% right on 500 analyst headlines,
    against 86% at full precision).
    """

    def __init__(self, folder: Path, batch_size: int = 64, max_tokens: int = 64):
        import json

        import onnxruntime
        from tokenizers import Tokenizer

        labels = json.loads((folder / "config.json").read_text())["id2label"]
        self.positive, self.negative = (
            next(int(i) for i, name in labels.items() if name.lower() == wanted)
            for wanted in ("positive", "negative"))
        self.tokenizer = Tokenizer.from_file(str(folder / "tokenizer.json"))
        self.tokenizer.enable_truncation(max_tokens)
        self.tokenizer.enable_padding()
        self.session = onnxruntime.InferenceSession(
            str(folder / "model.onnx"), providers=["CPUExecutionProvider"])
        self.batch_size = batch_size

    def score(self, headlines: list[str]) -> np.ndarray:
        """Probability of positive minus probability of negative, in input order."""
        result = np.zeros(len(headlines))
        # Batching texts of similar length avoids computing on padding.
        order = np.argsort([len(text) for text in headlines], kind="stable")
        names = {item.name for item in self.session.get_inputs()}
        for start in range(0, len(order), self.batch_size):
            rows = order[start : start + self.batch_size]
            encoded = self.tokenizer.encode_batch([headlines[i] for i in rows])
            inputs = {"input_ids": np.array([e.ids for e in encoded], dtype=np.int64),
                      "attention_mask": np.array([e.attention_mask for e in encoded], np.int64),
                      "token_type_ids": np.array([e.type_ids for e in encoded], np.int64)}
            logits = self.session.run(None, {k: v for k, v in inputs.items() if k in names})[0]
            weights = np.exp(logits - logits.max(axis=1, keepdims=True))
            shares = weights / weights.sum(axis=1, keepdims=True)
            result[rows] = shares[:, self.positive] - shares[:, self.negative]
        return result


def finbert_scores(headlines: pd.Series, url: str, folder: Path, batch_size: int,
                   max_tokens: int) -> np.ndarray:
    """Score headlines, keeping finished scores on disk so a rerun is quick."""
    from nova.download import get_range

    folder.mkdir(parents=True, exist_ok=True)
    for name in ("config.json", "tokenizer.json", "onnx/model.onnx"):
        target = folder / Path(name).name
        if not target.exists():
            log.info("Downloading FinBERT file %s", target.name)
            target.write_bytes(get_range(f"{url}/{name}", 0, 10**10))

    cache_path = folder / "scores.parquet"
    known = (pd.read_parquet(cache_path)["score"] if cache_path.exists()
             else pd.Series(dtype=float, name="score"))
    new = pd.Index(headlines.unique()).difference(known.index)
    if len(new):
        model = FinBert(folder, batch_size, max_tokens)
        for start in range(0, len(new), CHUNK):
            part = new[start : start + CHUNK]
            log.info("FinBERT: %d of %d new headlines scored", start, len(new))
            fresh = pd.Series(model.score(part.tolist()), index=part, name="score")
            known = fresh if known.empty else pd.concat([known, fresh])
            known.to_frame().to_parquet(cache_path)
    return headlines.map(known).to_numpy()


def analyst_action(headlines: pd.Series) -> pd.Series:
    """+1 for an upgrade or a raised target, -1 for the opposite, otherwise 0."""
    up = headlines.str.contains(RAISED, case=False, regex=True)
    down = headlines.str.contains(LOWERED, case=False, regex=True)
    return up.astype(int) - down.astype(int)


def add_signals(news: pd.DataFrame) -> pd.DataFrame:
    """Add the facts that can be read directly from the headline."""
    return news.assign(
        action=analyst_action(news["headline"]),
        results=news["headline"].str.contains(RESULTS, case=False, regex=True),
        scheduled=news["headline"].str.contains(SCHEDULED, case=False, regex=True),
    )


def benchmark(news: pd.DataFrame, models: list[str]) -> pd.DataFrame:
    """How often each model's sign matches the analyst's action.

    An upgrade is good news and a downgrade is bad news by definition, so these
    headlines test the models without hand labelling. The result describes
    analyst headlines only.
    """
    labelled = news[(news["action"] != 0) & ~news["roundup"]].drop_duplicates("headline")
    rows = []
    for model in models:
        sign = np.sign(labelled[model].where(labelled[model].abs() >= 0.05, 0))
        up, down = labelled["action"] == 1, labelled["action"] == -1
        rows.append({
            "model": model, "headlines": len(labelled),
            "raised_correct": float((sign[up] == 1).mean()),
            "lowered_correct": float((sign[down] == -1).mean()),
            "neutral": float((sign == 0).mean()),
            "opposite_sign": float((sign == -labelled["action"]).mean()),
        })
    table = pd.DataFrame(rows)
    table["balanced_accuracy"] = table[["raised_correct", "lowered_correct"]].mean(axis=1)
    return table
