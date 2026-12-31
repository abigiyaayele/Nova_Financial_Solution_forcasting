import json

import numpy as np
import pandas as pd
import pytest

from nova import sentiment


@pytest.mark.parametrize(("headline", "expected"), [
    ("Bank of America Upgrades BHP Billiton to Buy", 1),
    ("Oppenheimer Maintains Outperform on MasterCard, Raises PT to $95.00", 1),
    ("UBS Maintains Buy on Coca-Cola, Raises Price Target to $65", 1),
    ("Argus Research Downgrades Delta Air Lines to Hold", -1),
    ("Jefferies Lowers PT On Medtronic To $37", -1),
    ("Goldman Upgrades Alcoa, Lowers PT to $8", 0),
    ("Home Depot raises dividend", 0),
])
def test_analyst_actions(headline, expected):
    assert sentiment.analyst_action(pd.Series([headline])).iloc[0] == expected


def test_benchmark_counts_right_neutral_and_opposite_signs():
    news = pd.DataFrame({
        "headline": list("abcd"), "action": [1, 1, -1, -1], "roundup": False,
        "model": [0.9, 0.0, -0.9, 0.9]})
    row = sentiment.benchmark(news, ["model"]).iloc[0]
    assert (row["raised_correct"], row["lowered_correct"]) == (0.5, 0.5)
    assert (row["neutral"], row["opposite_sign"]) == (0.25, 0.25)


def test_finbert_scores_are_saved_and_reused(tmp_path, monkeypatch):
    calls = []

    class Fake:
        def __init__(self, *_):
            pass

        def score(self, texts):
            calls.append(list(texts))
            return np.array([float(len(text)) for text in texts])

    for name in ("config.json", "tokenizer.json", "model.onnx"):
        (tmp_path / name).write_text("")
    monkeypatch.setattr(sentiment, "FinBert", Fake)
    args = ("https://unused", tmp_path, 8, 16)
    first = sentiment.finbert_scores(pd.Series(["bb", "a", "bb"]), *args)
    second = sentiment.finbert_scores(pd.Series(["ccc", "a"]), *args)
    assert first.tolist() == [2, 1, 2]
    assert second.tolist() == [3, 1]
    assert [sorted(call) for call in calls] == [["a", "bb"], ["ccc"]]


class FakeEncoding:
    def __init__(self, text):
        self.ids, self.attention_mask, self.type_ids = [len(text)], [1], [0]


class FakeTokenizer:
    @staticmethod
    def from_file(_):
        return FakeTokenizer()

    def enable_truncation(self, _):
        pass

    def enable_padding(self):
        pass

    def encode_batch(self, texts):
        return [FakeEncoding(text) for text in texts]


class FakeSession:
    """Longer texts get a higher score on label 2 and a lower one on label 0."""

    def __init__(self, *_, **__):
        pass

    def get_inputs(self):
        return [type("Input", (), {"name": "input_ids"})()]

    def run(self, _, inputs):
        size = inputs["input_ids"][:, 0].astype(float)
        return [np.column_stack([-size, np.zeros_like(size), size])]


@pytest.mark.parametrize(("positive", "sign"), [(2, 1), (0, -1)])
def test_finbert_keeps_input_order_and_reads_the_label_order(tmp_path, monkeypatch, positive,
                                                             sign):
    import onnxruntime
    import tokenizers

    monkeypatch.setattr(tokenizers, "Tokenizer", FakeTokenizer)
    monkeypatch.setattr(onnxruntime, "InferenceSession", FakeSession)
    labels = {str(positive): "positive", "1": "neutral", str(2 - positive): "negative"}
    (tmp_path / "config.json").write_text(json.dumps({"id2label": labels}))
    scores = sign * sentiment.FinBert(tmp_path, batch_size=2).score(["four", "a", "two"])
    assert scores[0] > scores[2] > scores[1] > 0
