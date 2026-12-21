from __future__ import annotations

import numpy as np
import pytest

# train.py imports torch and transformers at module level.
pytest.importorskip("torch")
pytest.importorskip("transformers")

from transformers import EvalPrediction  # noqa: E402

from train import (  # noqa: E402
    binary_metrics,
    declaration_group_key,
    encode_head_tail,
    split_bucket,
)


class TwoSpecialTokenTokenizer:
    """Character tokenizer that, like ModernBERT's, adds two special tokens."""

    def num_special_tokens_to_add(self, pair: bool = False) -> int:
        return 2

    def __call__(self, texts, **_: object) -> dict[str, list[list[int]]]:
        return {"input_ids": [[ord(character) for character in text] for text in texts]}

    def build_inputs_with_special_tokens(self, input_ids: list[int]) -> list[int]:
        return [1] + input_ids + [2]

    def pad(self, features, **_: object):
        return features


def test_head_tail_window_includes_two_special_tokens() -> None:
    source = "a" * 5_000 + "b" * 20_000 + "c" * 20_000
    [feature] = encode_head_tail(
        TwoSpecialTokenTokenizer(), [source], max_length=8192, head_fraction=0.25
    )
    payload = "".join(chr(token) for token in feature["input_ids"][1:-1])
    assert len(feature["input_ids"]) == 8192
    assert payload == "a" * 2_048 + "c" * 6_142


def test_declaration_variants_share_group() -> None:
    valid = "import Mathlib\ntheorem foo (n : Nat) : n = n := by rfl"
    invalid = "import Mathlib\ntheorem foo (n : Nat) : n = n := by omega"
    assert declaration_group_key(valid) == declaration_group_key(invalid)


def test_split_bucket_is_stable() -> None:
    assert split_bucket("theorem:foo", 42) == split_bucket("theorem:foo", 42)
    assert 0 <= split_bucket("theorem:foo", 42) < 1_000_000


def test_binary_metrics() -> None:
    prediction = EvalPrediction(
        predictions=np.asarray([[2.0, 0.0], [0.0, 2.0], [0.0, 2.0], [2.0, 0.0]]),
        label_ids=np.asarray([0, 1, 0, 1]),
    )
    metrics = binary_metrics(prediction)
    assert metrics["accuracy"] == 0.5
    assert metrics["macro_f1"] == 0.5
    assert metrics["valid_recall"] == 0.5
    assert metrics["invalid_recall"] == 0.5
