from __future__ import annotations

from lean_validity_one_token import (
    FALSE_LABEL,
    OMISSION_MARKER,
    TRUE_LABEL,
    build_prompt,
    declaration_group_key,
    deterministic_split_fraction,
    make_bounded_prompt,
    verdict_text,
    verdict_token_ids,
)


class CharacterTokenizer:
    def encode(self, text: str, *, add_special_tokens: bool = False) -> list[int]:
        assert not add_special_tokens
        if text == TRUE_LABEL:
            return [1000]
        if text == FALSE_LABEL:
            return [1001]
        return [ord(character) for character in text]

    def decode(self, token_ids: list[int], *, skip_special_tokens: bool = False) -> str:
        assert not skip_special_tokens
        return "".join(chr(token_id) for token_id in token_ids)


def test_labels_are_one_token_and_prompt_uses_only_source() -> None:
    tokenizer = CharacterTokenizer()
    source = "theorem ok : True := by trivial"
    assert verdict_text(True) == "true"
    assert verdict_text(False) == "false"
    assert verdict_token_ids(tokenizer) == (1000, 1001)
    assert source in build_prompt(source)
    assert build_prompt(source).endswith("VERDICT=")


def test_long_source_retains_head_and_tail() -> None:
    tokenizer = CharacterTokenizer()
    source = "HEAD" + "x" * 1000 + "TAIL"
    bounded = make_bounded_prompt(source, tokenizer, cutoff_len=512)
    assert bounded.source_was_truncated
    assert "HEAD" in bounded.text
    assert "TAIL" in bounded.text
    assert OMISSION_MARKER.strip() in bounded.text
    assert bounded.prompt_tokens <= 510


def test_grouped_split_is_stable_across_proof_mutations() -> None:
    first = "theorem shared_name : True := by trivial"
    second = "theorem shared_name : True := by simp"
    group = declaration_group_key(first)
    assert group == declaration_group_key(second)
    fraction = deterministic_split_fraction(group, seed=42)
    assert fraction == deterministic_split_fraction(group, seed=42)
    assert 0.0 <= fraction < 1.0
