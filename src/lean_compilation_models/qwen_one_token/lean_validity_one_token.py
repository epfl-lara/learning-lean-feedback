"""Shared formatting for one-token Lean validity training and inference.

The one-token classifier (EPFL-LARA/lean-one-token-qwen3-8b) reads one plain
string per program and predicts a single next token, ``true`` or ``false``.
No chat template is applied (LLaMA-Factory template ``empty``). The string is
the program inside a fixed instruction and a Lean code fence, ending in
``VERDICT=`` (PROMPT_PREFIX and PROMPT_SUFFIX below):

    Decide whether the following Lean 4 source code is accepted by the Lean compiler.
    Answer with exactly one token: true or false.

    ```lean
    <program>
    ```
    VERDICT=

Training (prepare_lean_validity_one_token.py) and inference
(predict_lean_validity_qwen.py, the benchmark harness and the hybrid GRPO
reward) build the same string. The validity score is the probability of
``true`` normalized over the two label tokens. Programs that do not fit the
32,768-token context keep the first 25% and the last 75% of the source-token
budget, joined by OMISSION_MARKER.
"""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass
from typing import Protocol


TRUE_LABEL = "true"
FALSE_LABEL = "false"
PROMPT_PREFIX = (
    "Decide whether the following Lean 4 source code is accepted by the Lean compiler.\n"
    "Answer with exactly one token: true or false.\n\n"
    "```lean\n"
)
PROMPT_SUFFIX = "\n```\nVERDICT="
OMISSION_MARKER = "\n-- [middle omitted to fit the classifier context]\n"

# LlamaFactory reduces cutoff_len by one internally when packing is enabled.
PACKING_TOKEN_RESERVE = 1
LABEL_TOKEN_RESERVE = 1
# Tokenization across concatenation boundaries can differ slightly. This margin
# also makes the prepared data robust to minor tokenizer implementation changes.
BOUNDARY_TOKEN_MARGIN = 64

_NAMED_DECLARATION_RE = re.compile(
    r"(?m)^\s*(?:theorem|lemma|def|example)\s+([^\s(:{]+)"
)


class TokenizerLike(Protocol):
    def encode(self, text: str, *, add_special_tokens: bool = False) -> list[int]: ...

    def decode(self, token_ids: list[int], *, skip_special_tokens: bool = False) -> str: ...


@dataclass(frozen=True)
class BoundedPrompt:
    text: str
    source_was_truncated: bool
    original_source_tokens: int
    prompt_tokens: int


def verdict_text(is_valid: bool) -> str:
    return TRUE_LABEL if is_valid else FALSE_LABEL


def build_prompt(source_code: str) -> str:
    return f"{PROMPT_PREFIX}{source_code}{PROMPT_SUFFIX}"


def verdict_token_ids(tokenizer: TokenizerLike) -> tuple[int, int]:
    """Return (true_id, false_id), failing if either label is not one token."""
    true_ids = tokenizer.encode(TRUE_LABEL, add_special_tokens=False)
    false_ids = tokenizer.encode(FALSE_LABEL, add_special_tokens=False)
    if len(true_ids) != 1 or len(false_ids) != 1:
        raise ValueError(
            "The configured labels must each be exactly one tokenizer token; "
            f"got true={true_ids}, false={false_ids}."
        )
    if true_ids[0] == false_ids[0]:
        raise ValueError("true and false unexpectedly map to the same token id")
    return true_ids[0], false_ids[0]


def make_bounded_prompt(
    source_code: str,
    tokenizer: TokenizerLike,
    *,
    cutoff_len: int = 32768,
    head_fraction: float = 0.25,
) -> BoundedPrompt:
    """Build a prompt that leaves room for the sole label token under packing.

    Exceptionally long programs retain both their beginning (imports and theorem
    statement) and end (where compiler errors and unfinished proofs often occur).
    """
    if not 0.0 <= head_fraction <= 1.0:
        raise ValueError("head_fraction must be between 0 and 1")

    source_ids = tokenizer.encode(source_code, add_special_tokens=False)
    original_source_tokens = len(source_ids)
    fixed_tokens = len(
        tokenizer.encode(PROMPT_PREFIX + PROMPT_SUFFIX, add_special_tokens=False)
    )
    max_source_tokens = (
        cutoff_len
        - PACKING_TOKEN_RESERVE
        - LABEL_TOKEN_RESERVE
        - BOUNDARY_TOKEN_MARGIN
        - fixed_tokens
    )
    if max_source_tokens <= 0:
        raise ValueError(f"cutoff_len={cutoff_len} is too small for the classifier prompt")

    truncated = original_source_tokens > max_source_tokens
    if truncated:
        marker_ids = tokenizer.encode(OMISSION_MARKER, add_special_tokens=False)
        keep_tokens = max_source_tokens - len(marker_ids)
        if keep_tokens <= 0:
            raise ValueError("cutoff_len is too small for the truncation marker")
        head_tokens = int(keep_tokens * head_fraction)
        tail_tokens = keep_tokens - head_tokens
        fitted_ids = source_ids[:head_tokens]
        fitted_ids.extend(marker_ids)
        if tail_tokens:
            fitted_ids.extend(source_ids[-tail_tokens:])
        fitted_source = tokenizer.decode(fitted_ids, skip_special_tokens=False)
    else:
        fitted_source = source_code

    prompt = build_prompt(fitted_source)
    prompt_tokens = len(tokenizer.encode(prompt, add_special_tokens=False))
    maximum_prompt_tokens = cutoff_len - PACKING_TOKEN_RESERVE - LABEL_TOKEN_RESERVE
    if prompt_tokens > maximum_prompt_tokens:
        raise RuntimeError(
            "Prompt still exceeds the packed training budget after truncation: "
            f"{prompt_tokens} > {maximum_prompt_tokens}"
        )
    return BoundedPrompt(
        text=prompt,
        source_was_truncated=truncated,
        original_source_tokens=original_source_tokens,
        prompt_tokens=prompt_tokens,
    )


def declaration_group_key(source_code: str) -> str:
    """Group compiler variants of the same declaration into the same split."""
    match = _NAMED_DECLARATION_RE.search(source_code)
    if match:
        return f"named:{match.group(1)}"

    # For unnamed declarations, proof mutations generally occur after `:=`.
    statement = source_code.split(":=", maxsplit=1)[0]
    normalized_statement = " ".join(statement.split())
    digest = hashlib.blake2b(normalized_statement.encode(), digest_size=16).hexdigest()
    return f"statement:{digest}"


def deterministic_split_fraction(group_key: str, *, seed: int) -> float:
    digest = hashlib.blake2b(
        f"{seed}:{group_key}".encode(), digest_size=8
    ).digest()
    return int.from_bytes(digest, "big") / 2**64
