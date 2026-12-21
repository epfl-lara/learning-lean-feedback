"""Scoring the model's PREDICTED compiler feedback against what Lean actually said.

The whole point of the feedback objective is that the model learns to anticipate the Lean
compiler: it writes a proof and, inline, the `/- <feedback> ... </feedback> -/` blocks it
expects that proof to produce. Nothing in the reward measures whether those predictions are
right. A proof scores 1.0 whether its feedback was accurate or invented, so the run can look
healthy while the model gets steadily better at proving and no better at predicting -- which
is the hypothesis being tested.

Both sides are already in hand, so this costs no extra Lean call:

* PREDICTED -- the feedback blocks in the model's own extracted Lean block (`raw_lean_code`);
* GOLD -- `canonical_annotated_code`, the SAME code with Lean's real messages and proof
  states spliced in, built for the auxiliary CE target.

The metric set is ported from the miniF2F answer-validation notebook
(notebooks/experiments/vllm_minif2f_answer_validation.ipynb). Its reasoning is worth keeping:
feedback is not judged by one brittle number, because each single number fails differently.

* `block_f1` -- exact match on whitespace-normalised block text. Strictest; a block counts
  only if the model reproduced Lean's message verbatim.
* `anchored_block_f1` -- the same, but a block must ALSO sit after the same number of
  non-empty Lean lines. Catches a model that emits the right diagnostics attached to the
  wrong tactics, which block_f1 alone would score perfect.
* `token_f1` -- token overlap across all block text. Degrades gracefully: rewards getting
  the error class and identifiers right even when the wording differs.
* `sequence_similarity` -- difflib ratio over the concatenated blocks, sensitive to ordering
  and near-misses that token overlap flattens.
* `block_count_abs_error` and `error_presence_correct` -- did it predict the right NUMBER of
  diagnostics, and did it correctly predict whether the proof errors at all. The second is
  the coarsest and most interesting signal: a model that knows *whether* it failed is
  already useful even when it cannot phrase the message.

Empty-vs-empty counts as agreement (both precision and recall are 1.0): correctly predicting
that a clean proof produces no error feedback is a real success, not an undefined score.
"""

import re
from collections import Counter
from difflib import SequenceMatcher

FEEDBACK_BLOCK_RE = re.compile(
    r"/-\s*<feedback>.*?</feedback>\s*-/", re.DOTALL | re.IGNORECASE
)
_FEEDBACK_CONTENT_RE = re.compile(
    # _canonical strips whitespace after extraction. Putting \s* on both
    # sides of .*? makes an indented interior line quadratic to match: the
    # closing-side \s* retries the rest of the indentation at every space.
    # One rollout contained 1.4M spaces and stalled the reward actor here.
    r"/-\s*<feedback>(.*?)</feedback>\s*-/", re.DOTALL | re.IGNORECASE
)
_TOKEN_RE = re.compile(r"\w+|[^\w\s]", re.UNICODE)
_ERROR_RE = re.compile(r"--\s*type\s*:\s*error\b", re.IGNORECASE)

# Ceiling on the text handed to the quadratic similarity comparison; see feedback_quality.
_SIMILARITY_CHAR_CAP = 3000


def _canonical(text: str) -> str:
    """Collapse whitespace so indentation and wrapping do not decide a match."""
    return " ".join(text.split())


def feedback_entries(text: str) -> list[dict]:
    """Every feedback block with the code position it is attached to.

    The anchor is the number of non-empty Lean lines before the block, counted with all
    other feedback blocks removed so that earlier blocks do not shift later anchors.
    """
    entries: list[dict] = []
    for match in FEEDBACK_BLOCK_RE.finditer(text or ""):
        block = match.group(0)
        content_match = _FEEDBACK_CONTENT_RE.fullmatch(block)
        content = _canonical(content_match.group(1) if content_match else block)
        prefix = FEEDBACK_BLOCK_RE.sub("", (text or "")[: match.start()])
        anchor = sum(1 for line in prefix.splitlines() if line.strip())
        entries.append({"content": content, "anchor": anchor})
    return entries


def _scores(gold: list, predicted: list) -> dict[str, float]:
    """Multiset precision/recall/F1. Empty-vs-empty is agreement, not zero."""
    overlap = sum((Counter(gold) & Counter(predicted)).values())
    precision = overlap / len(predicted) if predicted else float(not gold)
    recall = overlap / len(gold) if gold else float(not predicted)
    f1 = (
        2 * precision * recall / (precision + recall)
        if (precision + recall)
        else 0.0
    )
    return {"precision": precision, "recall": recall, "f1": f1}


def feedback_quality(predicted_code: str, gold_code: str) -> dict[str, float]:
    """Compare predicted feedback blocks against Lean's real ones.

    `predicted_code` is the model's own Lean block, `gold_code` the canonical annotation of
    that same code. Returns plain floats so the trainer can average them into metrics; the
    caller decides when there is a gold side worth comparing against.
    """
    gold = feedback_entries(gold_code)
    predicted = feedback_entries(predicted_code)

    gold_contents = [e["content"] for e in gold]
    pred_contents = [e["content"] for e in predicted]
    gold_anchored = [(e["anchor"], e["content"]) for e in gold]
    pred_anchored = [(e["anchor"], e["content"]) for e in predicted]
    gold_tokens = [t for c in gold_contents for t in _TOKEN_RE.findall(c)]
    pred_tokens = [t for c in pred_contents for t in _TOKEN_RE.findall(c)]

    block = _scores(gold_contents, pred_contents)
    anchored = _scores(gold_anchored, pred_anchored)
    token = _scores(gold_tokens, pred_tokens)

    # SequenceMatcher is quadratic, and this runs on every rollout of every step, not on a
    # notebook's 16 examples: unbounded it cost ~88 ms per rollout, ~22 s per 256-rollout
    # step, and it grows with the runaway responses that are already the slowest rows.
    # Truncating both sides bounds that at a fixed ceiling. The prefix is the informative
    # part -- the first diagnostics are what the model had a real chance of predicting --
    # and every other metric here still sees the blocks in full.
    gold_seq = "\n<block>\n".join(gold_contents)[:_SIMILARITY_CHAR_CAP]
    pred_seq = "\n<block>\n".join(pred_contents)[:_SIMILARITY_CHAR_CAP]
    similarity = SequenceMatcher(None, gold_seq, pred_seq).ratio()

    gold_has_error = bool(_ERROR_RE.search(gold_code or ""))
    pred_has_error = bool(_ERROR_RE.search(predicted_code or ""))

    return {
        "block_f1": block["f1"],
        "block_precision": block["precision"],
        "block_recall": block["recall"],
        "anchored_block_f1": anchored["f1"],
        "token_f1": token["f1"],
        "sequence_similarity": similarity,
        "gold_blocks": float(len(gold)),
        "predicted_blocks": float(len(predicted)),
        "block_count_abs_error": float(abs(len(predicted) - len(gold))),
        "error_presence_correct": float(gold_has_error == pred_has_error),
        "scored": 1.0,
    }


# Every metric this module can report, with the value used when there is no gold side to
# compare against. verl builds one array per reward-info key across the WHOLE batch and
# indexes every row by every key, so a key present on some rows and absent on others raises
# KeyError and kills the run. The key set must therefore be identical on every row.
#
# `scored` is what makes the zeros interpretable: unscored rows contribute 0 to both the
# numerator and to `scored`, so the true average over scored rows is
# mean(metric) / mean(scored). Reporting the raw mean alone would silently understate every
# score in proportion to how often feedback was collected.
UNSCORED = {
    "block_f1": 0.0,
    "block_precision": 0.0,
    "block_recall": 0.0,
    "anchored_block_f1": 0.0,
    "token_f1": 0.0,
    "sequence_similarity": 0.0,
    "gold_blocks": 0.0,
    "predicted_blocks": 0.0,
    "block_count_abs_error": 0.0,
    "error_presence_correct": 0.0,
    "scored": 0.0,
}
