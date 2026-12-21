"""Scoring PREDICTED compiler feedback against what Lean actually said.

The feedback model rewrites an input program with the `/- <feedback> ... </feedback> -/`
blocks (goal states and compiler messages) it expects Lean to produce. feedback_quality
compares that predicted trace with the reference trace obtained by running Lean on the same
program (src/data/annotate_lean_feedback.py). It is the scorer behind the paper's
feedback-quality table, whose appendix spells out the definitions below.

Feedback is not judged by one brittle number, because each single number fails differently.
The paper reports four per-program scores, averaged with equal weight per program:

* `block_f1` -- multiset F1 over complete blocks (tags matched case-insensitively, unclosed
  blocks ignored), compared after removing the delimiters and collapsing every whitespace
  run to one space. Strictest; a block counts only if the model reproduced Lean's text
  verbatim (content matching is case-sensitive).
* `anchored_block_f1` -- the same over (anchor, content) pairs, where the anchor is the
  number of non-empty lines before the block with earlier feedback blocks removed. Catches a
  model that emits the right diagnostics attached to the wrong tactics, which block_f1
  alone would score perfect.
* `token_f1` -- multiset F1 over the tokens of all block contents (_TOKEN_RE: a maximal run
  of word characters, or one other non-space character). Degrades gracefully: rewards
  getting the error class and identifiers right even when the wording differs.
* `error_presence_correct` -- whether the predicted and reference texts agree on containing
  an error marker (_ERROR_RE, searched over the full text). A model that knows *whether* a
  proof fails is already useful even when it cannot phrase the message.

Empty-vs-empty counts as agreement (both precision and recall are 1.0): correctly predicting
that a clean proof produces no feedback is a real success, not an undefined score. When only
one side is empty, the score is 0.

The other keys are diagnostics the paper does not report: block precision and recall,
`sequence_similarity` (difflib ratio over the concatenated blocks) and block counts. This
module is a copy of src/training/grpo/lean_feedback_quality.py, which logs the same metrics
during GRPO (hence UNSCORED below); keep the two in sync.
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
    # One generated rollout contained 1.4M spaces and stalled the scorer here.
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
