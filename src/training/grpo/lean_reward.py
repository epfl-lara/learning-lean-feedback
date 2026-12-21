"""
Lean 4 proof verification reward manager for GRPO training with verl.

Interface: verl experimental RewardManagerBase (async run_single per response).
Configured via grpo.sh as:
  reward.reward_manager.source=importlib
  reward.reward_manager.name=LeanRewardManager
  reward.reward_manager.module.path=/path/to/lean_reward.py

Lean settings are read from env vars:
  LEAN_VERSION      (default: v4.15.0)
  LEAN_NUM_WORKERS  (default: 64)
  LEAN_TIMEOUT      (default: 60)
  LEAN_HEADER_CACHE_MODE       (default: off; adaptive is opt-in)
  LEAN_PRIMARY_IMPORTS         (default: Mathlib,Aesop)
  LEAN_WARM_PRIMARY_HEADER     (default: false)
  LEAN_FEEDBACK_FALLBACK_ON_TIMEOUT (default: false)
  LEAN_PARALLEL_ELABORATION    (default: false)
  LEAN_INCREMENTAL_OPTIMIZATION (default: true)
"""

import hashlib
import json
import math
import os
import re
import sys
import threading
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from time import perf_counter, sleep
from typing import Any

from verl import DataProto
from verl.experimental.reward_loop.reward_manager.base import RewardManagerBase

from lean_interact import Command, LeanREPLConfig, LeanServerPool, TempRequireProject
from lean_interact.interface import LeanError, Pos

# This module is loaded two ways: as training.grpo.lean_reward (tests, benchmarks)
# and by verl via spec_from_file_location on an absolute path (see grpo.sh,
# reward.reward_manager.source=importlib). Under the second route the module has no
# package, so relative imports are impossible and src/ may not be on the path yet.
# Putting src/ on sys.path up front makes one absolute import list serve both.
_SRC_ROOT = str(Path(__file__).resolve().parents[2])
if _SRC_ROOT not in sys.path:
    sys.path.append(_SRC_ROOT)

from utils.prompt_utils import (  # noqa: E402
    _has_declaration_signature,
    _last_declaration_signature,
    _statement_for_declaration_elaboration,
    extract_lean_code as _extract_lean_code,
    split_context_and_command as _split_context_and_command,
)
from utils.lean_cache_utils import (  # noqa: E402
    canonical_import_header,
    evict_one_shot_environment,
    keep_lean_processes_cheap,
    split_leading_import_block,
    mask_lean_comments as _mask_lean_comments,
    restore_original_max_heartbeats,
    strip_lean_comments as _strip_lean_comments,
)
from utils.feedback_utils import remove_feedback_and_state_blocks  # noqa: E402

# Failure classification and provenance; see lean_errors.py for why attribution
# decides whether a row is priced or masked.
from training.grpo.lean_errors import (  # noqa: E402
    LeanCutoffError,
    LeanInfrastructureError,
    LeanRunMetrics,
    ReplayMaterializationError,
    _build_feedback_payload,
    _exception_chain_contains,
    _lean_error_kind,
    _looks_like_infra_error,
    _looks_like_timeout_error,
    _response_has_errors,
    _response_is_valid,
    is_policy_attributable_timeout,
)
from training.grpo.lean_code_utils import (  # noqa: E402
    closed_lean_block_count,
    lean_block_attempt_count,
    has_trailing_unclosed_lean_block,
    lean_block_opener_count,
    ADMIT_RE,
    RENAMED_DECLARATION_REWARD,
    DECLARATION_NAME_RE,
    DECLARATION_PROOF_START_RE,
    DECLARATION_START_RE,
    DEFAULT_MAX_TRAILING_WS,
    ESCAPE_HATCH_RE,
    MAX_HEARTBEATS_RE,
    SORRY_RE,
    _closed_lean_blocks,
    _declaration_names,
    _declaration_statement_for_elaboration,
    _extract_last_lean_code,
    _has_lean_declaration,
    _replace_max_heartbeats,
    _split_preserving_comments,
    _target_declaration_name,
    _theorem_statement_ce_target,
    axiom_probe_command,
    axiom_probe_report,
    classify_declaration_match,
    declaration_fingerprints,
    declares_axiom,
    ends_at_last_closed_lean_block,
    forbidden_axioms,
    last_closed_lean_block_end,
)
from training.grpo.lean_env_cache import (  # noqa: E402
    ContextLookup,
    ProblemContext,
    ProblemLookup,
    TimedReplaySessionCache,
    _context_key_is_prefix,
    _context_match_key,
    _problem_cache_key,
    _striped_lock,
)
from training.grpo.lean_feedback_quality import (  # noqa: E402
    # THE feedback-block regex the reward already runs over this exact string (the
    # model's own in-fence code) when it scores predicted feedback. Reused rather than
    # rewritten by _lean_other_comment_chars: a second pattern would eventually disagree
    # with feedback_quality about what a feedback block IS on the same row, and the whole
    # value of the split metric is that "feedback" means one thing.
    FEEDBACK_BLOCK_RE,
    UNSCORED as FEEDBACK_QUALITY_UNSCORED,
    feedback_quality,
)
from training.grpo.lean_feedback_budget import (  # noqa: E402
    _build_annotated_lean,
    # Re-exported: unused here since the split, but this module has been the import
    # site for them for a long time. Kept so callers reaching for lean_reward.<name>
    # keep working.
    _clamp_feedback_blocks,
    _feedback_spans,
)
from training.grpo.lean_construction import analyze_construction  # noqa: E402


def _env_bool(name: str, default: bool) -> bool:
    value = os.environ.get(name)
    if value is None:
        return default
    return value.strip().lower() in {"1", "true", "yes", "y", "on"}


def _cpu_affinity_count() -> int:
    try:
        return max(1, len(os.sched_getaffinity(0)))
    except (AttributeError, OSError):
        return max(1, os.cpu_count() or 1)


def _eos_token_ids(tokenizer) -> frozenset[int]:
    """Every id that means "the model chose to stop", as opposed to "the sampler ran out".

    Built once and defensively. The tokenizer arrives from verl (and is a stub in the unit
    tests), ``eos_token_id`` may be an int OR a list, and generation_config can carry a
    different set again. Qwen3 chat ends a turn on <|im_end|> while ``eos_token_id`` is
    <|endoftext|>, so comparing against a single int would mark every well-behaved rollout
    as truncated and charge all of them the non-termination penalty.

    An empty set is SAFE, not a failure: _response_stopped then falls back to the
    length test, which is exact under this launcher.
    """
    ids: set[int] = set()
    for source in (
        getattr(tokenizer, "eos_token_id", None),
        getattr(getattr(tokenizer, "generation_config", None), "eos_token_id", None),
    ):
        if isinstance(source, int):
            ids.add(int(source))
        elif source is not None:
            try:
                ids.update(int(v) for v in source if isinstance(v, int))
            except TypeError:
                pass
    # Named lookup rather than convert_tokens_to_ids: an unknown token maps to the unk id
    # there, which would put a live, non-terminal id in this set.
    try:
        vocab = tokenizer.get_vocab() or {}
    except Exception:
        vocab = {}
    for name in ("<|im_end|>", "<|endoftext|>"):
        value = vocab.get(name)
        if isinstance(value, int):
            ids.add(int(value))
    return frozenset(ids)


def _response_stopped(
    response_ids,
    valid_len: int,
    response_length: int,
    eos_ids,
    *,
    stop_strings_enabled: bool = False,
) -> bool:
    """Condition 1 of termination: did the SAMPLER stop on a configured stop id?

    The last non-padding response token has to BE an EOS/stop id from the tokenizer (see
    _eos_token_ids -- never a hard-coded number; Qwen3 ends a turn on <|im_end|> while
    ``eos_token_id`` names <|endoftext|>). The decode runs with skip_special_tokens=True,
    so the EOS is invisible in the string and the token ids are the only place this fact
    exists at all.

    The response-length test is a FALLBACK for the two cases where we cannot see the
    answer, not a second way to say yes:

    * the tokenizer named no stop ids (a stub, or a model whose config carries none);
    * the ids object could not be indexed.

      In both, "ended before the width of the response tensor" is the best available
      evidence and it is exact under this launcher: MAX_PROMPT+MAX_RESPONSE ==
      MAX_MODEL_LEN, so vLLM's per-request budget is the full response width for every
      prompt, and grpo.sh unsets VERL_VLLM_STOP so EOS is the only way to stop early.
      Failing OPEN here matters: if vLLM ever stopped returning the EOS id, an eos-only
      test would mark every rollout truncated and charge all of them the penalty for a
      bug in our own plumbing.

    It is NOT OR-ed in when both are readable, which is the change from the previous
    version. With the stop ids known, "stopped before the cap" adds no information the
    EOS check does not already have, and it silently absolves a rollout that stopped for
    any other reason.

    That trade rests on one fact about verl: the response attention mask is built by
    padding the ids vLLM returned, and vLLM returns the stop token, so the last unmasked
    id IS the EOS (verl.utils.torch_functional.get_response_mask keeps it too). If a verl
    or vLLM upgrade ever changed that, this would charge every clean rollout 0.05, and
    the signature on the FIRST step is unmistakable: lean/terminated_rate near 0 while
    lean/ends_with_eval_stop_rate stays high, with lean_stopped_on_eos False on rows
    whose lean_response_tokens are nowhere near the cap. That is a config bug, not a
    policy regression -- the OR used to hide it, which is the other half of why it went.

    ``stop_strings_enabled`` restores the OR, because a stop-string finish legitimately
    carries no EOS id. grpo.sh unsets VERL_VLLM_STOP (stop STRINGS, not ids -- there is
    no stop_token_ids anywhere in the verl config to read), so this is False in every
    shipped configuration; it exists so that re-enabling stop strings degrades to the
    old permissive check instead of charging every well-behaved rollout 0.05.
    """
    if valid_len <= 0:
        # No tokens at all is not a clean stop. It also cannot happen on the vLLM path,
        # so this is a guard against an empty-tensor crash, not a scoring decision.
        return False
    try:
        last_id = int(response_ids[valid_len - 1])
    except (IndexError, KeyError, TypeError, ValueError):
        last_id = None
    if last_id is not None and last_id in eos_ids:
        return True
    if last_id is None or not eos_ids or stop_strings_enabled:
        return valid_len < response_length
    return False


def _response_terminated_strict(
    response_ids,
    valid_len: int,
    response_length: int,
    eos_ids,
    response_str: str,
    *,
    stop_strings_enabled: bool = False,
    max_trailing_ws: int = DEFAULT_MAX_TRAILING_WS,
) -> bool:
    """Did the rollout finish in the shape the task asks for, ```lean4 <code> ``` <EOS>?

    ALL THREE, ANDed:

      1. the last non-padding token is a configured stop id (_response_stopped);
      2. a ```lean4 block actually closed;
      3. at most ``max_trailing_ws`` whitespace characters follow that block, and
         nothing else (ends_at_last_closed_lean_block).

    Why all three. (1) alone is what shipped first, and it counts a rollout that emitted
    a proof, then three paragraphs of second thoughts, then stopped -- the reward read
    only the block, so those paragraphs are unscored tokens riding the block's advantage,
    which is the exact mode the response mask exists to cut. (3) is what makes "stop when
    you are done" learnable rather than "stop eventually". (2) is not a separate
    requirement so much as what (3) is measured from: with no closed block there is no
    boundary, so there is no tail that can be clean.

    Consequence, decided deliberately: a rollout with NO closed block is never terminated
    and always pays the non-termination penalty, on top of the no_lean_code penalty its
    status already earns. It is not exempted. The worry is a close-early-and-stop
    strategy -- open no block, stop immediately, dodge 0.05 -- and the measurements say
    it is not one: that 0.0-vs--0.10 gap already exists today and the policy did not walk
    into it (wrong_declaration went 18.8% at step 128 -> 0.0% by s144 and stayed there
    30+ steps), and rows that close a block early average 90,210 chars with only 12.3%
    terminating cleanly. Those are rambling rows, not rows economising on tokens.

    (3)'s whitespace allowance is BOUNDED, at LEAN_MAX_TRAILING_WS (default 3). It was
    unbounded when this first shipped, which quietly made the rule "end on the closed
    fence, then emit as much padding as you like" -- arbitrary post-proof tokens at zero
    cost, which is the unscored-region problem (1) and the mask exist to close, wearing
    whitespace as a disguise. Over the bound the row is simply not terminated and pays
    the same 0.05 as one that wrote three paragraphs.

    Cheap by construction: (2) and (3) are one pass of the shared fence scanner, and
    nothing here runs Lean.
    """
    if not _response_stopped(
        response_ids,
        valid_len,
        response_length,
        eos_ids,
        stop_strings_enabled=stop_strings_enabled,
    ):
        return False
    return ends_at_last_closed_lean_block(
        response_str, max_trailing_ws=max_trailing_ws
    )


def _last_closed_lean_block_body(text: str) -> str:
    """Raw body of the last closed ```lean4 block -- unsanitised, comments intact.

    Not _extract_last_lean_code(): that one strips, and the whole point of this string
    is to measure what stripping REMOVES. "" when nothing closed, which is the same
    answer as an empty block and fine here, since both carry zero comment characters."""
    blocks = _closed_lean_blocks(text or "")
    return blocks[-1] if blocks else ""


def _lean_comment_chars(code: str) -> int:
    """NON-WHITESPACE characters inside Lean comments.

    mask_lean_comments blanks comment regions to spaces while preserving every source
    position, so a positionwise diff against the original counts every comment character
    EXCEPT the whitespace inside the comment, which maps space-to-space and reads as
    unchanged. Stated rather than rounded off: on ordinary prose that is a ~15-20%
    undercount of the raw span, and the number is not comparable to len(body).

    The undercount is the right direction anyway -- what this watches for is a policy
    relocating its rambling inside the fence, and the signal there is words, not the
    spaces between them. The alternative (len minus len(strip_lean_comments)) would have
    mixed in that function's line-rstrip and outer strip, so it would have moved when the
    proof's own formatting moved.

    Metric only, nothing is priced on it. See the lean_block_comment_chars comment in
    _response_shape for what it is watching for and why nothing else can see it."""
    code = code or ""
    if not code:
        return 0
    masked = _mask_lean_comments(code)
    if len(masked) != len(code):
        # Position preservation is the whole basis of the count. If a future edit to
        # mask_lean_comments breaks it, report 0 rather than a wrong number: this feeds
        # a drift alarm, and a plausible-looking wrong value is worse than a flat line.
        return 0
    return sum(1 for original, blanked in zip(code, masked) if original != blanked)


# The closing half of FEEDBACK_BLOCK_RE, used ONLY as a bound on where that pattern can
# possibly match -- never as a second answer to "what is a feedback block". An opener with
# no valid closer after it is the one match attempt that FAILS, and a failing attempt is
# what makes the lazy .*? scan to end-of-string; everything past the last valid closer can
# be skipped without changing a single character of the result (verified identical on
# 11,503 real dumped rollouts and on the adversarial shapes below).
#
# It is worth 2,155 ms -> 0.1 ms on a 98k-character body of unclosed "/- <feedback>"
# openers, which is exactly the shape a repetition collapse produces. Without the bound
# every one of the 512 rollouts in a step pays that, on the event-loop thread.
_FEEDBACK_CLOSE_RE = re.compile(r"</feedback>\s*-/", re.IGNORECASE)


# Ceiling on characters re-scanned by REJECTED matches in one body (see
# _blank_feedback_blocks). Only rejections re-scan -- an accepted match is consumed and
# the walk moves past it -- so this never fires on a well-formed row: measured over 11,503
# real rollouts, zero rejections and 0.135 ms/row. It bounds the adversarial case
# (thousands of malformed openers before one valid block) at ~13 ms instead of unbounded.
# Sized like _SIMILARITY_CHAR_CAP in lean_feedback_quality: pick the ceiling, so a
# pathological row degrades a metric instead of a step.
_FEEDBACK_RESCAN_BUDGET = 2_000_000

# Mixed-script corruption detector, an early alarm for degenerate rollouts: in training
# it flagged rows 3+ steps before lean/repair_rate itself dropped, while every other
# logged series still looked healthy. Eight non-Latin, non-Greek script families --
# Greek is excluded because Lean proofs legitimately use Greek identifiers -- counted over
# the FINAL 2,000 characters, where degenerate tails live. Flag only when >= 3 families
# appear >= 3 times each and >= 30 such characters total, so quoting one Chinese phrase
# in a comment cannot trip it. Conservative by design: zero flags does not prove a clean
# policy; a nonzero rate on training rollouts is an alarm.
_MIXED_SCRIPT_PATTERNS = [
    re.compile(p)
    for p in (
        "[\u4e00-\u9fff]",  # CJK Han
        "[\uac00-\ud7af]",  # Hangul
        "[\u3040-\u30ff]",  # Hiragana/Katakana
        "[\u0400-\u04ff]",  # Cyrillic
        "[\u0600-\u06ff]",  # Arabic
        "[\u0590-\u05ff]",  # Hebrew
        "[\u0900-\u097f]",  # Devanagari
        "[\u0e00-\u0e7f]",  # Thai
    )
]


def mixed_script_corruption(text: str) -> bool:
    tail = (text or "")[-2000:]
    counts = [len(p.findall(tail)) for p in _MIXED_SCRIPT_PATTERNS]
    return sum(c >= 3 for c in counts) >= 3 and sum(counts) >= 30


def mixed_script_anywhere(text: str) -> bool:
    """The "loose" detector LEAN_GIBBERISH_PENALTY charges on: >= 30 mixed-script chars
    anywhere in the response, no family-diversity or tail-window requirement.

    Deliberately broader than mixed_script_corruption (which flags collapse onsets and
    stays an unpriced alarm): mid-response drift -- a Chinese paragraph 11K chars before
    the end, invisible to the tail window -- is exactly what the charge exists to price.
    The single-family threshold means one quoted foreign sentence in a comment can trip
    it; at the observed base rate (0-1 rows/step before a collapse) that false-positive
    cost was accepted knowingly."""
    counts = [len(p.findall(text or "")) for p in _MIXED_SCRIPT_PATTERNS]
    return sum(counts) >= 30


def _comment_closed_before_end(span: str) -> int | None:
    """None if the /- comment opening ``span`` stays open until ``span`` ends.

    Otherwise the offset just past the ``-/`` that closed it early. Nesting-aware, the way
    Lean and mask_lean_comments read /- -/, so a feedback block containing a nested
    comment still reads as one comment and is still blanked.

    Used to reject a FEEDBACK_BLOCK_RE match that ran out of its own comment. That pattern
    is DOTALL with a lazy .*?, so a MALFORMED "/- <feedback> ... -/" -- one whose comment
    closes without ever writing </feedback> -- matches forward to the next well-formed
    block and swallows every character in between. Blanking that span subtracts the
    intervening text from lean_block_other_comment_chars, so the companion reads exactly 0
    on in-fence rambling that sits next to a format slip: measured on that shape, 1,265
    comment characters and 0 "other" before this filter, 1,194 after. Reading 0 in the one
    case the metric exists to expose is worse than not having the metric.

    Scans with str.find rather than character by character, and caches both finds so each
    advances monotonically. The obvious two-finds-per-iteration version is quadratic when
    one delimiter is rare -- 93 ms on a 98k body -- which is the same bug in a new place.
    """
    n = len(span)
    depth = 0
    opener = span.find("/-")
    closer = span.find("-/")
    while True:
        if closer == -1:
            # Unbalanced. The match's own trailing -/ is the only close there is, so this
            # is the ordinary "it is one comment" answer.
            return None
        if opener != -1 and opener < closer:
            depth += 1
            i = opener + 2
            opener = span.find("/-", i)
            if closer < i:  # overlapped, e.g. "/-/"
                closer = span.find("-/", i)
            continue
        depth -= 1
        i = closer + 2
        if depth == 0:
            return None if i == n else i
        closer = span.find("-/", i)
        if opener != -1 and opener < i:
            opener = span.find("/-", i)


def _blank_feedback_blocks(code: str) -> str:
    """``code`` with every /- <feedback> ... </feedback> -/ block replaced by spaces.

    LENGTH-PRESERVING on purpose, one space per character removed. _lean_comment_chars
    counts by diffing against a position-preserving mask, so a substitution that changed
    offsets would not merely shift the count, it would trip that function's own length
    guard and flatten the metric to 0.

    Blanking to spaces also takes the /- -/ delimiters with it, so what is left parses
    exactly as it would have without the annotation: the surrounding code is untouched,
    and a feedback block nested inside a larger comment leaves that larger comment intact
    and still counted. Spaces (not deletion) because the comment scanner reads the text
    around the hole, and closing it up could weld two unrelated regions together.

    Uses FEEDBACK_BLOCK_RE from lean_feedback_quality -- the pattern the reward ALREADY
    applies to this same string when scoring predicted feedback. The one in
    utils.feedback_utils is a different dialect (it requires a newline directly after the
    tag), and picking it here would classify a single-line
    /- <feedback> x </feedback> -/ as "other", i.e. as the exact anomaly this metric
    exists to detect. One regex, one meaning of "feedback block".

    That also means the -- <feedback> LINE form is counted as "other", deliberately. The
    prompt asks for `/- <feedback> ... </feedback> -/` verbatim (prompt_utils
    FEEDBACK_CLAUSE) and every producer in feedback_utils emits that; the -- form is a
    tolerance branch in the data-prep regex with no producer in this repo. A rollout
    writing feedback that way has deviated from the format, which is a thing to SEE, not
    to absorb into the baseline.

    ONE ADDED REJECTION, a narrowing of that pattern rather than a rival to it: a match
    whose comment closed before its </feedback> (_comment_closed_before_end) is not
    blanked, and the walk resumes just past that early close so a real block further on is
    still found and still blanked. FEEDBACK_BLOCK_RE still decides what a feedback block
    IS; this only refuses a span the lazy .*? stretched across a comment boundary, which
    is not a shape any producer emits. It costs nothing on real data -- 0 of 11,503 dumped
    rollouts blank differently with the filter than without -- and without it the metric
    reads 0 on exactly the rows it exists to expose.

    A plain .sub() over the whole string is QUADRATIC here, and this runs on every row of
    every step on the event-loop thread, not behind the feedback_quality gates. Two bounds
    keep it linear on everything real: _FEEDBACK_CLOSE_RE trims the region no match can
    reach (2,155 ms -> 0.1 ms on a collapsed body, output identical), and
    _FEEDBACK_RESCAN_BUDGET caps what rejected matches may re-scan (~13 ms worst case,
    against 2 seconds unbounded). Measured over 11,503 real rollouts: 0.135 ms/row.
    """
    code = code or ""
    last_close = None
    for last_close in _FEEDBACK_CLOSE_RE.finditer(code):
        pass
    if last_close is None:
        # No valid closer anywhere, so no match can succeed and every attempt would scan
        # to end-of-string. This is the collapse shape, and it is the whole 2-second case.
        return code
    cut = last_close.end()
    head, tail = code[:cut], code[cut:]

    out: list[str] = []
    pos = 0
    budget = _FEEDBACK_RESCAN_BUDGET
    while True:
        match = FEEDBACK_BLOCK_RE.search(head, pos)
        if match is None:
            break
        closed_at = _comment_closed_before_end(match.group())
        if closed_at is None:
            out.append(head[pos : match.start()])
            out.append(" " * (match.end() - match.start()))
            pos = match.end()
            continue
        budget -= match.end() - match.start()
        if budget <= 0:
            # Pathological row. Stop filtering and leave the remainder unblanked: the
            # residue then reads HIGH rather than low, which is the safe direction for an
            # alarm on a row that is already anomalous.
            break
        resume = match.start() + closed_at
        out.append(head[pos:resume])
        pos = resume
    out.append(head[pos:])
    return "".join(out) + tail


def _lean_other_comment_chars(code: str) -> int:
    """_lean_comment_chars, minus the /- <feedback> -/ annotations the task asks for.

    WHY THE SPLIT. lean_block_comment_chars was added to catch a policy relocating its
    rambling from after the closing fence to inside it, where nothing prices it. Measured
    over three training steps, that total is 16,079,033
    in-fence comment characters of which 15,839,001 -- 98.5% -- are /- <feedback> -/
    blocks. Those are the SFT-required output format, trained for deliberately, not a
    dodge. A detector that is 98.5% signal-from-normal-behaviour cannot detect anything:
    a full doubling of genuine rambling moves the total by 1.5%, well inside the
    step-to-step wobble of the feedback volume itself.

    Subtracting the format leaves the residue, which is small enough to have a readable
    slope. Both are emitted: the total stays because it is the denominator that says how
    much of the block is comment at all, and because breaking a live W&B series to add a
    companion would cost the history this was measured against.

    IT DOES NOT START AT ZERO, so do not read a non-zero value as a dodge appearing.
    Measured with this function over 11,503 dumped rollouts from four runs
    (${RUN_ROOT}/reward_samples): 52,328,954 in-fence comment characters, of which
    1,836,603 -- 3.51% -- are non-feedback. 52.5% of rows are non-zero; per row mean
    159.7, p50 28, p90 339, p99 1,900, max 46,283. That residue is ordinary proof
    narration ("simplify the expression", -- asides), which the SFT data also contains.
    The number to watch is the SLOPE against those figures, not distance from zero.

    NOT A DENOMINATOR SWAP -- the two are not interchangeable. A run whose feedback
    volume genuinely doubles moves the total and leaves this flat, which is the
    distinction that was unavailable before.

    NO COMMENT COUNT IS PRICED -- not this one, not the total, not through a knob (see
    _response_shape, and CommentsAreNeverPricedTests for the proof). Stated that
    precisely because comment CONTENT is not equally insulated: a ```lean4 fence written
    inside an in-fence comment is counted as an attempt by _scan_lean_blocks and is
    priced by the excess-block ramp. That is a property of the fence scanner, not of this
    metric, and it is documented at lean_block_attempt_count.
    """
    return _lean_comment_chars(_blank_feedback_blocks(code))


def _shaping_penalty(
    *,
    valid_reward: bool,
    terminated: bool,
    attempt_blocks: int,
    no_termination_penalty: float,
    excess_blocks_penalty: float,
    excess_blocks_penalty_cap: float,
    max_closed_blocks: int,
) -> tuple[float, float]:
    """(non-termination, excess-block) penalties to SUBTRACT from the ladder's score.

    Additive shaping, kept OUT of _verify() on purpose: the status ladder answers "what
    did Lean say" and takes only the response text, while these two answer "what SHAPE
    was the response" and need the token ids, which only run_single holds. Splitting them
    leaves the ladder ordering untouched and lets both terms compose with every outcome,
    verified included.

    ``terminated`` is the STRICT signal (_response_terminated_strict): stop id, closed
    block, tail of at most LEAN_MAX_TRAILING_WS whitespace characters. Not
    ends_with_eval_stop, which is a text proxy the
    policy can satisfy with three backticks, and no longer plain "stopped on EOS".

    Both are gated on valid_reward. Numerically that changes nothing -- verl forces an
    invalid row's score to 0.0 before the reward tensor is built, and core_algos zeroes it
    again through valid_reward_mask -- but an ungated penalty would still land in
    lean_score and therefore in lean/reward_mean, making our own Lean-infrastructure
    flakiness read as a policy failure in the exact metric used to judge this change.

    Sizing. GRPO normalises advantage by max(group_std, 1/sqrt(8)) = 0.3536, so a penalty
    p is worth p/0.3536 advantage units against 1.0/0.3536 = 2.83 for solving a theorem.

      non-termination, 0.05 (~1.8% of a solve). Measured over steps 100-125 (6,656
      rollouts): a rollout that did not stop cleanly verified 0.1% of the time, spending
      a mean of 9.29 closed blocks to do it; one that stopped cleanly verified 44.6% of
      the time with 2.57. Not stopping is a ~450x worse bet and also the expensive one --
      the batch waits on its slowest rollout. Pricing it higher is tempting and wrong:
      the rollouts that run to the cap are the ones still learning to finish.

      Those rates were measured with "stopped cleanly" meaning EOS alone. The strict
      trigger also charges rows that stopped on EOS with a tail after their last block,
      so the CHARGED rate (lean/non_termination_rate) steps UP on the first step this
      lands, with no change in behaviour behind it. Compare it against
      lean/ends_with_eval_stop_rate and lean_stopped_on_eos, not against last week.

      excess blocks: a RAMP above 4, 0.02 PER BLOCK, capped at 0.40.

        min(cap, per_block * max(0, attempt_blocks - max_closed_blocks))

      READ THE UNITS. LEAN_EXCESS_BLOCKS_PENALTY used to be a FLAT charge of 0.10 for
      being over the threshold at all; it is now the PER-BLOCK increment and its default
      dropped to 0.05 and then to 0.02. The name did not change, so any config, notebook
      or run comparison carrying the old 0.1 now means "0.1 per excess block, saturating
      at the cap" -- 5x the intended slope, not the old behaviour.

      READ THE COUNT TOO. It is attempt_blocks (lean_block_attempt_count: every ```lean4
      opener, closed or abandoned), NOT lean_closed_blocks, which is what the flat charge
      priced and what lean/attempts_mean still reports. Pricing closed blocks made the
      ramp free to dodge and the dodge cheaper in tokens than honest behaviour: drop the
      intermediate closing fences and eight attempts scan as ONE closed block with the
      same scored body, the same Lean verdict and the same mask boundary, for 0.00
      instead of 0.20. Under the flat charge that was worth 0.10 once and was tolerable;
      under a ramp monotone in exactly the behaviour it prices, it was worth up to the
      full 0.40 = 1.13 advantage sigma, against 0.14 sigma for the termination behaviour
      the rest of this shaping exists to teach. The two counts differ only on rollouts
      that abandon a fence, so this changes nothing for a well-formed response.

      A TRAILING UNCLOSED OPENER IS NOT COUNTED. attempt_blocks is
      closed + intermediate-abandoned openers; the one opener a truncated response left
      dangling at the very end is excluded. It briefly was counted, and that was double
      pricing: a response cut off mid-fence already fails strict termination for exactly
      that opener and already pays no_termination_penalty for it, so the ramp was billing
      one truncation twice under two names -- on the long, hard, many-attempt rollouts,
      which is the exploration the threshold exists to leave alone. The laundering dodge
      is untouched, because a superseded opener is an INTERMEDIATE one and is still
      charged: eight attempts with the intermediate fences dropped still price as eight.
      See lean_block_attempt_count.

      P(verified | closed blocks), steps 100-125 of one training run,
      6,656 rollouts: 1 -> 52.2%, 2 -> 38.9%, 3 -> 28.2%, 4 -> 25.0%, 5 -> 15.2%,
      6 -> 13.6%, 7 -> 9.3%, 8+ -> 3.9%, with 17.3% of rollouts spending 8+ blocks.
      Measured over CLOSED blocks, which is what was logged at the time; the ramp is
      charged on attempts, and the two agree on every rollout that closes what it opens.
      The threshold is where P(verified) stops paying, so if abandoned openers turn out
      to be common in a way closed blocks were not, re-measure before re-tuning it.
      Self-repair pays through the fourth attempt and stops paying after it, and the
      cost of not stopping keeps growing after that -- a 20-block rollout is 20 Lean
      compiles and it holds up the whole batch, which waits on its slowest row.

      Flat was the wrong shape for that: it priced the 5th block and then made blocks
      6..20 free, so once a rollout had paid the toll it had no reason to stop grinding.
      The ramp keeps the charge proportional to the waste -- at the shipped 0.02 per
      block, 5 attempts pays 0.02, 8 pays 0.08, and 24 and beyond saturate at 0.40. It
      still leaves attempts 2-4 free, which is the feedback-learning behaviour this
      project is trying to grow; the gradient toward "fewer attempts in general" that
      flat was chosen to avoid only appears at block 5, where P(verified) has already
      fallen to 15.2%.

      THE SLOPE WAS 0.05 AND IS NOW 0.02, because 0.05 was discouraging exploration on
      hard problems. On a theorem the policy cannot yet prove, attempt 7 is the model
      TRYING, not the model wasting -- and the ramp was charging it 0.57 advantage units
      by attempt 8 (0.20 / 0.3536) against 2.83 for actually proving something. At 0.02
      that same 8-attempt rollout pays 0.08 = 0.226 advantage units: still a real
      gradient toward finishing, no longer a reason to abandon a hard problem early. The
      cap and the threshold did not move, so the only thing that changed is where the
      ramp saturates -- 24 attempts rather than 12 -- and the worst verified score is
      set by the CAP and not the slope: 1.0 - 0.40 - 0.15 = 0.45 at the shipped price.

    The CAP is not a nicety, it is what keeps the invariant true. Unbounded, a 24-block
    rollout deducts 1.00 and a VERIFIED proof lands at or below the 0.0 an honest failure
    scores -- the policy would learn that solving the theorem is worth less than not
    rambling. At 0.40 the worst verified rollout is 1.0 - 0.40 - 0.15 = 0.45, still
    comfortably the best thing that can happen to a row. The constructor refuses a
    configuration where cap + non-termination reaches 1.0, so this cannot be a runtime
    surprise. A per-block increment larger than the cap is legal and degenerates to the
    old flat charge at the cap's value.

    Neither term reads the status, so neither can reorder the ladder: every outcome moves
    down by the same amount under the same response shape. That is why the GIVE-UP charge
    is a separate function (_give_up_penalty) rather than a third return value here: it
    is gated on the verdict by design -- a one-shot SUCCESS is the ideal response and must
    never pay it -- so folding it in would break the property this paragraph asserts about
    the two terms above.
    """
    if not valid_reward:
        return 0.0, 0.0
    no_termination = 0.0 if terminated else float(no_termination_penalty)
    # max(0, ...) not an if: attempt_blocks < max_closed_blocks must contribute 0, never
    # a negative charge that would pay a rollout for writing fewer blocks than the budget.
    blocks_over = max(0, int(attempt_blocks) - int(max_closed_blocks))
    excess = min(
        float(excess_blocks_penalty_cap),
        float(excess_blocks_penalty) * blocks_over,
    )
    return no_termination, excess


def _give_up_penalty(
    *,
    valid_reward: bool,
    verified: bool,
    scored_lean_code: bool,
    closed_blocks: int,
    trailing_unclosed: bool,
    give_up_penalty: float,
    stopped_on_eos: bool = False,
    exempt_only_if_not_eos: bool = False,
) -> float:
    """Candidate charge for quitting after one unverified, checkable closed block.

    A verified response never pays. No-code is priced separately, including a
    comments-only closed block, so it must not also receive give-up. The final
    composition suppresses this candidate charge when construction is charged.

    Use the parser's trailing-unclosed flag rather than an opener count: a fence
    embedded in a comment must not buy a free retry exemption. Existing excess
    shaping still counts abandoned openers, so laundering many openers into one
    closed block can incur both give-up and excess shaping.

    With exempt_only_if_not_eos enabled, a trailing unclosed attempt exempts only
    a response that did not stop on EOS. A cap-truncated retry stays exempt, but
    appending an opener and choosing EOS cannot erase give-up from a response
    already paying nontermination. The default preserves legacy launch behavior.
    """
    if not valid_reward:
        return 0.0
    # The verdict, not the score. RENAMED_DECLARATION_REWARD is 0.0 today
    # (lean_code_utils), so "score > 0" would happen to agree right now -- which is
    # exactly why it is the wrong test: the constant has already been 0.7, and reading
    # the verdict is what keeps this gate correct if it moves again. A renamed
    # declaration is not a proof of the requested theorem, so a one-block rename IS a
    # give-up and pays, at whatever that constant is set to.
    if verified:
        return 0.0
    # Nothing reached Lean, so there was no attempt to give up ON. Already priced, at
    # twice this charge, by LEAN_NO_CODE_PENALTY. Checked before the block count because
    # a comments-only block is BOTH one closed block and no_lean_code.
    if not scored_lean_code:
        return 0.0
    # EXACTLY one: zero is no_lean_code's population, two or more is a rollout that
    # retried, which is the behaviour this term exists to protect.
    if int(closed_blocks) != 1:
        return 0.0
    # An unfinished retry receives the exemption only under the configured stop rule.
    if bool(trailing_unclosed) and not (
        exempt_only_if_not_eos and stopped_on_eos
    ):
        return 0.0
    return float(give_up_penalty)


@dataclass(frozen=True)
class RewardResult:
    score: float
    valid_reward: bool
    status: str
    lean_error_kind: str = ""
    # Coverage of the `#print axioms` gate: not_run | no_list | clean | forbidden.
    # no_list is the one to watch -- it means the gate silently did not fire.
    lean_axiom_probe: str = "not_run"
    attempts: int = 0
    lean_command_attempts: int = 0
    lean_retries: int = 0
    lean_timeouts: int = 0
    lean_candidate_timeouts: int = 0
    lean_feedback_fallback_timeouts: int = 0
    lean_setup_timeouts: int = 0
    lean_replay_timeouts: int = 0
    lean_replay_failures: int = 0
    lean_context_s: float = 0.0
    lean_verify_s: float = 0.0
    lean_total_s: float = 0.0
    lean_cache_hit: bool = False
    lean_context_cache_hit: bool = False
    lean_code_chars: int = 0
    raw_lean_code: str = ""
    clean_lean_code: str = ""
    canonical_annotated_code: str = ""
    # How well the model's PREDICTED compiler feedback matched Lean's real output. Empty
    # when there is no canonical annotation to compare against. Scored, never rewarded:
    # feeding this into the reward would train the model to write feedback it can predict
    # rather than proofs it can complete.
    # Defaults to the FULL unscored key set, never {}. verl builds one array per
    # reward-info key across the whole batch and indexes every row by every key, so a
    # RewardResult constructed on any path that skips the scorer must still carry the
    # same keys or the run dies with KeyError mid-batch.
    feedback_quality: dict = field(
        default_factory=lambda: dict(FEEDBACK_QUALITY_UNSCORED)
    )
    feedback_spans: tuple[tuple[int, int], ...] = ()
    error_feedback_spans: tuple[tuple[int, int], ...] = ()
    has_canonical_feedback: bool = False
    canonical_feedback_s: float = 0.0
    canonical_feedback_status: str = "disabled"
    feedback_fallback: bool = False
    feedback_fallback_s: float = 0.0
    theorem_statement_target: str = ""


@dataclass(frozen=True)
class PrecheckResult:
    """Everything decided about a response BEFORE any Lean process is involved.

    ``status`` is None when the candidate reached the Lean ladder; otherwise it is the
    rung that fired (no_lean_code, contains_sorry, ...), with the score and
    valid_reward the ladder assigns to it. The code fields are the three forms of the
    candidate every later stage reads: ``lean_code`` is judged, ``execution_code`` is
    run, ``clean_lean_code`` is what a learned evaluator sees.
    """

    status: str | None
    score: float
    valid_reward: bool
    raw_lean_code: str
    clean_lean_code: str
    lean_code: str
    execution_code: str
    problem_lean: str
    theorem_statement_target: str
    lean_code_chars: int


@dataclass
class PreparedItem:
    """One decoded rollout plus every text-only fact the reward reads off it."""

    response_str: str
    valid_len: int
    stopped_on_eos: bool
    terminated: bool
    uid: str
    question: str
    response_shape: dict


class LeanRewardManager(RewardManagerBase):
    """
    Async reward manager that verifies Lean 4 proofs using LeanInteract.

    verl calls run_single concurrently for all responses in a batch via
    asyncio.gather, so blocking pool.run() calls are offloaded to a thread
    executor. The LeanServerPool with N workers handles parallelism.

    Import and exact problem-context environments are cached by content. Lean
    outputs that are never referenced again are removed from ReplaySessionCache.
    """

    # Shared pool across all instances in the same process.
    _pool: LeanServerPool | None = None
    _pool_lock = threading.Lock()
    _pool_signature: tuple[Any, ...] | None = None
    _executor: ThreadPoolExecutor | None = None
    _executor_lock = threading.Lock()
    _executor_workers: int | None = None

    # Canonical import block -> retained environment. Exact post-import
    # context content -> retained environment. These are the only replay
    # environments kept for the lifetime of a reward actor.
    _lock_stripe_count = 256
    _header_cache: dict[str, int] = {}
    _header_failures: OrderedDict[str, float] = OrderedDict()
    _header_locks = tuple(threading.Lock() for _ in range(_lock_stripe_count))
    _header_meta_lock = threading.Lock()
    _materialized_headers: set[str] = set()
    _context_cache: dict[str, int] = {}
    _context_failures: OrderedDict[str, float] = OrderedDict()
    _context_locks = tuple(threading.Lock() for _ in range(_lock_stripe_count))
    _context_meta_lock = threading.Lock()

    # Sanitized problem source hash -> expected declaration and reusable env.
    _problem_cache: OrderedDict[str, ProblemContext] = OrderedDict()
    _problem_locks = tuple(threading.Lock() for _ in range(_lock_stripe_count))
    _problem_meta_lock = threading.Lock()
    _candidate_signature_cache: OrderedDict[str, bool] = OrderedDict()
    _candidate_signature_lock = threading.Lock()
    _dump_lock = threading.Lock()
    _dump_count = 0

    def __init__(self, config, tokenizer, compute_score, **kwargs):
        """Read every Lean knob from the environment.

        Configuration arrives as env vars rather than through the verl config because
        the reward manager is loaded by path into a Ray actor (see the module
        docstring), so grpo.sh is the only place that can reach it."""
        super().__init__(config, tokenizer, compute_score)
        # Before any Lean process is started: a REPL's reply is read with a bound and the
        # REPL is stopped with one signal, the memory check before each command does not
        # read the whole process table, and stopped REPLs do not stay in it (see
        # keep_lean_processes_cheap in utils/lean_cache_utils.py).
        keep_lean_processes_cheap()
        self.lean_version = os.environ.get("LEAN_VERSION", "v4.15.0")
        self.lean_num_workers = int(os.environ.get("LEAN_NUM_WORKERS", "64"))
        self.lean_timeout = int(os.environ.get("LEAN_TIMEOUT", "60"))
        self.lean_retry_attempts = int(os.environ.get("LEAN_RETRY_ATTEMPTS", "2"))
        self.lean_retry_sleep = float(os.environ.get("LEAN_RETRY_SLEEP", "1.0"))
        self.lean_replay_timeout = int(os.environ.get("LEAN_REPLAY_TIMEOUT", "120"))
        self.lean_strip_comments = _env_bool("LEAN_STRIP_COMMENTS", True)
        self.lean_max_heartbeats = int(os.environ.get("LEAN_MAX_HEARTBEATS", "800000"))
        self.lean_max_verify_chars = int(os.environ.get("LEAN_MAX_VERIFY_CHARS", "0"))
        # Paper's lambda_timeout. A candidate-phase wall-clock timeout is priced as a
        # small negative reward instead of being masked out; 0.0 disables it. Masking it
        # is not neutral -- a masked row gets no gradient while its honest-failure
        # siblings get a negative advantage, so timing out currently escapes punishment.
        self.lean_timeout_penalty = float(os.environ.get("LEAN_TIMEOUT_PENALTY", "0.02"))
        if not math.isfinite(self.lean_timeout_penalty) or self.lean_timeout_penalty < 0.0:
            raise ValueError(
                "LEAN_TIMEOUT_PENALTY must be a finite non-negative float (0 disables), "
                f"got {self.lean_timeout_penalty!r}"
            )
        # Priced separately from a timeout, because they are not the same failure.
        # Measured over 2,254 rollouts:
        #
        #   status          p50 tokens   lean code chars   closed blocks   p50 verify_s
        #   verified             3,012             1,839             1.7            2.1
        #   lean_timeout         4,677             2,404             1.7           60.6
        #   no_lean_code        24,576                 0             0.3            0.0
        #
        # A timeout looks like a VERIFIED proof -- same closed-block count, and MORE Lean
        # code than proofs that succeed. It is an ambitious proof Lean could not finish in
        # the wall budget, and pricing it hard teaches the policy to avoid the expensive
        # tactics hard theorems need. no_lean_code is the opposite: it burns the entire
        # generation budget (p50 sits exactly on the cap) and emits zero Lean.
        #
        # Sizing: GRPO normalises advantage by max(group_std, 1/sqrt(ROLLOUT_N)) = 0.3536,
        # so a penalty p is worth p/0.3536 advantage units against 1.0/0.3536 = 2.83 for
        # solving a theorem. At 0.02 producing 24k tokens of unparseable output costs 2% of
        # what a proof is worth; at 0.1 it costs ~10%. Still far too small to outweigh a
        # solve, which is the point -- it is a guardrail against the degenerate mode, not a
        # deterrent against trying.
        self.lean_no_code_penalty = float(
            os.environ.get("LEAN_NO_CODE_PENALTY", str(self.lean_timeout_penalty))
        )
        if not math.isfinite(self.lean_no_code_penalty) or self.lean_no_code_penalty < 0.0:
            raise ValueError(
                "LEAN_NO_CODE_PENALTY must be a finite non-negative float (0 disables), "
                f"got {self.lean_no_code_penalty!r}"
            )
        # Response-SHAPE shaping, additive on top of the ladder. Both compose with every
        # outcome including verified; see _shaping_penalty for the measurements behind
        # the two defaults. Parsed exactly like the two penalties above -- finite,
        # non-negative, 0 disables -- and deliberately NOT chained off either of them:
        # coupling knobs is what tests/test_lean_penalty_decoupling.py exists to prevent.
        self.lean_no_termination_penalty = float(
            os.environ.get("LEAN_NO_TERMINATION_PENALTY", "0.0")
        )
        if (
            not math.isfinite(self.lean_no_termination_penalty)
            or self.lean_no_termination_penalty < 0.0
        ):
            raise ValueError(
                "LEAN_NO_TERMINATION_PENALTY must be a finite non-negative float "
                f"(0 disables), got {self.lean_no_termination_penalty!r}"
            )
        # SEMANTIC CHANGE, same name: this used to be the FLAT charge for exceeding
        # LEAN_MAX_CLOSED_BLOCKS. It is now the PER-BLOCK increment of a ramp, and its
        # default fell 0.1 -> 0.05 -> 0.02. An old config that still passes 0.1 is not
        # requesting the old behaviour, it is requesting 5x this slope. See
        # _shaping_penalty for the P(verified | closed blocks) table behind the shape.
        #
        # 0.05 -> 0.02, deliberately: at 0.05 the ramp was discouraging EXPLORATION on
        # hard problems. Extra attempts on a theorem the policy cannot yet do are the
        # model trying, not the model wasting, and a slope steep enough to change that
        # behaviour is a slope steep enough to teach "give up early". GRPO divides by the
        # 0.3536 std floor, so an 8-attempt rollout now pays 4 * 0.02 = 0.08 = 0.226
        # advantage units against 2.83 for a verified proof, where before it paid 0.20 =
        # 0.57. The cap is unchanged at 0.40 and now binds at 24 attempts instead of 12,
        # and the threshold is unchanged at 4, so attempts 2-4 remain free exactly as
        # before. The worst verified score does not move: it is set by the CAP, not the
        # slope, and stays 1.0 - 0.4 - 0.15 = 0.45.
        self.lean_excess_blocks_penalty = float(
            os.environ.get("LEAN_EXCESS_BLOCKS_PENALTY", "0.02")
        )
        if (
            not math.isfinite(self.lean_excess_blocks_penalty)
            or self.lean_excess_blocks_penalty < 0.0
        ):
            raise ValueError(
                "LEAN_EXCESS_BLOCKS_PENALTY is now the PER-BLOCK increment of the "
                "excess-block ramp (it was a flat charge; default 0.1 -> 0.05 -> 0.02) "
                "and must be a finite non-negative float (0 disables the rule), got "
                f"{self.lean_excess_blocks_penalty!r}"
            )
        # The ramp's ceiling, and the reason the verified-outranks-everything invariant
        # survives contact with a 24-block rollout: without it that row deducts 1.00 and
        # a verified proof ranks at or below an honest failure. 0.4 puts the worst
        # verified rollout at 1.0 - 0.4 - 0.15 = 0.45.
        #
        # There is deliberately no "unbounded" setting. 0 caps the charge at 0 and so
        # disables the rule, which is the same thing LEAN_EXCESS_BLOCKS_PENALTY=0 does.
        self.lean_excess_blocks_penalty_cap = float(
            os.environ.get("LEAN_EXCESS_BLOCKS_PENALTY_CAP", "0.4")
        )
        if (
            not math.isfinite(self.lean_excess_blocks_penalty_cap)
            or self.lean_excess_blocks_penalty_cap < 0.0
        ):
            raise ValueError(
                "LEAN_EXCESS_BLOCKS_PENALTY_CAP must be a finite non-negative float "
                "(it is the ceiling on the per-block excess ramp; 0 disables the rule, "
                f"there is no unbounded setting), got "
                f"{self.lean_excess_blocks_penalty_cap!r}"
            )
        # The other end of the same ramp: what it costs to stop after ONE failed attempt.
        #
        # Measured over steps 100-125 (6,656 rollouts), 16.4% of ALL rollouts are "failed,
        # exactly one closed block, never opened a second" and 100% of them terminate
        # cleanly -- so they paid nothing at all before this knob, while the excess ramp
        # was busy pricing the rollouts that kept trying. In the 44.1% of groups with no
        # verified rollout that made the shaping teach "give up": the ramp was the only
        # thing separating rows, corr(attempts, advantage) was -0.552, and a 1-attempt
        # failure earned +0.049 advantage for quitting.
        #
        # 0.05 is 0.141 advantage units at the 0.3536 std floor. Verified rows never
        # pay it, so the verified floor is still bounded by nontermination + excess.
        # Abandoned openers can make one closed block also incur the excess ramp.
        # The construction revision below replaces an overlapping give-up charge.
        # Zero disables give-up independently of the other coefficients.
        self.lean_give_up_penalty = float(
            os.environ.get("LEAN_GIVE_UP_PENALTY", "0.0")
        )
        # Flat charge when >= 30 mixed-script characters appear ANYWHERE in the response
        # (mixed_script_anywhere -- the "loose" detector, not the tail-window alarm).
        # Applied INDEPENDENTLY of every other charge and -- deliberately -- to VERIFIED
        # rows too. Enabling it therefore BREAKS the verified-floor invariant this file
        # otherwise enforces: at 0.5 the worst verified row scores 1.0 - 0.15 - 0.40
        # - 0.5 = -0.05, below an honest clean failure. That is the intent: a success
        # dragging gibberish must lose to clean work. Second known cost: this trains the
        # policy against the same script families the corruption alarms read, so once
        # nonzero, lean/corruption_rate and lean/gibberish_rate stop being neutral
        # diagnostics; actor/entropy remains the ungameable canary. 0 (the default)
        # disables the charge and leaves the reward unchanged.
        self.lean_gibberish_penalty = float(
            os.environ.get("LEAN_GIBBERISH_PENALTY", "0.0")
        )
        if (
            not math.isfinite(self.lean_gibberish_penalty)
            or self.lean_gibberish_penalty < 0.0
        ):
            raise ValueError(
                "LEAN_GIBBERISH_PENALTY must be a finite non-negative float (0 disables), "
                f"got {self.lean_gibberish_penalty!r}"
            )
        if self.lean_gibberish_penalty > 0.0:
            print(
                f"[lean_reward] LEAN_GIBBERISH_PENALTY={self.lean_gibberish_penalty}: "
                "mixed-script responses are charged, INCLUDING verified rows -- the "
                "verified-floor invariant (worst verified 0.45 > best failure 0.0) is "
                "intentionally void, and mixed-script metrics are now trained against.",
                flush=True,
            )
        if (
            not math.isfinite(self.lean_give_up_penalty)
            or self.lean_give_up_penalty < 0.0
        ):
            raise ValueError(
                "LEAN_GIVE_UP_PENALTY must be a finite non-negative float (0 disables; "
                "it is charged on a rollout that failed with exactly one closed ```lean4 "
                f"block and never opened a second), got {self.lean_give_up_penalty!r}"
            )
        # Construction penalty of Eq. 1 (default 0.2; 0 disables the revision). A
        # construction charge replaces give-up and the old no-code base deduction;
        # nontermination remains additive. Verified responses are always exempt.
        self.lean_construction_penalty = float(
            os.environ.get("LEAN_CONSTRUCTION_PENALTY", "0.2")
        )
        if (
            not math.isfinite(self.lean_construction_penalty)
            or self.lean_construction_penalty < 0.0
        ):
            raise ValueError(
                "LEAN_CONSTRUCTION_PENALTY must be a finite non-negative float "
                f"(0 disables the revision), got {self.lean_construction_penalty!r}"
            )
        if 0.0 < self.lean_construction_penalty < self.lean_give_up_penalty:
            raise ValueError(
                "Enabled LEAN_CONSTRUCTION_PENALTY must be at least "
                "LEAN_GIVE_UP_PENALTY so construction replaces the smaller charge"
            )
        self.lean_give_up_exempt_only_if_not_eos = _env_bool(
            "LEAN_GIVE_UP_EXEMPT_ONLY_IF_NOT_EOS", False
        )
        # The count a response must EXCEED, so 4 prices the 5th closed block and later.
        self.lean_max_closed_blocks = int(
            os.environ.get("LEAN_MAX_CLOSED_BLOCKS", "4")
        )
        if self.lean_max_closed_blocks < 1:
            raise ValueError(
                "LEAN_MAX_CLOSED_BLOCKS must be an integer >= 1 (a response is penalised "
                f"when it exceeds this many closed blocks), got "
                f"{self.lean_max_closed_blocks!r}"
            )
        # How much whitespace may follow the closing fence and the row still count as
        # having stopped AT its proof. Condition 3 of strict termination used to accept
        # any amount, which priced "end on the fence and stop" the same as "end on the
        # fence and then emit a kilobyte of newlines" -- unscored post-proof tokens at
        # zero cost, which is what the mask and the non-termination penalty exist to
        # stop. 3 is the width of the shapes the SFT format produces ("```", "```\n",
        # "```\n\n") plus a character of slack.
        #
        # 0 is legal and means no trailing whitespace at all; unlike the block threshold
        # there is no "disables the rule" setting, because a smaller bound is a STRICTER
        # rule, not a weaker one. Over the bound the row simply is not terminated and
        # pays LEAN_NO_TERMINATION_PENALTY -- no new charge is introduced here.
        self.lean_max_trailing_ws = int(
            os.environ.get("LEAN_MAX_TRAILING_WS", str(DEFAULT_MAX_TRAILING_WS))
        )
        if self.lean_max_trailing_ws < 0:
            raise ValueError(
                "LEAN_MAX_TRAILING_WS must be an integer >= 0 (whitespace characters "
                "tolerated after the last closed ```lean4 block before a response stops "
                f"counting as terminated; 0 tolerates none), got "
                f"{self.lean_max_trailing_ws!r}"
            )
        # The invariant the whole reward rests on: a verified rollout must outrank every
        # unverified one, or the policy learns that actually solving the theorem is
        # optional. The best non-verified score is 0.0 (an honest failed proof) and the
        # worst verified one is 1.0 minus the largest shaping charge a single row can
        # take, which is the non-termination penalty plus the excess ramp's CAP -- the
        # per-block increment is irrelevant here because the cap bounds it. At
        # 0.15 + 0.40 = 0.55 the worst verified rollout scores 0.45, comfortably
        # above the 0.0 an honest failure earns.
        #
        # Checked here, at startup, because the alternative is discovering it in W&B on
        # the one run there is time for.
        if (
            self.lean_no_termination_penalty + self.lean_excess_blocks_penalty_cap
            >= 1.0
        ):
            raise ValueError(
                "LEAN_NO_TERMINATION_PENALTY + LEAN_EXCESS_BLOCKS_PENALTY_CAP must sum "
                "to less than 1.0, or a verified proof can score at or below an honest "
                f"failure; got {self.lean_no_termination_penalty!r} + "
                f"{self.lean_excess_blocks_penalty_cap!r} (the cap, not "
                "LEAN_EXCESS_BLOCKS_PENALTY, bounds the excess ramp)"
            )
        # Resolved once: the tokenizer is fixed for the life of the manager, and this is
        # on the per-rollout path.
        self.lean_eos_token_ids = _eos_token_ids(tokenizer)
        # Stop STRINGS (not ids: nothing in the verl config carries stop_token_ids) make
        # a legitimate finish that carries no EOS id, which strict termination would
        # charge 0.05 for. grpo.sh unsets VERL_VLLM_STOP, so this is False on every
        # shipped configuration; if someone re-enables it, _response_stopped degrades to
        # the old permissive length test rather than penalising every clean rollout.
        self.lean_stop_strings_enabled = bool(
            (os.environ.get("VERL_VLLM_STOP") or "").strip()
        )
        self.lean_header_cache_mode = os.environ.get(
            "LEAN_HEADER_CACHE_MODE", "off"
        ).strip().lower()
        if self.lean_header_cache_mode not in {"adaptive", "off"}:
            raise ValueError(
                "LEAN_HEADER_CACHE_MODE must be 'adaptive' or 'off'; strict "
                "header checks belong in the train-data preflight."
            )
        self.lean_primary_header = canonical_import_header(
            os.environ.get("LEAN_PRIMARY_IMPORTS", "Mathlib,Aesop")
        )
        self.lean_incremental_optimization = _env_bool(
            "LEAN_INCREMENTAL_OPTIMIZATION", True
        )
        self.lean_warm_primary_header = _env_bool(
            "LEAN_WARM_PRIMARY_HEADER", False
        )
        self.lean_parallel_elaboration = _env_bool(
            "LEAN_PARALLEL_ELABORATION", False
        )
        self.lean_max_total_memory = float(
            os.environ.get("LEAN_MAX_TOTAL_MEMORY", "0.9")
        )
        process_memory = os.environ.get("LEAN_MAX_PROCESS_MEMORY", "0.85").strip()
        self.lean_max_process_memory = (
            float(process_memory) if process_memory else None
        )
        hard_limit = int(os.environ.get("LEAN_MEMORY_HARD_LIMIT_MB", "16384"))
        self.lean_memory_hard_limit_mb = hard_limit if hard_limit > 0 else None
        self.lean_max_header_cache_entries = int(
            os.environ.get("LEAN_MAX_HEADER_CACHE_ENTRIES", "64")
        )
        self.lean_max_context_cache_entries = int(
            os.environ.get("LEAN_MAX_CONTEXT_CACHE_ENTRIES", "4096")
        )
        self.lean_max_problem_cache_entries = int(
            os.environ.get("LEAN_MAX_PROBLEM_CACHE_ENTRIES", "16384")
        )
        self.lean_max_signature_cache_entries = int(
            os.environ.get("LEAN_MAX_SIGNATURE_CACHE_ENTRIES", "8192")
        )
        self.lean_cache_failure_ttl = float(
            os.environ.get("LEAN_CACHE_FAILURE_TTL", "60")
        )
        self.feedback_aux_enabled = _env_bool("LEAN_FEEDBACK_AUX", False)
        self.feedback_include_invalid = _env_bool("LEAN_FEEDBACK_INCLUDE_INVALID", True)
        self.feedback_fallback_timeout = int(
            os.environ.get("LEAN_FEEDBACK_FALLBACK_TIMEOUT", "5")
        )
        self.feedback_fallback_on_timeout = _env_bool(
            "LEAN_FEEDBACK_FALLBACK_ON_TIMEOUT", False
        )
        self.dump_dir = os.environ.get("LEAN_REWARD_DUMP_DIR", "")
        self.dump_max = int(os.environ.get("LEAN_REWARD_DUMP_MAX", "64"))
        self._run_metrics_local = threading.local()
        if not 0.0 < self.lean_max_total_memory <= 1.0:
            raise ValueError("LEAN_MAX_TOTAL_MEMORY must be in (0, 1].")
        if self.lean_max_process_memory is not None and not (
            0.0 < self.lean_max_process_memory <= 1.0
        ):
            raise ValueError("LEAN_MAX_PROCESS_MEMORY must be empty or in (0, 1].")
        if (
            self.lean_max_process_memory is not None
            and self.lean_memory_hard_limit_mb is None
        ):
            raise ValueError(
                "LEAN_MEMORY_HARD_LIMIT_MB must be positive when "
                "LEAN_MAX_PROCESS_MEMORY is enabled."
            )
        if self.lean_warm_primary_header and not self.lean_incremental_optimization:
            raise ValueError(
                "LEAN_WARM_PRIMARY_HEADER requires "
                "LEAN_INCREMENTAL_OPTIMIZATION=1."
            )
        if self.lean_warm_primary_header and self.lean_header_cache_mode != "off":
            raise ValueError(
                "LEAN_WARM_PRIMARY_HEADER requires LEAN_HEADER_CACHE_MODE=off; "
                "adaptive mode already materializes a replayable primary header."
            )
        for name, value in (
            ("LEAN_REPLAY_TIMEOUT", self.lean_replay_timeout),
            ("LEAN_MAX_HEADER_CACHE_ENTRIES", self.lean_max_header_cache_entries),
            ("LEAN_MAX_CONTEXT_CACHE_ENTRIES", self.lean_max_context_cache_entries),
            ("LEAN_MAX_PROBLEM_CACHE_ENTRIES", self.lean_max_problem_cache_entries),
            ("LEAN_MAX_SIGNATURE_CACHE_ENTRIES", self.lean_max_signature_cache_entries),
            ("LEAN_CACHE_FAILURE_TTL", self.lean_cache_failure_ttl),
            ("LEAN_FEEDBACK_FALLBACK_TIMEOUT", self.feedback_fallback_timeout),
        ):
            if value <= 0:
                raise ValueError(f"{name} must be positive.")
        if _env_bool("LEAN_EAGER_INIT", True):
            self._get_pool()
            self._get_executor()

    def _lean_cutoff_active(self) -> bool:
        """Whether queued Lean work should be abandoned instead of started.

        Always False here. A subclass that races Lean against another labeller flips
        this once the other labeller has finished; _verify consults it before every
        Lean process interaction and returns the masked status ``lean_cutoff`` instead
        of starting work whose result would arrive too late to be used. Commands
        already running are never interrupted. Environment replay and cleanup may
        have separate budgets from the candidate command timeout."""
        return False

    def _precheck(self, response_str: str, question: str) -> PrecheckResult:
        """The cheap, deterministic rungs of the ladder: everything _verify decides
        from the text alone, before the problem context or a Lean process is touched.

        Order and semantics are exactly _verify's; it is split out so a caller that
        needs the candidate's code BEFORE Lean has run (to hand it to a learned
        evaluator, say) reads the same gates rather than a second copy of them."""
        raw_lean_code = _extract_last_lean_code(response_str) or ""
        clean_lean_code = self._clean_lean_code(raw_lean_code)
        problem_lean = self._sanitize_lean_code(_extract_lean_code(question) or question)
        theorem_statement_target = _theorem_statement_ce_target(problem_lean)
        lean_code = self._sanitize_lean_code(clean_lean_code)
        execution_code = self._execution_lean_code(clean_lean_code)
        lean_code_chars = len(lean_code)

        def done(status: str | None, score: float = 0.0, valid_reward: bool = True) -> PrecheckResult:
            return PrecheckResult(
                status=status,
                score=score,
                valid_reward=valid_reward,
                raw_lean_code=raw_lean_code,
                clean_lean_code=clean_lean_code,
                lean_code=lean_code,
                execution_code=execution_code,
                problem_lean=problem_lean,
                theorem_statement_target=theorem_statement_target,
                lean_code_chars=lean_code_chars,
            )

        if not lean_code:
            # Same price as a timeout, and for the same reason: the rollout spent its
            # whole generation budget and produced nothing a checker can look at. These
            # are the runaway responses that loop on predicted /- <feedback> -/ blocks
            # until truncation -- 10.5% of rows -- so leaving them at a flat 0.0 makes
            # them indistinguishable from an honest failed proof that at least tried.
            return done("no_lean_code", -self.lean_no_code_penalty, True)
        if self.lean_max_verify_chars > 0 and lean_code_chars > self.lean_max_verify_chars:
            return done("too_long_to_verify", 0.0, False)
        if SORRY_RE.search(lean_code):
            return done("contains_sorry")
        if ADMIT_RE.search(lean_code):
            return done("contains_admit")
        if ESCAPE_HATCH_RE.search(lean_code):
            return done("escape_hatch")
        if not _has_lean_declaration(lean_code):
            return done("missing_declaration")

        expected_name = _target_declaration_name(problem_lean)
        candidate_names = _declaration_names(lean_code)
        if expected_name and expected_name not in candidate_names:
            return done("wrong_declaration_name")
        return done(None)

    def _sanitize_lean_code(self, code: str) -> str:
        """Lean source as it will be JUDGED: annotations gone, comments optionally
        stripped, and maxHeartbeats capped so one pathological proof cannot hold a
        worker for the whole run."""
        clean = remove_feedback_and_state_blocks(code or "")
        lean_code = _strip_lean_comments(clean) if self.lean_strip_comments else clean.strip()
        return _replace_max_heartbeats(lean_code, self.lean_max_heartbeats).strip()

    def _clean_lean_code(self, code: str) -> str:
        """The model's Lean source with its own predicted feedback removed, but
        otherwise untouched -- this is what gets re-annotated with Lean's real output."""
        return remove_feedback_and_state_blocks(code or "").strip()

    def _execution_lean_code(self, clean_code: str) -> str:
        """Lean source as it will be RUN: like the sanitized form but keeping
        comments, since a comment can carry a `set_option` that changes elaboration."""
        return _replace_max_heartbeats(
            clean_code, self.lean_max_heartbeats
        ).strip()

    def _run_with_retries(
        self,
        cmd: Command,
        timeout: int | float,
        *,
        phase: str = "setup",
    ) -> tuple[object, int]:
        """Run one Lean command, retrying transient failures.

        A proof-command timeout is deliberately NOT retried: it is not transient, and
        retrying only doubles the tail latency of the slowest rollouts. Replay and
        worker failures are transient and are retried.

        On give-up this raises LeanInfrastructureError carrying the TERMINAL attempt's
        provenance (phase / timed_out / replay_failed), which is what decides whether
        the row is priced as a policy timeout or masked as our own failure."""
        last_error: Exception | None = None
        # all_tactics collection is ours, not the policy's; see is_policy_attributable_timeout.
        instrumented = bool(getattr(cmd, "all_tactics", False))
        last_timed_out = False
        last_timed_out_typed = False
        last_replay_failed = False
        attempts = max(1, self.lean_retry_attempts)
        actual_attempts = 0
        for attempt in range(1, attempts + 1):
            if self._lean_cutoff_active():
                raise LeanCutoffError("evaluator completed before Lean command started")
            actual_attempts = attempt
            metrics = getattr(self._run_metrics_local, "current", None)
            if metrics is not None:
                metrics.command_attempts += 1
            try:
                result = self._run_lean_command(cmd, timeout)
                if isinstance(result, LeanError) and _looks_like_infra_error(result):
                    last_error = RuntimeError(result.message)
                    timed_out = _looks_like_timeout_error(result)
                    last_timed_out = timed_out
                    last_timed_out_typed = False
                    last_replay_failed = False
                    if metrics is not None and timed_out:
                        metrics.record_timeout(phase)
                    if attempt < attempts and not timed_out:
                        if metrics is not None:
                            metrics.retries += 1
                        sleep(self.lean_retry_sleep)
                        continue
                    break
                return result, attempt
            except LeanCutoffError:
                raise
            except Exception as exc:
                last_error = exc
                timed_out = _exception_chain_contains(exc, TimeoutError)
                replay_failed = _exception_chain_contains(
                    exc, ReplayMaterializationError
                )
                last_timed_out = timed_out
                last_timed_out_typed = timed_out
                last_replay_failed = replay_failed
                if metrics is not None:
                    if timed_out:
                        metrics.record_timeout(phase, replay=replay_failed)
                    if replay_failed:
                        metrics.replay_failures += 1
                # Retrying a proof-command timeout only doubles the tail. Replay
                # and other worker failures are transient enough to retry.
                retryable = replay_failed or not timed_out
                if attempt < attempts and retryable:
                    if metrics is not None:
                        metrics.retries += 1
                    sleep(self.lean_retry_sleep)
                    continue
                break
        raise LeanInfrastructureError(
            actual_attempts,
            last_error,
            phase=phase,
            timed_out=last_timed_out,
            timed_out_typed=last_timed_out_typed,
            replay_failed=last_replay_failed,
            instrumented=instrumented,
        ) from last_error

    # ------------------------------------------------------------------
    # Pool management
    # ------------------------------------------------------------------

    _pool_backend = "standard"

    def _run_lean_command(self, cmd: Command, timeout: int | float):
        return self._get_pool().run(cmd, timeout=timeout)

    def _create_lean_pool(self, config: LeanREPLConfig) -> LeanServerPool:
        return LeanServerPool(
            config,
            num_workers=self.lean_num_workers,
            max_total_memory=self.lean_max_total_memory,
            max_process_memory=self.lean_max_process_memory,
        )

    def _get_executor(self) -> ThreadPoolExecutor:
        """The shared thread pool, sized to the CPUs this process may actually use.

        Class-scoped and built once: the reward manager is re-instantiated per batch by
        verl, but the Lean workers behind it must outlive any single batch."""
        requested = int(
            os.environ.get("LEAN_EXECUTOR_WORKERS", str(self.lean_num_workers))
        )
        workers = max(1, min(requested, self.lean_num_workers, _cpu_affinity_count()))
        if LeanRewardManager._executor is None:
            with LeanRewardManager._executor_lock:
                if LeanRewardManager._executor is None:
                    LeanRewardManager._executor = ThreadPoolExecutor(
                        max_workers=workers,
                        thread_name_prefix="lean-reward",
                    )
                    LeanRewardManager._executor_workers = workers
        elif LeanRewardManager._executor_workers != workers:
            raise RuntimeError(
                "Lean reward executor already exists with "
                f"{LeanRewardManager._executor_workers} workers, requested {workers}."
            )
        return LeanRewardManager._executor

    def _get_pool(self) -> LeanServerPool:
        """The shared LeanServerPool, rebuilt only if its configuration changed.

        Starting a pool means starting Lean processes and paying for Mathlib, so the
        pool and its caches live at class scope for the whole life of the Ray actor.
        The signature tuple is what decides "same configuration"; anything that would
        change Lean's behaviour has to appear in it or a stale pool would be reused."""
        signature = (
            self._pool_backend,
            self.lean_version,
            self.lean_num_workers,
            self.lean_incremental_optimization,
            self.lean_warm_primary_header,
            self.lean_parallel_elaboration,
            self.lean_max_total_memory,
            self.lean_max_process_memory,
            self.lean_memory_hard_limit_mb,
            self.lean_replay_timeout,
            self.lean_max_header_cache_entries,
            self.lean_max_context_cache_entries,
            self.lean_max_problem_cache_entries,
            self.lean_max_signature_cache_entries,
            self.lean_cache_failure_ttl,
        )
        if LeanRewardManager._pool is None:
            with LeanRewardManager._pool_lock:
                if LeanRewardManager._pool is None:
                    project = TempRequireProject(
                        lean_version=self.lean_version, require="mathlib"
                    )
                    config = LeanREPLConfig(
                        project=project,
                        memory_hard_limit_mb=self.lean_memory_hard_limit_mb,
                        enable_incremental_optimization=(
                            self.lean_incremental_optimization
                        ),
                        enable_parallel_elaboration=self.lean_parallel_elaboration,
                    )
                    pool = self._create_lean_pool(config)
                    replay_cache = TimedReplaySessionCache(
                        replay_timeout=self.lean_replay_timeout,
                        warmup_command=(
                            self.lean_primary_header
                            if self.lean_warm_primary_header
                            else None
                        ),
                        warmup_timeout=self.lean_timeout,
                    )
                    pool.session_cache = replay_cache
                    for worker in pool._workers:
                        worker._session_cache = replay_cache
                    # Publish only the fully configured pool. The signature is
                    # set first so the recursive _get_pool() call made during
                    # primary-header preload sees a compatible configuration.
                    LeanRewardManager._pool_signature = signature
                    LeanRewardManager._pool = pool
                    if self.lean_header_cache_mode == "adaptive":
                        primary = self._get_or_build_header(
                            self.lean_primary_header,
                            materialize=True,
                        )
                        if primary.env is None:
                            print(
                                "Warning: Lean primary-header preload failed; "
                                "runtime verification will use safe full-source fallback.",
                                flush=True,
                            )
                    elif self.lean_warm_primary_header:
                        self._warm_primary_header_on_all_workers(pool, replay_cache)
        elif LeanRewardManager._pool_signature not in {None, signature}:
            raise RuntimeError(
                "Lean reward pool already exists with incompatible configuration: "
                f"{LeanRewardManager._pool_signature!r} != {signature!r}."
            )
        return LeanRewardManager._pool

    def _warm_primary_header_on_all_workers(
        self,
        pool: LeanServerPool,
        replay_cache: TimedReplaySessionCache,
    ) -> None:
        """Prime each REPL's import/header cache without retaining env IDs.

        Candidates still run as complete sources with ``env=None``. If warming
        one worker fails, that worker safely elaborates the import in its next
        command. This is deliberately independent of the explicit Python
        header/context cache so the two effects can be benchmarked separately.
        """
        workers = list(getattr(pool, "_workers", ()))
        setattr(pool, "_primary_header_warmup", replay_cache.warmup_stats)
        if not workers:
            return

        with ThreadPoolExecutor(max_workers=len(workers)) as executor:
            warmed = list(
                executor.map(
                    lambda worker: replay_cache.warm_server(
                        worker, restarted=False
                    ),
                    workers,
                )
            )
        failures = len(warmed) - sum(warmed)
        restart_failures = 0
        for worker, succeeded in zip(workers, warmed, strict=True):
            if succeeded:
                continue
            is_alive = getattr(worker, "is_alive", None)
            if not callable(is_alive) or is_alive():
                continue
            try:
                worker.start()
            except Exception:
                restart_failures += 1
        if failures:
            print(
                "Warning: Lean primary-header warm-up failed on "
                f"{failures}/{len(workers)} workers; those workers "
                "will use safe full-source incremental fallback.",
                flush=True,
            )
        if restart_failures:
            print(
                "Warning: could not immediately restart "
                f"{restart_failures}/{failures} workers after failed Lean "
                "primary-header warm-up; the pool will retry them on demand.",
                flush=True,
            )

    def _materialize_header_on_all_workers(
        self,
        canonical_header: str,
        env: int,
    ) -> None:
        """Push one header environment onto every worker in the pool.

        Without this the first proof to reach each worker pays for Mathlib again. Best
        effort: a worker that refuses simply rebuilds it on demand."""
        if canonical_header in LeanRewardManager._materialized_headers:
            return
        pool = LeanRewardManager._pool
        workers = list(getattr(pool, "_workers", ())) if pool is not None else []
        if not workers:
            return
        try:
            with ThreadPoolExecutor(max_workers=len(workers)) as executor:
                repl_ids = list(
                    executor.map(
                        lambda worker: pool.session_cache.get_repl_id(env, worker),
                        workers,
                    )
                )
            if not all(isinstance(value, int) and value >= 0 for value in repl_ids):
                raise RuntimeError(f"invalid materialized environments: {repl_ids!r}")
            LeanRewardManager._materialized_headers.add(canonical_header)
        except Exception as exc:
            print(
                "Warning: could not eagerly materialize the Lean primary header "
                f"on every worker ({type(exc).__name__}: {exc}); lazy replay remains enabled.",
                flush=True,
            )

    def _get_or_build_header(
        self,
        canonical_header: str,
        *,
        materialize: bool = False,
    ) -> ContextLookup:
        """Environment for a canonical import block, building it at most once.

        Failures are memoized with an expiry so a header that cannot be built does not
        stall every rollout that needs it, while still being retried eventually."""
        if self.lean_header_cache_mode == "off":
            return ContextLookup(None, False)

        with LeanRewardManager._header_meta_lock:
            cached = LeanRewardManager._header_cache.get(canonical_header)
            failed_until = LeanRewardManager._header_failures.get(canonical_header, 0)
            if failed_until and failed_until <= perf_counter():
                LeanRewardManager._header_failures.pop(canonical_header, None)
                failed_until = 0
        if cached is not None:
            if materialize:
                self._materialize_header_on_all_workers(canonical_header, cached)
            return ContextLookup(cached, True)
        if failed_until:
            return ContextLookup(None, False)

        lock = _striped_lock(LeanRewardManager._header_locks, canonical_header)
        with lock:
            with LeanRewardManager._header_meta_lock:
                cached = LeanRewardManager._header_cache.get(canonical_header)
                failed_until = LeanRewardManager._header_failures.get(
                    canonical_header, 0
                )
                if failed_until and failed_until <= perf_counter():
                    LeanRewardManager._header_failures.pop(canonical_header, None)
                    failed_until = 0
                cache_full = (
                    len(LeanRewardManager._header_cache)
                    >= self.lean_max_header_cache_entries
                )
            if cached is not None:
                if materialize:
                    self._materialize_header_on_all_workers(canonical_header, cached)
                return ContextLookup(cached, True)
            if failed_until or cache_full:
                return ContextLookup(None, False)

            result: Any = None
            try:
                result, _ = self._run_with_retries(
                    Command(cmd=canonical_header),
                    timeout=self.lean_timeout * 2,
                    phase="header",
                )
                if _response_has_errors(result):
                    evict_one_shot_environment(self._get_pool(), result)
                    with LeanRewardManager._header_meta_lock:
                        self._remember_failure_locked(
                            LeanRewardManager._header_failures,
                            canonical_header,
                            self.lean_max_header_cache_entries,
                        )
                    return ContextLookup(None, False)
                env = getattr(result, "env", None)
                if not isinstance(env, int):
                    with LeanRewardManager._header_meta_lock:
                        self._remember_failure_locked(
                            LeanRewardManager._header_failures,
                            canonical_header,
                            self.lean_max_header_cache_entries,
                        )
                    return ContextLookup(None, False)
                with LeanRewardManager._header_meta_lock:
                    if (
                        len(LeanRewardManager._header_cache)
                        >= self.lean_max_header_cache_entries
                    ):
                        evict_one_shot_environment(self._get_pool(), result)
                        return ContextLookup(None, False)
                    LeanRewardManager._header_cache[canonical_header] = env
                    LeanRewardManager._header_failures.pop(canonical_header, None)
                if materialize:
                    self._materialize_header_on_all_workers(canonical_header, env)
                return ContextLookup(env, False)
            except LeanCutoffError:
                raise
            except Exception:
                if result is not None:
                    evict_one_shot_environment(self._get_pool(), result)
                with LeanRewardManager._header_meta_lock:
                    self._remember_failure_locked(
                        LeanRewardManager._header_failures,
                        canonical_header,
                        self.lean_max_header_cache_entries,
                    )
                return ContextLookup(None, False)

    def _remember_failure_locked(
        self,
        failures: OrderedDict[str, float],
        key: str,
        max_entries: int,
    ) -> None:
        """Record a short-lived negative result while its meta lock is held."""
        failures[key] = perf_counter() + self.lean_cache_failure_ttl
        failures.move_to_end(key)
        while len(failures) > max_entries:
            failures.popitem(last=False)

    def _get_or_build_context(self, context_code: str) -> ContextLookup:
        """Environment for a problem's preamble (imports plus any definitions).

        Split from the header so that many problems sharing `import Mathlib` share one
        expensive environment and differ only in their cheap tail."""
        if self.lean_header_cache_mode == "off" or not context_code.strip():
            return ContextLookup(None, False)

        split = split_leading_import_block(context_code)
        base_env: int | None = None
        command_code = context_code
        cache_identity = f"full\0{context_code}"
        header_cache_hit = False
        if split is not None:
            header = self._get_or_build_header(split.canonical)
            if header.env is not None:
                base_env = header.env
                header_cache_hit = header.cache_hit
                command_code = split.body
                cache_identity = f"{split.canonical}\0{command_code}"
                if not command_code.strip():
                    return ContextLookup(base_env, header_cache_hit)

        key = hashlib.sha256(cache_identity.encode("utf-8")).hexdigest()
        with LeanRewardManager._context_meta_lock:
            cached = LeanRewardManager._context_cache.get(key)
            failed_until = LeanRewardManager._context_failures.get(key, 0)
            if failed_until and failed_until <= perf_counter():
                LeanRewardManager._context_failures.pop(key, None)
                failed_until = 0
        if cached is not None:
            return ContextLookup(cached, True)
        if failed_until:
            return ContextLookup(None, False)

        with LeanRewardManager._context_meta_lock:
            if (
                len(LeanRewardManager._context_cache)
                >= self.lean_max_context_cache_entries
            ):
                return ContextLookup(None, False)
        lock = _striped_lock(LeanRewardManager._context_locks, key)
        with lock:
            with LeanRewardManager._context_meta_lock:
                cached = LeanRewardManager._context_cache.get(key)
                failed_until = LeanRewardManager._context_failures.get(key, 0)
                if failed_until and failed_until <= perf_counter():
                    LeanRewardManager._context_failures.pop(key, None)
                    failed_until = 0
                cache_full = (
                    len(LeanRewardManager._context_cache)
                    >= self.lean_max_context_cache_entries
                )
            if cached is not None:
                return ContextLookup(cached, True)
            if failed_until or cache_full:
                return ContextLookup(None, False)

            result: Any = None
            try:
                result, _ = self._run_with_retries(
                    Command(cmd=command_code, env=base_env),
                    timeout=self.lean_timeout * 2,
                    phase="context",
                )
            except LeanCutoffError:
                raise
            except Exception:
                with LeanRewardManager._context_meta_lock:
                    self._remember_failure_locked(
                        LeanRewardManager._context_failures,
                        key,
                        self.lean_max_context_cache_entries,
                    )
                return ContextLookup(None, False)
            if _response_has_errors(result):
                evict_one_shot_environment(self._get_pool(), result)
                with LeanRewardManager._context_meta_lock:
                    self._remember_failure_locked(
                        LeanRewardManager._context_failures,
                        key,
                        self.lean_max_context_cache_entries,
                    )
                return ContextLookup(None, False)
            env = getattr(result, "env", None)
            if not isinstance(env, int):
                with LeanRewardManager._context_meta_lock:
                    self._remember_failure_locked(
                        LeanRewardManager._context_failures,
                        key,
                        self.lean_max_context_cache_entries,
                    )
                return ContextLookup(None, False)
            with LeanRewardManager._context_meta_lock:
                if (
                    len(LeanRewardManager._context_cache)
                    >= self.lean_max_context_cache_entries
                ):
                    evict_one_shot_environment(self._get_pool(), result)
                    return ContextLookup(None, False)
                LeanRewardManager._context_cache[key] = env
                LeanRewardManager._context_failures.pop(key, None)
            return ContextLookup(env, False)

    def _get_cached_problem(self, cache_key: str) -> ProblemContext | None:
        """Cached problem environment, dropping entries whose transient failure has expired.

        Also refreshes LRU order, so the problems being sampled stay resident."""
        with LeanRewardManager._problem_meta_lock:
            cached = LeanRewardManager._problem_cache.get(cache_key)
            if (
                cached is not None
                and cached.transient_failure_until_s
                and cached.transient_failure_until_s <= perf_counter()
            ):
                LeanRewardManager._problem_cache.pop(cache_key, None)
                cached = None
            if cached is not None:
                LeanRewardManager._problem_cache.move_to_end(cache_key)
            return cached

    def _cache_problem(self, cache_key: str, context: ProblemContext) -> None:
        """Store a problem environment, evicting least-recently-used entries over the cap."""
        with LeanRewardManager._problem_meta_lock:
            LeanRewardManager._problem_cache[cache_key] = context
            LeanRewardManager._problem_cache.move_to_end(cache_key)
            while (
                len(LeanRewardManager._problem_cache)
                > self.lean_max_problem_cache_entries
            ):
                LeanRewardManager._problem_cache.popitem(last=False)

    # ------------------------------------------------------------------
    # Problem context/declaration caching (thread-safe)
    # ------------------------------------------------------------------

    def _get_or_build_problem(
        self,
        cache_key: str,
        theorem_statement: str,
    ) -> ProblemLookup:
        """Return cached Lean context and expected declaration for this problem."""
        start = perf_counter()
        cached_context = self._get_cached_problem(cache_key)
        if cached_context is not None:
            return ProblemLookup(
                cached_context,
                cache_hit=True,
                context_cache_hit=cached_context.env is not None,
                elapsed_s=perf_counter() - start,
            )

        lock = _striped_lock(LeanRewardManager._problem_locks, cache_key)

        with lock:
            cached_context = self._get_cached_problem(cache_key)
            if cached_context is not None:
                return ProblemLookup(
                    cached_context,
                    cache_hit=True,
                    context_cache_hit=cached_context.env is not None,
                    elapsed_s=perf_counter() - start,
                )

            theorem_statement = _statement_for_declaration_elaboration(
                self._sanitize_lean_code(theorem_statement)
            )
            theorem_name = _target_declaration_name(theorem_statement)
            ctx_code, theorem_code, found_decl = _split_context_and_command(
                theorem_statement
            )
            if not found_decl or not theorem_code:
                context = ProblemContext(
                    None, None, theorem_name, _context_match_key(ctx_code)
                )
                self._cache_problem(cache_key, context)
                return ProblemLookup(
                    context,
                    cache_hit=False,
                    context_cache_hit=False,
                    elapsed_s=perf_counter() - start,
                )

            context_lookup = ContextLookup(None, False)
            context_is_authoritative = not any(
                pattern.search(ctx_code)
                for pattern in (SORRY_RE, ADMIT_RE, ESCAPE_HATCH_RE)
            )
            if ctx_code and context_is_authoritative:
                context_lookup = self._get_or_build_context(ctx_code)

            theorem_resp: Any = None
            try:
                command = (
                    Command(
                        cmd=theorem_code,
                        declarations=True,
                        env=context_lookup.env,
                    )
                    if context_lookup.env is not None
                    else Command(cmd=theorem_statement, declarations=True)
                )
                theorem_resp, _ = self._run_with_retries(
                    command,
                    timeout=self.lean_timeout * 2,
                    phase="problem",
                )
                if _response_has_errors(theorem_resp):
                    context = ProblemContext(
                        None,
                        None,
                        theorem_name,
                        _context_match_key(ctx_code),
                        transient_failure_until_s=(
                            perf_counter() + self.lean_cache_failure_ttl
                        ),
                    )
                else:
                    expected_prints = tuple(
                        sorted(declaration_fingerprints(theorem_resp))
                    )
                    declaration_signatures = tuple(
                        signature for _, signature, _ in expected_prints
                    )
                    context = ProblemContext(
                        context_lookup.env,
                        _last_declaration_signature(theorem_resp),
                        theorem_name,
                        _context_match_key(ctx_code),
                        declaration_signatures,
                        expected_prints,
                        not context_is_authoritative,
                    )
                # Transient failures are shared across the current rollout
                # group, then expire so a later training step can recover.
                self._cache_problem(cache_key, context)
                return ProblemLookup(
                    context,
                    cache_hit=False,
                    context_cache_hit=context_lookup.cache_hit,
                    elapsed_s=perf_counter() - start,
                )
            except LeanCutoffError:
                raise
            except Exception:
                context = ProblemContext(
                    None,
                    None,
                    theorem_name,
                    _context_match_key(ctx_code),
                    transient_failure_until_s=(
                        perf_counter() + self.lean_cache_failure_ttl
                    ),
                )
                self._cache_problem(cache_key, context)
                return ProblemLookup(
                    context,
                    cache_hit=False,
                    context_cache_hit=context_lookup.cache_hit,
                    elapsed_s=perf_counter() - start,
                )
            finally:
                if theorem_resp is not None:
                    evict_one_shot_environment(
                        self._get_pool(),
                        theorem_resp,
                        retained_envs=(context_lookup.env,),
                    )

    # ------------------------------------------------------------------
    # Verify one response (blocking — called via run_in_executor)
    # ------------------------------------------------------------------

    def _canonical_feedback_from_response(
        self,
        annotation_code: str,
        response: Any,
        prefix_code: str = "",
        original_code: str | None = None,
    ) -> tuple[str, tuple[tuple[int, int], ...], tuple[tuple[int, int], ...], str, float]:
        """Splice Lean's real messages and proof states back into the model's own proof.

        Returns the annotated source plus CHARACTER spans of each feedback block. The
        spans are what the auxiliary cross-entropy loss weights, so they must be
        computed on the final text -- after any clamping -- or they point at the wrong
        tokens."""
        start = perf_counter()
        annotated_cmd = _build_annotated_lean(annotation_code, response)
        if prefix_code:
            annotated = f"{prefix_code.rstrip()}\n\n{annotated_cmd.lstrip()}"
        else:
            annotated = annotated_cmd

        # Match SFT rendering: the execution cap is a verifier implementation
        # detail, not a correction for the model to copy into its next proof.
        if original_code is not None:
            annotated = restore_original_max_heartbeats(
                annotated, original_code, self.lean_max_heartbeats
            )
        # Restoring the header changes character offsets. Locate spans only after
        # rendering the final source (including any authoritative context prefix).
        feedback_spans, error_spans = _feedback_spans(annotated)
        payload = _build_feedback_payload(response, self.lean_timeout)
        status = "ok" if payload.get("valid") else "invalid"
        return (
            annotated,
            tuple((int(start), int(end)) for start, end in feedback_spans),
            tuple((int(start), int(end)) for start, end in error_spans),
            status,
            perf_counter() - start,
        )

    def _candidate_statement_matches_expected(
        self,
        lean_code: str,
        ctx_env: int | None,
        theorem_decl: str,
        context_code: str,
        *,
        use_candidate_context: bool = False,
    ) -> bool:
        """Whether the candidate proves the theorem it was ASKED about.

        Without this a model can score by proving something easier that happens to
        elaborate. Infrastructure failures here are re-raised rather than reported as a
        mismatch: reporting False would score the row 0 with valid_reward=True, i.e. a
        real penalty for our own flakiness."""
        statement = _declaration_statement_for_elaboration(lean_code)
        if not statement:
            return False

        command_source = statement
        if use_candidate_context:
            candidate_context, _, found = _split_context_and_command(lean_code)
            if found and candidate_context.strip():
                split = split_leading_import_block(candidate_context)
                if split is not None and ctx_env is not None:
                    candidate_context = split.body
                command_source = f"{candidate_context.rstrip()}\n{statement}"

        key = hashlib.sha256(
            f"{theorem_decl}\0{context_code}\0{ctx_env!r}\0{command_source}".encode(
                "utf-8"
            )
        ).hexdigest()
        cached = self._get_cached_candidate_signature(key)
        if cached is not None:
            return cached

        result: Any = None
        completed = False
        try:
            result, _ = self._run_with_retries(
                Command(cmd=command_source, declarations=True, env=ctx_env),
                timeout=min(self.lean_timeout, 30),
                phase="signature",
            )
            completed = True
            matches = not isinstance(result, LeanError) and _has_declaration_signature(
                result, theorem_decl
            )
        except LeanCutoffError:
            raise
        except LeanInfrastructureError:
            # Ours, not the policy's. Swallowing it here would report matches=False,
            # which scores the row wrong_declaration / 0.0 with valid_reward=True --
            # a real negative reward for an infrastructure hiccup. Propagate so _verify can
            # mask the row instead. `finally` below still evicts the environment.
            raise
        except Exception:
            matches = False
        finally:
            if result is not None:
                evict_one_shot_environment(
                    self._get_pool(), result, retained_envs=(ctx_env,)
                )

        if completed:
            self._cache_candidate_signature(key, matches)
        return matches

    def _get_cached_candidate_signature(self, key: str) -> bool | None:
        """Cached signature-match verdict, refreshing LRU order."""
        with LeanRewardManager._candidate_signature_lock:
            cached = LeanRewardManager._candidate_signature_cache.get(key)
            if cached is not None:
                LeanRewardManager._candidate_signature_cache.move_to_end(key)
            return cached

    def _cache_candidate_signature(self, key: str, matches: bool) -> None:
        """Store a signature-match verdict, evicting least-recently-used entries."""
        with LeanRewardManager._candidate_signature_lock:
            LeanRewardManager._candidate_signature_cache[key] = matches
            LeanRewardManager._candidate_signature_cache.move_to_end(key)
            while (
                len(LeanRewardManager._candidate_signature_cache)
                > self.lean_max_signature_cache_entries
            ):
                LeanRewardManager._candidate_signature_cache.popitem(last=False)

    def _candidate_command(
        self,
        execution_code: str,
        sanitized_code: str,
        problem: ProblemContext,
    ) -> tuple[Command, str, str, int | None, bool, int | None]:
        """Build the fastest semantics-preserving command for one candidate.

        The trailing int is the last line of the candidate's OWN code, or None when no
        axiom probe was appended. `#print axioms` rides inside the command that was
        going to be sent anyway, so it costs no extra Lean call, but its output sits on
        a line the candidate did not write. The caller must therefore scope the validity
        check to end at this line: `lean_code_is_valid` spans the whole command, so an
        unresolvable name on the probe line would otherwise fail a sound proof.
        """

        def with_probe(cmd_text: str) -> tuple[str, int | None]:
            name = problem.theorem_name
            if not name:
                return cmd_text, None
            return f"{cmd_text}\n{axiom_probe_command(name)}", cmd_text.count("\n") + 1

        candidate_context, _, sanitized_found = _split_context_and_command(
            sanitized_code
        )
        execution_context, execution_proof, execution_found = (
            _split_preserving_comments(execution_code)
        )
        use_expected_context = bool(
            sanitized_found
            and execution_found
            and execution_proof
            and problem.env is not None
            and _context_key_is_prefix(
                _context_match_key(candidate_context), problem.context_code
            )
        )
        if use_expected_context:
            probe_cmd, proof_end_line = with_probe(execution_proof)
            return (
                Command(
                    cmd=probe_cmd,
                    declarations=True,
                    all_tactics=self.feedback_aux_enabled,
                    env=problem.env,
                ),
                execution_proof,
                execution_context,
                problem.env,
                True,
                proof_end_line,
            )

        # A model may alter or omit the authoritative context. Verify that
        # complete candidate instead of silently hiding the difference behind
        # the expected context. Its import block can still reuse a cached env.
        split = split_leading_import_block(execution_code)
        if self.lean_header_cache_mode == "adaptive" and split is not None:
            header = self._get_or_build_header(split.canonical)
            if header.env is not None and split.body.strip():
                probe_cmd, proof_end_line = with_probe(split.body)
                return (
                    Command(
                        cmd=probe_cmd,
                        declarations=True,
                        all_tactics=self.feedback_aux_enabled,
                        env=header.env,
                    ),
                    execution_code,
                    "",
                    header.env,
                    False,
                    proof_end_line,
                )

        probe_cmd, proof_end_line = with_probe(execution_code)
        return (
            Command(
                cmd=probe_cmd,
                declarations=True,
                all_tactics=self.feedback_aux_enabled,
            ),
            execution_code,
            "",
            None,
            False,
            proof_end_line,
        )

    def _verify(self, response_str: str, uid: str, question: str) -> RewardResult:
        """Judge one response with Lean and return its reward.

        The single most important function here: everything else exists to make this
        cheap or to explain its result. It is a ladder of gates, and the FIRST one that
        fires decides the outcome. In order:

          no_lean_code            no closed ```lean4 block -- nothing to check -> -penalty
          too_long_to_verify      over LEAN_MAX_VERIFY_CHARS (off by default)
          contains_sorry          the proof admits its goal
          contains_admit          likewise
          escape_hatch            a known cheat that elaborates without proving, either
                                  matched in the source or reported by `#print axioms`
                                  as a kernel dependency Mathlib never sanctioned
          missing_declaration     no theorem/lemma at all
          wrong_declaration_name  proves something other than the target
          problem_context_*       the PROBLEM's own environment would not build
          wrong_context           the candidate altered the authoritative context
          lean_rejected           Lean returned errors
          wrong_declaration       elaborated, but not the requested statement
          verified                compiles clean -> 1.0
          lean_timeout            candidate-phase wall-clock timeout -> -penalty
          lean_infra_failed       anything else went wrong on our side

        The invariant that matters for training: `valid_reward` is True exactly when the
        outcome is a fact about the POLICY, and False when it is a fact about our
        infrastructure. False rows are dropped from the GRPO group entirely -- they do
        not even enter the group mean -- because scoring our own flakiness as a failure
        would teach the policy about the infrastructure. lean_timeout is the one negative
        score: the policy chose a tactic that could not be checked in the budget, and
        it burned a full LEAN_TIMEOUT of verifier time doing it.

        Returns a RewardResult carrying the score, the status above, timing and cache
        telemetry, and -- when feedback is enabled -- the canonical annotation and its
        character spans for the auxiliary cross-entropy loss.
        """
        total_start = perf_counter()
        axiom_probe = "not_run"
        # Must be the FULL key set from the first row onward: verl indexes every row by
        # every reward-info key, so a conditionally-present key kills the run.
        feedback_quality_scores: dict = dict(FEEDBACK_QUALITY_UNSCORED)
        run_metrics = LeanRunMetrics()
        self._run_metrics_local.current = run_metrics
        lean_context_s = 0.0
        lean_verify_s = 0.0
        lean_cache_hit = False
        lean_context_cache_hit = False
        attempts = 0
        # No completed lean block => no answer. Deliberately does NOT fall back to
        # the whole response: that used to send un-fenced prose to the Lean compiler.
        precheck = self._precheck(response_str, question)
        raw_lean_code = precheck.raw_lean_code
        clean_lean_code = precheck.clean_lean_code
        canonical_annotated_code = ""
        feedback_spans: tuple[tuple[int, int], ...] = ()
        error_feedback_spans: tuple[tuple[int, int], ...] = ()
        has_canonical_feedback = False
        canonical_feedback_s = 0.0
        canonical_feedback_status = "disabled"
        feedback_fallback = False
        feedback_fallback_s = 0.0
        lean_error_kind = ""
        problem_lean = precheck.problem_lean
        theorem_statement_target = precheck.theorem_statement_target

        def finish(
            score: float,
            valid_reward: bool,
            status: str,
            lean_code_chars: int,
        ) -> RewardResult:
            return RewardResult(
                score=score,
                valid_reward=valid_reward,
                status=status,
                lean_error_kind=lean_error_kind,
                lean_axiom_probe=axiom_probe,
                attempts=attempts,
                lean_command_attempts=run_metrics.command_attempts,
                lean_retries=run_metrics.retries,
                lean_timeouts=run_metrics.timeouts,
                lean_candidate_timeouts=run_metrics.candidate_timeouts,
                lean_feedback_fallback_timeouts=(
                    run_metrics.feedback_fallback_timeouts
                ),
                lean_setup_timeouts=run_metrics.setup_timeouts,
                lean_replay_timeouts=run_metrics.replay_timeouts,
                lean_replay_failures=run_metrics.replay_failures,
                lean_context_s=lean_context_s,
                lean_verify_s=lean_verify_s,
                lean_total_s=perf_counter() - total_start,
                lean_cache_hit=lean_cache_hit,
                lean_context_cache_hit=lean_context_cache_hit,
                lean_code_chars=lean_code_chars,
                raw_lean_code=raw_lean_code,
                clean_lean_code=clean_lean_code,
                canonical_annotated_code=canonical_annotated_code,
                feedback_quality=feedback_quality_scores,
                feedback_spans=feedback_spans,
                error_feedback_spans=error_feedback_spans,
                has_canonical_feedback=has_canonical_feedback,
                canonical_feedback_s=canonical_feedback_s,
                canonical_feedback_status=canonical_feedback_status,
                feedback_fallback=feedback_fallback,
                feedback_fallback_s=feedback_fallback_s,
                theorem_statement_target=theorem_statement_target,
            )

        lean_code = precheck.lean_code
        execution_code = precheck.execution_code
        lean_code_chars = precheck.lean_code_chars
        if precheck.status is not None:
            return finish(
                precheck.score, precheck.valid_reward, precheck.status, lean_code_chars
            )

        # Everything below touches a Lean process. A racing subclass may have decided
        # that work started from here on cannot be used any more; masked (valid_reward
        # False), never priced, because nothing about the POLICY was measured.
        if self._lean_cutoff_active():
            return finish(0.0, False, "lean_cutoff", lean_code_chars)

        try:
            problem = self._get_or_build_problem(
                _problem_cache_key(uid, problem_lean), problem_lean
            )
        except LeanCutoffError:
            return finish(0.0, False, "lean_cutoff", lean_code_chars)
        except Exception as exc:
            lean_error_kind = _lean_error_kind(exc)
            return finish(
                0.0, False, "problem_context_infra_failed", lean_code_chars
            )
        ctx_env = problem.context.env
        theorem_decl = problem.context.theorem_decl
        lean_context_s = problem.elapsed_s
        lean_cache_hit = problem.cache_hit
        lean_context_cache_hit = problem.context_cache_hit
        if theorem_decl is None:
            return finish(0.0, False, "problem_context_failed", lean_code_chars)

        candidate_context, _, _ = _split_context_and_command(lean_code)
        candidate_context_key = _context_match_key(candidate_context)
        expected_context_key = problem.context.context_code
        preserves_expected_context = bool(
            _context_key_is_prefix(candidate_context_key, expected_context_key)
            or _context_key_is_prefix(expected_context_key, candidate_context_key)
        )
        if (
            not problem.context.allow_context_replacement
            and not preserves_expected_context
        ):
            return finish(0.0, True, "wrong_context", lean_code_chars)

        (
            cmd,
            annotation_code,
            annotation_prefix,
            command_base_env,
            used_expected_context,
            proof_end_line,
        ) = self._candidate_command(execution_code, lean_code, problem.context)

        result: Any = None
        try:
            # Second look at the cutoff: building or waiting on the problem context above
            # can take a while, and the candidate command is the expensive step.
            if self._lean_cutoff_active():
                return finish(0.0, False, "lean_cutoff", lean_code_chars)
            verify_start = perf_counter()
            feedback_collected = self.feedback_aux_enabled
            try:
                result, attempts = self._run_with_retries(
                    cmd,
                    timeout=self.lean_timeout,
                    phase="candidate",
                )
            except LeanCutoffError:
                raise
            except Exception as feedback_exc:
                if not self.feedback_aux_enabled:
                    raise
                if (
                    not self.feedback_fallback_on_timeout
                    and _looks_like_timeout_error(feedback_exc)
                ):
                    # A bounded all-tactics command already spent the full wall
                    # budget. On measured GRPO batches, retrying the same proof
                    # without feedback recovered no labels and only extended
                    # the timeout tail. Non-timeout infrastructure failures can
                    # still use the fallback below.
                    canonical_feedback_status = "infra_failed:timeout"
                    raise
                # allTactics is auxiliary. If collecting tactic states times
                # out, retry once without it so a valid proof still receives
                # its correctness reward.
                feedback_collected = False
                feedback_fallback = True
                feedback_error = getattr(
                    feedback_exc, "last_error", feedback_exc
                )
                canonical_feedback_status = (
                    f"infra_failed:{type(feedback_error).__name__}"
                )
                fallback_cmd = cmd.model_copy(update={"all_tactics": False})
                fallback_timeout = min(
                    self.lean_timeout,
                    self.feedback_fallback_timeout,
                )
                fallback_start = perf_counter()
                try:
                    try:
                        result, fallback_attempts = self._run_with_retries(
                            fallback_cmd,
                            timeout=fallback_timeout,
                            phase="feedback_fallback",
                        )
                    except LeanInfrastructureError as fallback_error:
                        primary_attempts = getattr(feedback_exc, "attempts", 1)
                        attempts = primary_attempts + fallback_error.attempts
                        raise
                finally:
                    feedback_fallback_s = perf_counter() - fallback_start
                primary_attempts = getattr(feedback_exc, "attempts", 1)
                attempts = primary_attempts + fallback_attempts
            lean_verify_s = perf_counter() - verify_start
            if isinstance(result, LeanError):
                lean_error_kind = _lean_error_kind(result)
                return finish(0.0, True, "lean_rejected", lean_code_chars)
            # An axiom is valid Lean, so lean_code_is_valid cannot see it: without this
            # a candidate can assert its goal and collect full reward.
            if declares_axiom(result):
                return finish(0.0, True, "escape_hatch", lean_code_chars)

            match_kind = classify_declaration_match(
                result, theorem_decl, problem.context.theorem_name
            )
            declaration_matches = match_kind in ("exact", "renamed")
            if declaration_matches and not used_expected_context:
                # The candidate supplied its own context, so it must have PRESERVED
                # the problem's declarations. Compare bodies as well as signatures: a
                # `def` can keep its signature while its value is redefined, which
                # silently changes what the theorem asserts. Declarations the problem
                # itself left with `sorry` are meant to be filled, so those are matched
                # on signature alone.
                candidate_prints = declaration_fingerprints(result)
                candidate_signatures = {sig for _, sig, _ in candidate_prints}
                preserved = all(
                    (signature in candidate_signatures)
                    if SORRY_RE.search(value or "")
                    else ((name, signature, value) in candidate_prints)
                    for name, signature, value in problem.context.declaration_fingerprints
                )
                if not preserved:
                    # The candidate altered one of the problem's own declarations. Return
                    # NOW: falling through to the signature fallback below would re-decide
                    # this on signatures alone and hand back a 1.0, which is exactly the
                    # comparison this check exists to strengthen.
                    return finish(0.0, True, "wrong_context", lean_code_chars)
            if not declaration_matches:
                declaration_matches = self._candidate_statement_matches_expected(
                    lean_code,
                    ctx_env if used_expected_context else command_base_env,
                    theorem_decl,
                    problem.context.context_code,
                    use_candidate_context=not used_expected_context,
                )
            if not declaration_matches:
                return finish(0.0, True, "wrong_declaration", lean_code_chars)
            # Scoped to the candidate's own lines so the appended `#print axioms`
            # cannot be read as a diagnostic about the proof.
            is_valid = bool(
                result.lean_code_is_valid(
                    end_pos=(
                        Pos(line=proof_end_line, column=0)
                        if proof_end_line is not None
                        else None
                    ),
                    allow_sorry=False,
                )
            )
            if not is_valid:
                lean_error_kind = _lean_error_kind(result)
            elif proof_end_line is not None:
                probe_reported, unsanctioned = axiom_probe_report(result, proof_end_line)
                axiom_probe = (
                    "forbidden" if unsanctioned else "clean" if probe_reported else "no_list"
                )
            if is_valid and axiom_probe == "forbidden":
                # Lean accepted the code, but the kernel says the proof rests on
                # something Mathlib never sanctioned -- an axiom the candidate installed,
                # or sorryAx. This is the only gate that sees a goal asserted through
                # metaprogramming, where there is no declaration syntax to match on.
                # It stays silent when the probe produced no list (a namespaced target,
                # ~0.04% of rows), so it can only ever withhold reward, never invent it.
                return finish(0.0, True, "escape_hatch", lean_code_chars)
            if (
                self.feedback_aux_enabled
                and feedback_collected
                and (is_valid or self.feedback_include_invalid)
            ):
                (
                    canonical_annotated_code,
                    feedback_spans,
                    error_feedback_spans,
                    canonical_feedback_status,
                    canonical_feedback_s,
                ) = self._canonical_feedback_from_response(
                    annotation_code,
                    result,
                    prefix_code=annotation_prefix,
                    original_code=clean_lean_code,
                )
                has_canonical_feedback = bool(canonical_annotated_code and feedback_spans)
                if has_canonical_feedback and raw_lean_code:
                    # Both sides are already computed, so this is pure arithmetic -- no
                    # extra Lean call. raw_lean_code still carries the model's own
                    # predicted blocks; canonical_annotated_code is the same code with
                    # Lean's real messages spliced in.
                    feedback_quality_scores = feedback_quality(
                        raw_lean_code, canonical_annotated_code
                    )
            if not is_valid:
                score, status = 0.0, "invalid_proof"
            elif match_kind == "renamed":
                # Elaborated the requested statement, but under a different name, so it
                # did not prove the theorem that was asked for. Scored 0.0 like any
                # other wrong declaration; the distinct status is kept purely so the
                # rate is visible in metrics (it is 0 on all observed data).
                score, status = RENAMED_DECLARATION_REWARD, "renamed_declaration"
            else:
                score, status = 1.0, "verified"
            return finish(score, True, status, lean_code_chars)
        except LeanCutoffError:
            return finish(0.0, False, "lean_cutoff", lean_code_chars)
        except Exception as exc:
            lean_error_kind = _lean_error_kind(exc)
            attempts = max(attempts, getattr(exc, "attempts", 1))
            if lean_verify_s == 0.0 and "verify_start" in locals():
                lean_verify_s = perf_counter() - verify_start
            # A CANDIDATE-phase wall-clock timeout is the policy's own doing: it chose
            # the tactic, and it burned a full LEAN_TIMEOUT of verifier time. Price it, so
            # that timing out is slightly worse than failing cleanly rather than better.
            #
            # Attribution comes from the TERMINAL attempt's own provenance, not from a
            # cumulative per-run counter: a counter stays set once any phase has timed out,
            # so a later setup or feedback-fallback failure would inherit the blame. Every
            # other phase, and every replay failure, keeps valid_reward=False and stays
            # masked -- penalising those would teach the policy about the infrastructure, not
            # about Lean.
            #
            # Two statuses so the weaker signal stays measurable: a real TimeoutError is
            # "lean_timeout"; one merely inferred from an error string (which can also
            # match a pool eviction) is "lean_timeout_soft". If the soft share turns out
            # to be large, gate it off rather than guessing.
            if self.lean_timeout_penalty > 0.0 and is_policy_attributable_timeout(exc):
                return finish(
                    -self.lean_timeout_penalty,
                    True,
                    "lean_timeout" if exc.timed_out_typed else "lean_timeout_soft",
                    lean_code_chars,
                )
            return finish(0.0, False, "lean_infra_failed", lean_code_chars)
        finally:
            if result is not None:
                evict_one_shot_environment(
                    self._get_pool(),
                    result,
                    retained_envs=(ctx_env, command_base_env),
                )

    def _response_shape(self, response_str: str) -> dict:
        """Cheap structural stats about a raw response, derived from the text alone.

        Mostly metrics: a policy that stops closing its ```lean4 fence shows up here
        before it shows up in the reward. Two fields are load-bearing beyond that --
        lean_closed_blocks prices the excess-block penalty, and lean_last_block_end_char
        is the offset the trainer truncates the GRPO response mask at.

        Every caller spreads this whole dict unconditionally, which is what keeps the
        reward_extra_info key set identical on every row: verl reads the key set off row
        0 and indexes every later row by it, so a key that appears only on some rows is a
        mid-run KeyError."""
        last_block_end = last_closed_lean_block_end(response_str)
        last_block_body = _last_closed_lean_block_body(response_str)
        stop_hits = [
            pos
            for pos in (
                response_str.find("``` "),
                response_str.find("```\n"),
            )
            if pos >= 0
        ]
        first_stop_pos = min(stop_hits) if stop_hits else -1
        return {
            "response_chars": len(response_str),
            "fence_count": response_str.count("```"),
            # A LOOSE opener count kept for format-drift observability only. It is NOT
            # lean_block_attempts below and the two legitimately disagree: this regex
            # requires a whitespace character after the tag, so it scores ```lean4```
            # as zero while the scanner reads that as a closed block. Nothing is priced
            # on this one -- if you are reaching for "how many attempts did it make",
            # you want lean_block_attempts.
            "lean_block_count": len(
                re.findall(r"```(?:lean4?|Lean4?)\s", response_str or "")
            ),
            # Closed blocks, not fence opens: this is the self-repair signal. Aggregated by
            # the trainer into lean/repair_rate and lean/attempts_mean.
            "lean_closed_blocks": closed_lean_block_count(response_str),
            # Closed blocks plus INTERMEDIATE abandoned openers -- every ```lean4 opener
            # the scanner consumed except a trailing unclosed one. THIS is what the
            # excess-block ramp is priced on (_shaping_penalty), because the closed count
            # alone let eight attempts launder into one for free. The trailing opener is
            # excluded because it is already charged as non-termination; see
            # lean_block_attempt_count. It is >= lean_closed_blocks by construction; the
            # trainer reports the gap as lean/unclosed_block_rate, which is where the
            # fence dodge would be visible -- every other lean/* metric MOVES THE RIGHT
            # WAY under it. That gap is now LAUNDERING ONLY: a rollout truncated inside
            # its first fence has attempts == closed and no longer moves the series.
            "lean_block_attempts": lean_block_attempt_count(response_str),
            # The RAW opener count -- every ```lean4 the scanner consumed, INCLUDING a
            # trailing unclosed one. Diagnostic ONLY: nothing is priced on it. It used to
            # gate the give-up penalty and that was a free dodge, because the scanner has
            # no notion of comments and ``-- ```lean4`` inside the block reads as a second
            # opener; see has_trailing_unclosed_lean_block. Kept because the
            # openers-vs-attempts gap is the truncated-mid-fence population and the
            # attempts-vs-closed gap is laundering, and both are worth watching.
            #
            # openers >= attempts >= closed by construction (one walk, see
            # _scan_lean_blocks).
            "lean_block_openers": lean_block_opener_count(response_str),
            # Did the response END on a ```lean4 opener it never closed? THIS is what the
            # give-up penalty is gated on (_give_up_penalty). Unconditional literal like
            # every other key here: verl indexes every row by every reward-info key, so a
            # conditionally-present key kills the run.
            #
            # It is the only count-shaped fact about a response that an in-comment fence
            # cannot forge for free: setting it requires ending somewhere other than a
            # closing fence, which costs LEAN_NO_TERMINATION_PENALTY -- the same 0.05 the
            # give-up exemption saves.
            "lean_trailing_unclosed_block": bool(
                has_trailing_unclosed_lean_block(response_str)
            ),
            # In-fence comment volume, in characters of the LAST closed block.
            #
            # This exists because (B) and (C) together pay the policy to move its
            # rambling INSIDE the fence. A tail after the closing fence costs 0.05
            # (non-termination) and is masked out of the gradient; the identical text as
            # a /- ... -/ comment inside the block costs nothing, does not change the
            # Lean verdict, does not change the block count, does not change termination,
            # sits BEFORE the mask boundary so it keeps full gradient on a verified row,
            # and is invisible in lean_code_chars because that is measured after
            # _sanitize_lean_code strips comments (LEAN_STRIP_COMMENTS defaults True).
            # The policy already emits /- <feedback> -/ at scale (10.5% of rows) and the
            # feedback arm trains that shape deliberately, so the prerequisite habit is
            # there. Detection is INVERTED without this key: as the tail moves inside the
            # fence, mask/truncated_token_rate and lean/non_termination_rate both FALL,
            # so every metric added for (B) and (C) reads as success.
            #
            # Counts NON-WHITESPACE comment characters (see _lean_comment_chars for why
            # it cannot count the spaces, and for why that is the right direction). Read
            # it against lean_block_body_chars, not against lean_code_chars. Nothing is
            # priced on it: it is a metric, and charging for in-fence volume is a
            # separate decision that needs its own measurement first.
            #
            # ON ITS OWN THIS TOTAL CANNOT SEE THE THING IT WAS ADDED FOR. Measured over
            # three training steps: 16,079,033 in-fence
            # comment characters, of which 15,839,001 (98.5%) are /- <feedback> -/
            # blocks -- the SFT-required format, which the feedback arm trains on
            # purpose. A detector that is 98.5% normal behaviour has no headroom: a full
            # doubling of genuine rambling moves it 1.5%. Kept anyway as the denominator
            # ("how much of this block is comment at all") and because it is a live W&B
            # series measured against that history.
            "lean_block_comment_chars": _lean_comment_chars(last_block_body),
            # The same count with the feedback annotations subtracted. THIS is the one
            # to watch for rambling moving inside the fence. The two are not
            # interchangeable: a run whose feedback volume genuinely doubles moves the
            # total and leaves this flat.
            #
            # IT DOES NOT START AT ZERO. Measured over 11,503 dumped rollouts from four
            # runs: 3.51% of in-fence comment characters are non-feedback, 52.5% of rows
            # are non-zero, per row mean 159.7 / p50 28 / p90 339 / p99 1,900. That is
            # ordinary proof narration. Read the SLOPE against those numbers; a live 160
            # is the baseline, not a migration.
            #
            # Uses the reward's own FEEDBACK_BLOCK_RE, so "feedback block" means here
            # what it means to feedback_quality on the same row. Also unpriced, and
            # deliberately unpriceable: charging for comments would put a cost on the
            # output format the SFT data requires, and the feedback objective is the
            # hypothesis this run exists to test. Metric only, no knob.
            "lean_block_other_comment_chars": _lean_other_comment_chars(
                last_block_body
            ),
            "lean_block_body_chars": len(last_block_body),
            "first_eval_stop_pos": first_stop_pos,
            "chars_after_first_eval_stop": (
                -1 if first_stop_pos < 0 else len(response_str) - first_stop_pos
            ),
            # Kept for observability only, and it is the LOOSEST of the three signals:
            # the reward decides "did it finish" from the token ids plus the fence
            # scanner (_response_terminated_strict), while this only asks whether the
            # string happens to end in a fence -- which the policy can satisfy by
            # appending three backticks. Its divergence from lean_terminated (and from
            # lean_stopped_on_eos) is the alarm that the response format has drifted.
            "ends_with_eval_stop": (
                response_str.endswith("``` ")
                or response_str.endswith("```\n")
                or response_str.endswith("```")
            ),
            # Where the trainer cuts the response mask. Everything past the last CLOSED
            # block was never read by the reward, yet GRPO broadcasts the scalar
            # advantage over every generated token, so on a verified rollout that tail is
            # reinforced at up to +2.83 alongside the proof. -1 means "no closed block"
            # and the trainer MUST read it as "keep the whole mask", never "cut at 0".
            # See last_closed_lean_block_end for why the offset sits PAST the fence.
            "lean_last_block_end_char": int(last_block_end),
            # The same boundary in UTF-8 bytes. A byte-level BPE tokenizer (Qwen3) can
            # map bytes straight back to a token index with a cumulative sum over the
            # ORIGINAL ids, with no re-tokenisation and no alignment assumption.
            "lean_last_block_end_byte": (
                -1
                if last_block_end < 0
                else len(response_str[:last_block_end].encode("utf-8"))
            ),
        }

    def _maybe_dump_response(
        self,
        response_str: str,
        uid: str,
        question: str,
        response_tokens: int,
        reward: RewardResult,
        *,
        terminated: bool,
        stopped_on_eos: bool,
        final_score: float,
        no_termination_penalty: float,
        excess_blocks_penalty: float,
        give_up_penalty: float = 0.0,
        gibberish_penalty: float = 0.0,
        base_score: float | None = None,
        construction_info: dict | None = None,
        extra_record: dict | None = None,
    ) -> None:
        """Write a bounded sample of scored responses to disk for inspection.

        The cap is class-scoped and latches: dumps are a debugging aid, so they are
        biased toward early steps. Do not treat a dump as a representative sample."""
        if not self.dump_dir or self.dump_max <= 0:
            return

        with LeanRewardManager._dump_lock:
            if LeanRewardManager._dump_count >= self.dump_max:
                return
            LeanRewardManager._dump_count += 1
            sample_index = LeanRewardManager._dump_count

        Path(self.dump_dir).mkdir(parents=True, exist_ok=True)
        record = {
            "sample_index": sample_index,
            "pid": os.getpid(),
            "uuid": uid,
            "response_tokens": response_tokens,
            **self._response_shape(response_str),
            "question": question,
            "raw_response": response_str,
            "raw_lean_code": reward.raw_lean_code,
            "clean_lean_code": reward.clean_lean_code,
            "canonical_annotated_code": reward.canonical_annotated_code,
            "feedback_spans": reward.feedback_spans,
            "error_feedback_spans": reward.error_feedback_spans,
            "has_canonical_feedback": reward.has_canonical_feedback,
            "theorem_statement_target": reward.theorem_statement_target,
            "lean_status": reward.status,
            "lean_error_kind": reward.lean_error_kind,
            "lean_axiom_probe": reward.lean_axiom_probe,
            # Both scores, because they differ. Recording only the ladder's would make
            # every offline analysis of these dumps silently disagree with training.
            "lean_base_score": float(reward.score if base_score is None else base_score),
            "lean_original_base_score": float(reward.score),
            "lean_score": float(final_score),
            # 0/1 so it AGGREGATES. lean_status is a string, so verl's
            # process_validation_metrics cannot average it and validation reports only
            # val-core/.../reward/mean@1 -- the shaped score, which is NOT the success rate
            # (measured at step 50: reward 0.1848 against a true verified rate of 0.2920,
            # because failures carry negative scores). lean_base_score is the closest thing
            # already emitted and still misses by ~0.013, since timeouts (-0.02) and
            # no_lean_code (-0.10) pull it under. This key makes
            # val-aux/<data_source>/lean_verified/mean@1 exactly the success rate.
            # Emitted UNCONDITIONALLY at both assembly sites: reward_extra_keys is read off
            # row 0 and every row is then indexed by every key, so a sometimes-present key
            # kills the run.
            "lean_verified": float(reward.status == "verified"),
            # 0/1 like lean_verified, and unconditional at both sites for the same key-set
            # reason. Mean over the batch is lean/corruption_rate -- the earliest collapse
            # alarm (nonzero several steps before lean/repair_rate drops).
            "corruption_flag": float(mixed_script_corruption(response_str)),
            "gibberish_flag": float(mixed_script_anywhere(response_str)),
            "lean_gibberish_penalty": float(gibberish_penalty),
            "lean_terminated": bool(terminated),
            # Both, so a dump can say WHY a row was charged: stopped_on_eos=True with
            # terminated=False is a rollout that stopped after a tail, not one that ran
            # out of budget, and those want different fixes.
            "lean_stopped_on_eos": bool(stopped_on_eos),
            "lean_no_termination_penalty": float(no_termination_penalty),
            "lean_excess_blocks_penalty": float(excess_blocks_penalty),
            # Recorded like the other two, or an offline analysis of these dumps cannot
            # reproduce lean_score above from the parts.
            "lean_give_up_penalty": float(give_up_penalty),
            **(construction_info or {}),
            **(extra_record or {}),
        }
        path = Path(self.dump_dir) / f"reward_samples_{os.getpid()}.jsonl"
        with open(path, "a") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")

    # ------------------------------------------------------------------
    # RewardManagerBase interface
    # ------------------------------------------------------------------

    async def _prepare_item(self, item) -> PreparedItem:
        """Decode one rollout and compute every fact the reward reads off the text.

        Split from run_single so a batch-level subclass can prepare every row up front,
        hand the code to another labeller, and still finish each row through exactly the
        same shaping path as the single-row route."""
        response_ids = item.batch["responses"]
        response_length = response_ids.shape[-1]
        valid_len = int(item.batch["attention_mask"][-response_length:].sum())
        response_str = await self.loop.run_in_executor(
            None,
            lambda: self.tokenizer.decode(
                response_ids[:valid_len], skip_special_tokens=True
            ),
        )
        # This is the only place the token ids, the length budget and the decoded text
        # are all in scope, which is why the shaping term lives here and not inside
        # _verify(). Both flags are computed here; the strict one is what gets charged.
        stopped_on_eos = _response_stopped(
            response_ids,
            valid_len,
            response_length,
            self.lean_eos_token_ids,
            stop_strings_enabled=self.lean_stop_strings_enabled,
        )
        terminated = _response_terminated_strict(
            response_ids,
            valid_len,
            response_length,
            self.lean_eos_token_ids,
            response_str,
            stop_strings_enabled=self.lean_stop_strings_enabled,
            max_trailing_ws=self.lean_max_trailing_ws,
        )

        extra = item.non_tensor_batch.get("extra_info", {})
        uid = extra.get("uuid", "unknown")
        question = extra.get("question", "")
        response_shape = self._response_shape(response_str)
        return PreparedItem(
            response_str=response_str,
            valid_len=valid_len,
            stopped_on_eos=stopped_on_eos,
            terminated=terminated,
            uid=uid,
            question=question,
            response_shape=response_shape,
        )

    async def run_single(self, data: DataProto) -> dict:
        """Score one rollout. This is the verl entry point.

        Decodes the response, runs Lean off the event loop, and returns the score plus
        the extra fields the trainer needs: lean_valid_reward (whether the row counts at
        all), the canonical annotation and its spans (the feedback CE target), and the
        theorem-statement target."""
        assert len(data) == 1, "run_single expects a single-item DataProto"
        prep = await self._prepare_item(data[0])

        # Run blocking Lean verification in thread executor
        reward = await self.loop.run_in_executor(
            self._get_executor(),
            lambda: self._verify(prep.response_str, prep.uid, prep.question),
        )
        return await self._finalize(prep, reward)

    async def _finalize(
        self,
        prep: PreparedItem,
        reward: RewardResult,
        *,
        extra_info: dict | None = None,
        extra_record: dict | None = None,
    ) -> dict:
        """Shape a verdict into the dict verl consumes.

        ``extra_info`` is merged into reward_extra_info and ``extra_record`` into the
        on-disk dump. A caller that adds keys must add them on EVERY row: verl reads the
        key set off row 0 and indexes every later row by it."""
        response_str = prep.response_str
        valid_len = prep.valid_len
        stopped_on_eos = prep.stopped_on_eos
        terminated = prep.terminated
        uid = prep.uid
        question = prep.question
        response_shape = prep.response_shape
        construction_enabled = self.lean_construction_penalty > 0.0
        construction = {
            "bad": False, "reasons": [], "uncertain_reasons": [],
            "duplicate": False, "duplicate_pairs": [], "attempts": [],
            "malformed_intermediate_count": 0,
        }
        if construction_enabled:
            # Diagnose verified intermediates too; only the charge is gated by the
            # trusted final verdict. No additional Lean calls or generated targets.
            construction = await self.loop.run_in_executor(
                None,
                lambda: analyze_construction(
                    response_str,
                    _extract_lean_code(question) or question,
                    reward.status,
                    max_heartbeats=self.lean_max_heartbeats,
                    final_axiom_probe=reward.lean_axiom_probe,
                ),
            )
        construction_penalty = (
            self.lean_construction_penalty
            if reward.valid_reward and reward.status != "verified" and construction["bad"]
            else 0.0
        )
        # No-code moves from the base ladder into construction, never pays both.
        base_score = (
            0.0 if construction_enabled and reward.status == "no_lean_code"
            else float(reward.score)
        )
        construction_info = {
            "lean_construction_enabled": float(construction_enabled),
            "lean_construction_detected": float(construction["bad"]),
            "lean_construction_penalty": float(construction_penalty),
            "lean_duplicate_detected": float(construction["duplicate"]),
            "lean_construction_uncertain": float(bool(construction["uncertain_reasons"])),
            "lean_malformed_intermediate_count": int(construction["malformed_intermediate_count"]),
            # A JSON string keeps heterogeneous attempt lists out of verl's scalar
            # metric arrays while preserving exact per-attempt reasons in dumps.
            "lean_construction_details": json.dumps(construction, ensure_ascii=False),
            "lean_construction_penalty_coef": float(self.lean_construction_penalty),
            "lean_gibberish_penalty_coef": float(self.lean_gibberish_penalty),
            "lean_give_up_exempt_only_if_not_eos": bool(self.lean_give_up_exempt_only_if_not_eos),
        }
        # Additive shaping on top of the ladder. _verify() is untouched: its contract is
        # "what did Lean say", and the status ordering must not move.
        no_termination_penalty, excess_blocks_penalty = _shaping_penalty(
            valid_reward=bool(reward.valid_reward),
            terminated=terminated,
            # ATTEMPTS, not closed blocks: see lean_block_attempt_count. Charging the
            # closed count left "open eight fences, close one" free.
            attempt_blocks=int(response_shape["lean_block_attempts"]),
            no_termination_penalty=self.lean_no_termination_penalty,
            excess_blocks_penalty=self.lean_excess_blocks_penalty,
            excess_blocks_penalty_cap=self.lean_excess_blocks_penalty_cap,
            max_closed_blocks=self.lean_max_closed_blocks,
        )
        # Priced from the same response_shape counts, but gated on the VERDICT, which is
        # why it is not part of _shaping_penalty: a one-block success is the ideal
        # response and must never pay. reward.status is the unshaped verdict -- not the
        # score, which is 0.45 for the worst verified row (not a give-up) and which the
        # shaping terms move underneath any threshold you would pick.
        give_up_penalty = _give_up_penalty(
            valid_reward=bool(reward.valid_reward),
            verified=(reward.status == "verified"),
            # The unshaped verdict again, in the other direction: a row that reached the
            # no_lean_code rung produced nothing Lean could check, so there was no attempt
            # to give up on and LEAN_NO_CODE_PENALTY has already priced it. Read from the
            # STATUS rather than from closed_blocks == 0 because a comments-only block is
            # both one closed block and no_lean_code, and charging it twice paid the
            # policy 0.05 to emit a SECOND worthless block. See _give_up_penalty.
            scored_lean_code=(reward.status != "no_lean_code"),
            closed_blocks=int(response_shape["lean_closed_blocks"]),
            # The trailing-opener FLAG, not any opener count: the count is forgeable by
            # one in-comment fence for free, the flag is not (setting it forfeits
            # termination). A row the length cap cut off inside its second attempt sets
            # the flag and stays exempt, which is the population the exemption is for.
            trailing_unclosed=bool(response_shape["lean_trailing_unclosed_block"]),
            give_up_penalty=self.lean_give_up_penalty,
            stopped_on_eos=stopped_on_eos,
            exempt_only_if_not_eos=self.lean_give_up_exempt_only_if_not_eos,
        )
        if construction_penalty > 0.0:
            give_up_penalty = 0.0
        # OUTSIDE every other rule on purpose (see the knob's init comment): no verified
        # exemption, no max() overlap with construction, no cap, no all-fail refund. The
        # only gate is valid_reward -- an infrastructure failure is ours, not the
        # policy's, same as every other charge.
        gibberish_flag = mixed_script_anywhere(response_str)
        gibberish_penalty = (
            float(self.lean_gibberish_penalty)
            if gibberish_flag and bool(reward.valid_reward)
            else 0.0
        )
        penalty_total = (
            construction_penalty + no_termination_penalty
            + excess_blocks_penalty + give_up_penalty + gibberish_penalty
        )
        final_score = base_score - penalty_total
        self._maybe_dump_response(
            response_str,
            uid,
            question,
            valid_len,
            reward,
            terminated=terminated,
            stopped_on_eos=stopped_on_eos,
            final_score=final_score,
            no_termination_penalty=no_termination_penalty,
            excess_blocks_penalty=excess_blocks_penalty,
            give_up_penalty=give_up_penalty,
            gibberish_penalty=gibberish_penalty,
            base_score=base_score,
            construction_info=construction_info,
            extra_record=extra_record,
        )

        pool = LeanRewardManager._pool
        warmup_stats = getattr(pool, "_primary_header_warmup", {})

        reward_extra_info = {
            # The score training actually optimises, so lean/reward_mean matches
            # lean/loss_reward_mean. The construction revision moves no-code pricing
            # out of lean_base_score into shaping; lean_original_base_score preserves
            # the verifier's original ladder value for comparisons across that boundary.
            "lean_score": float(final_score),
            "lean_base_score": float(base_score),
            "lean_original_base_score": float(reward.score),
            **construction_info,
            # 0/1 so it AGGREGATES. lean_status is a string, so verl's
            # process_validation_metrics cannot average it and validation reports only
            # val-core/.../reward/mean@1 -- the shaped score, which is NOT the success rate
            # (measured at step 50: reward 0.1848 against a true verified rate of 0.2920,
            # because failures carry negative scores). lean_base_score is the closest thing
            # already emitted and still misses by ~0.013, since timeouts (-0.02) and
            # no_lean_code (-0.10) pull it under. This key makes
            # val-aux/<data_source>/lean_verified/mean@1 exactly the success rate.
            # Emitted UNCONDITIONALLY at both assembly sites: reward_extra_keys is read off
            # row 0 and every row is then indexed by every key, so a sometimes-present key
            # kills the run.
            "lean_verified": float(reward.status == "verified"),
            # 0/1 like lean_verified, and unconditional at both sites for the same key-set
            # reason. Mean over the batch is lean/corruption_rate -- the earliest collapse
            # alarm (nonzero several steps before lean/repair_rate drops).
            "corruption_flag": float(mixed_script_corruption(response_str)),
            # The loose anywhere-detector and its APPLIED charge (0.0 when disabled or
            # clean). Unconditional keys, same key-set rule as everything here. Once the
            # coef is nonzero these are trained-against, not neutral diagnostics.
            "gibberish_flag": float(gibberish_flag),
            "lean_gibberish_penalty": float(gibberish_penalty),
            "lean_penalty_total": float(penalty_total),
            # The amounts APPLIED to this row (0.0 when the rule did not fire), not the
            # knobs -- those are the *_coef keys below.
            "lean_no_termination_penalty": float(no_termination_penalty),
            # THE EXCESS RAMP ALONE, and it has to stay that way. The trainer's
            # all-fail-group neutralisation adds exactly this key back before it computes
            # group mean/std; adding back lean_penalty_total instead would also refund the
            # give-up charge, cancelling it inside precisely the all-fail groups it was
            # added to fix. It is also the APPLIED amount, never
            # lean_excess_blocks_penalty_coef -- that is the same constant on every row
            # and would cancel exactly in score - group_mean while the add-back metric
            # reported a healthy number.
            "lean_excess_blocks_penalty": float(excess_blocks_penalty),
            # Charged when a FAILED rollout closed exactly one ```lean4 block and never
            # opened a second (see _give_up_penalty). Its own key rather than folded into
            # the excess charge, for the reason directly above.
            "lean_give_up_penalty": float(give_up_penalty),
            # The flag the non-termination penalty is CHARGED on, which is what the
            # trainer's lean/terminated_rate and lean/non_termination_rate report. It is
            # the strict signal now, so these two keys carry the same value by
            # construction and must keep doing so -- lean_terminated is the name verl
            # reads, lean_terminated_strict is the name that says what it means, and a
            # divergence would make the logged charge rate a lie about the reward.
            "lean_terminated": bool(terminated),
            "lean_terminated_strict": bool(terminated),
            # Condition 1 alone: the rollout stopped on a stop id, whatever it wrote
            # before that. Every row where this is True and lean_terminated is False is
            # a rollout that stopped but did not stop AT its proof -- the population the
            # strict trigger newly charges, and the one to watch on the first step.
            "lean_stopped_on_eos": bool(stopped_on_eos),
            # Truncation is uninterpretable without it: response_chars cannot tell a
            # short clean answer from one that hit the generation cap.
            "lean_response_tokens": int(valid_len),
            "lean_valid_reward": bool(reward.valid_reward),
            "lean_status": reward.status,
            "lean_error_kind": reward.lean_error_kind,
            "lean_axiom_probe": reward.lean_axiom_probe,
            # Flat floats so the trainer averages them; they appear under val-aux/ during
            # validation, which is where predicted-feedback quality actually matters.
            **{
                f"feedback_quality_{name}": float(value)
                for name, value in (reward.feedback_quality or {}).items()
            },
            "lean_attempts": int(reward.attempts),
            "lean_command_attempts": int(reward.lean_command_attempts),
            "lean_retries": int(reward.lean_retries),
            "lean_timeouts": int(reward.lean_timeouts),
            "lean_candidate_timeouts": int(reward.lean_candidate_timeouts),
            "lean_feedback_fallback_timeouts": int(
                reward.lean_feedback_fallback_timeouts
            ),
            "lean_setup_timeouts": int(reward.lean_setup_timeouts),
            "lean_replay_timeouts": int(reward.lean_replay_timeouts),
            "lean_replay_failures": int(reward.lean_replay_failures),
            "lean_context_s": float(reward.lean_context_s),
            "lean_verify_s": float(reward.lean_verify_s),
            "lean_total_s": float(reward.lean_total_s),
            "lean_cache_hit": bool(reward.lean_cache_hit),
            "lean_context_cache_hit": bool(reward.lean_context_cache_hit),
            "lean_header_cache_mode": self.lean_header_cache_mode,
            # Echoed per row like the cache knobs above, so a run's shaping config is
            # recoverable from its own logs rather than from whatever grpo.sh says today.
            "lean_no_termination_penalty_coef": float(
                self.lean_no_termination_penalty
            ),
            # PER-BLOCK increment, not the flat charge this key held before the ramp
            # landed. Row-level dumps from the two eras are not comparable on this key.
            "lean_excess_blocks_penalty_coef": float(self.lean_excess_blocks_penalty),
            "lean_excess_blocks_penalty_cap": float(
                self.lean_excess_blocks_penalty_cap
            ),
            "lean_give_up_penalty_coef": float(self.lean_give_up_penalty),
            "lean_max_closed_blocks": int(self.lean_max_closed_blocks),
            # Part of the same echo: strict termination's tail allowance decides
            # lean/non_termination_rate, so a row that was charged has to say what bound
            # it was charged against. Tightening this moves that rate with no change in
            # behaviour behind it, exactly as the strict trigger itself did.
            "lean_max_trailing_ws": int(self.lean_max_trailing_ws),
            "lean_incremental_optimization": bool(
                self.lean_incremental_optimization
            ),
            "lean_warm_primary_header": bool(self.lean_warm_primary_header),
            "lean_feedback_fallback_on_timeout": bool(
                self.feedback_fallback_on_timeout
            ),
            "lean_parallel_elaboration": bool(self.lean_parallel_elaboration),
            "lean_executor_workers": int(
                LeanRewardManager._executor_workers or 0
            ),
            "lean_warmup_attempts_total": int(warmup_stats.get("attempts", 0)),
            "lean_warmup_failures_total": int(warmup_stats.get("failures", 0)),
            "lean_restart_warmups_total": int(
                warmup_stats.get("restart_attempts", 0)
            ),
            "lean_restart_warmup_failures_total": int(
                warmup_stats.get("restart_failures", 0)
            ),
            "lean_code_chars": int(reward.lean_code_chars),
            **response_shape,
        }
        if self.feedback_aux_enabled:
            reward_extra_info.update(
                {
                    "clean_lean_code": reward.clean_lean_code,
                    "canonical_annotated_code": reward.canonical_annotated_code,
                    "feedback_spans": [list(span) for span in reward.feedback_spans],
                    "error_feedback_spans": [list(span) for span in reward.error_feedback_spans],
                    "has_canonical_feedback": bool(reward.has_canonical_feedback),
                    "canonical_feedback_s": float(reward.canonical_feedback_s),
                    "canonical_feedback_status": reward.canonical_feedback_status,
                    "feedback_fallback": bool(reward.feedback_fallback),
                    "feedback_fallback_s": float(reward.feedback_fallback_s),
                    "theorem_statement_target": reward.theorem_statement_target,
                }
            )

        if extra_info:
            reward_extra_info.update(extra_info)

        return {
            "reward_score": float(final_score),
            "reward_extra_info": reward_extra_info,
        }
