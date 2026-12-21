"""Parsing Lean source out of a model response, and reading its declarations.

Pure text handling: no Lean process, no caches, no I/O. Two jobs.

1. Pull the model's answer out of its completion. The policy emits prose and then a
   fenced ```lean4 block, so the reward has to find the block. Only a CLOSED block
   counts -- a response cut off mid-proof contributes nothing rather than a partial
   proof, which would otherwise be sent to the compiler and score 0 anyway after
   burning a verification slot.

2. Read the declarations back out of Lean source, so the reward can check that the
   candidate proves the theorem it was asked about rather than some other one, and
   can split a proof into its context and its target command.
"""

import re
import sys
from pathlib import Path

_SRC_ROOT = str(Path(__file__).resolve().parents[2])
if _SRC_ROOT not in sys.path:
    sys.path.append(_SRC_ROOT)

from utils.prompt_utils import (  # noqa: E402
    _statement_for_declaration_elaboration,
    split_context_and_command as _split_context_and_command,
)
from utils.lean_cache_utils import mask_lean_comments as _mask_lean_comments  # noqa: E402


# Case-insensitive: the policy sometimes writes ```Lean4. _response_shape already
# counts those, so treating them as unparseable here would score a real proof
# 0.0 as "no_lean_code".
_LEAN_FENCE_OPEN_RE = re.compile(r"```lean4?(?![A-Za-z0-9_])", re.IGNORECASE)


_LEAN_FENCE_RE = re.compile(r"```")


# How many whitespace characters may follow the closing fence and a rollout still counts
# as having STOPPED AT its proof (ends_at_last_closed_lean_block). Default of the
# LEAN_MAX_TRAILING_WS knob lean_reward reads; kept here because this is the only place
# the rule is actually applied, and two sources of truth for one number is how a run
# trains on a reward nobody configured.
#
# 3 is the width of the shapes the SFT format produces -- the response ends "```",
# "```\n" or "```\n\n" -- plus a character of slack. Nothing the policy has a reason to
# emit needs more, and the dumps agree: over 11,503 rollouts with a closed block from four
# runs (${RUN_ROOT}/reward_samples), 10,835 end in a whitespace-only tail and the LONGEST
# is 1 character (821 rows end on the fence itself, 10,014 on a single newline). Zero rows
# exceed 3, so this bound charges nothing on any behaviour observed so far -- it prices a
# padding dodge that is currently hypothetical, at 3x headroom over the observed maximum.
DEFAULT_MAX_TRAILING_WS = 3


def _scan_lean_blocks(text: str) -> tuple[list[tuple[int, int, int]], int, bool]:
    """(closed-block spans, ```lean4 openers consumed, was the LAST opener left unclosed).

    Each span is (body_start, body_end, block_end): ``body_end`` is where the closing
    fence begins; ``block_end`` is just PAST it, so ``text[block_end:]`` is everything
    the policy wrote after finishing that block.

    A fence that itself opens a new lean block does not close the current one --
    the earlier block is treated as an abandoned draft and skipped. A regex
    alone cannot express this: ```` ```lean4 A ```lean4 B ``` ```` would other-
    wise be read as one block whose body is "A ```lean4 B".

    The OPENER count is returned alongside because that skip is otherwise free, and
    "free" is a hole the excess-block ramp falls straight through. Eight honest
    attempts (```` ```lean4 P ``` ```` eight times) scan as eight closed blocks and pay
    the ramp; the same eight attempts written WITHOUT the intermediate closing fences
    scan as ONE closed block with an identical scored body, an identical Lean verdict
    and an identical mask boundary -- and pay nothing. Under the flat penalty that dodge
    was worth 0.10 once; under the ramp it is worth up to the cap (0.40 = 1.13 advantage
    sigma at ROLLOUT_N=8), which is 8x the 0.05 termination signal the shaping exists to
    teach, so the cheapest response to the ramp would have been a formatting change
    rather than a behavioural one. Worse, the text it rewards -- announce a retry, open a
    fence, never close it -- is verbatim the collapse signature described in
    closed_lean_block_count().

    THE THIRD ELEMENT is what keeps that charge off a truncated rollout. The walk exits
    two ways: it runs out of openers (every opener it counted either closed or was
    superseded by a later one), or it finds an opener with no ``` anywhere after it. Only
    the second case leaves a TRAILING unclosed opener, and there is at most one of them
    per response by construction -- the walk stops the moment it sees one. It is reported
    separately rather than subtracted here because the spans, the opener count and this
    flag answer different questions and only lean_block_attempt_count prices any of them.

    An opener count from a SEPARATE regex would not close the hole, it would move it:
    lean_block_count in lean_reward._response_shape matches a whitespace character after
    the lean4 tag and therefore scores ```` ```lean4``` ```` as zero openers, while this
    scanner reads it as a closed block. Counting here, in the same walk, is what makes
    attempts >= closed true by construction.

    ONE scanner, five consumers: the body that gets SCORED (_extract_last_lean_code),
    the closed count that reports self-repair (closed_lean_block_count), the ATTEMPT
    count that prices the excess-block ramp (lean_block_attempt_count), the offset the
    trainer TRUNCATES the response mask at (last_closed_lean_block_end), and the tail
    that decides whether the rollout TERMINATED (ends_at_last_closed_lean_block).
    Deriving any of them from a separate pass -- a ```-counting regex in the trainer,
    say -- would let the reward score one fence while the mask cuts at another,
    reinforcing a block Lean never checked. They cannot disagree if they cannot be
    computed apart.
    """
    text = text or ""
    spans: list[tuple[int, int, int]] = []
    openers = 0
    pos = 0
    while True:
        opener = _LEAN_FENCE_OPEN_RE.search(text, pos)
        if opener is None:
            # Every opener counted was either closed or superseded by a later opener:
            # nothing is dangling at the end of the response.
            return spans, openers, False
        openers += 1
        body_start = opener.end()
        closer = _LEAN_FENCE_RE.search(text, body_start)
        if closer is None:
            # Final block never closed, and no opener follows it either -- this is the
            # TRAILING unclosed opener, the one lean_block_attempt_count does not charge.
            return spans, openers, True
        if _LEAN_FENCE_OPEN_RE.match(text, closer.start()) is not None:
            # Abandoned draft. Restart AT the new opener rather than past it, so the
            # next iteration counts it -- the abandoned one has already been counted.
            pos = closer.start()
            continue
        spans.append((body_start, closer.start(), closer.end()))
        pos = closer.end()


def _closed_lean_block_spans(text: str) -> list[tuple[int, int, int]]:
    """(body_start, body_end, block_end) for every *closed* ```lean4 block.

    Thin view over _scan_lean_blocks for the callers that do not need the opener
    count or the trailing-opener flag. See that function for the scanning rules and why
    one walk feeds all five consumers."""
    return _scan_lean_blocks(text)[0]


def _closed_lean_blocks(text: str) -> list[str]:
    """Bodies of every *closed* ```lean4 block, left to right."""
    text = text or ""
    return [text[start:end] for start, end, _ in _closed_lean_block_spans(text)]


def _extract_last_lean_code(text: str) -> str | None:
    """Return the last *closed* ```lean4 block, or None if there is none.

    Only closed blocks count, so a response cut off mid-proof contributes
    nothing and is scored 0 as "no_lean_code" without spending a Lean compile.
    If an earlier block did close, that one is returned -- it is the last
    completed answer. Mirrors extract_lean_code() in src/utils/prompt_utils.py.
    """
    blocks = _closed_lean_blocks(text or "")
    return blocks[-1].strip() if blocks else None


def closed_lean_block_count(text: str) -> int:
    """How many *closed* ```lean4 blocks a response contains -- i.e. completed attempts.

    Counting fence OPENS instead would overstate self-repair. During one observed training
    collapse the policy kept announcing a second attempt and opening a fence it never
    closed: "corrected" phrasing stayed at ~26% of rollouts while completed second attempts
    fell to 0.4%. Only a closed block is an
    attempt Lean could actually have checked, which is what _extract_last_lean_code scores.
    """
    return len(_closed_lean_block_spans(text or ""))


def lean_block_attempt_count(text: str) -> int:
    """How many ```lean4 attempts a response STARTED, EXCLUDING a trailing unclosed one.

        attempts = closed blocks + intermediate abandoned openers

    An intermediate abandoned opener is one superseded by a LATER opener with no closing
    fence between them. That is the laundering dodge and it is still charged in full. A
    TRAILING unclosed opener -- the response opened a fence and the generation ran out
    before it could close it -- is NOT charged.

    This is what the excess-block ramp is priced on (lean_reward._shaping_penalty), and
    it is deliberately NOT closed_lean_block_count(). The ramp charges for the waste of
    grinding out attempt after attempt, and an attempt the policy opened and walked away
    from cost the same tokens and the same batch latency as one it closed; only the Lean
    compile is saved. Pricing closed blocks alone left a dodge that is CHEAPER in tokens
    than honest behaviour -- drop the intermediate closing fences and eight attempts scan
    as one closed block, same scored body, same verdict, zero charge. See
    _scan_lean_blocks for the measured size of that hole.

    WHY THE TRAILING OPENER CAME BACK OUT. It used to be max(closed, openers), which
    charged it, and that was DOUBLE PRICING: a response cut off mid-attempt already fails
    strict termination (no closing fence, so ends_at_last_closed_lean_block is False) and
    already pays LEAN_NO_TERMINATION_PENALTY for exactly that opener. Charging the ramp
    for it too billed one truncation twice, under two names, on the row least able to do
    anything about it -- the model did not choose to stop mid-fence, the length cap chose
    for it. Worse, it landed hardest on the long, hard, many-attempt rollouts, which is
    precisely the exploration the ramp's threshold was set to leave alone. The
    laundering dodge is untouched by this: dropping the intermediate fences leaves the
    superseded openers, which are still counted, so eight laundered attempts still price
    as eight. Only the ONE opener at the very end of the response, with nothing after it,
    goes free.

      8 honest closed attempts                          -> 8
      8 laundered (only the last one closes)            -> 8
      5 closed + a 6th opener the generation cut off    -> 5

    Still reported as max(closed, ...) rather than the bare arithmetic. The scanner makes
    the subtracted opener one that produced no span (the walk stops at it), so
    closed + intermediate >= closed holds by construction and the max() is not
    load-bearing today; it is there so that a future edit to either regex degrades into
    "charge the larger of the two" instead of silently charging less than the
    closed-block count the trainer already reports.

    What it does NOT catch, stated so nobody reads the number as tighter than it is: a
    policy that writes its retries as unfenced prose and fences only the final answer
    scans as one attempt. That costs the SFT-trained response format and wastes the same
    tokens for no fewer compiles, so it is a much worse trade than the fence dodge, but
    it is not priced here. lean/unclosed_block_rate is the metric that would show the
    fence dodge starting; nothing shows the prose one but response length. Note that the
    same metric no longer counts a truncated final attempt, because this number no longer
    does -- it now reports laundering only, which is what it was added to watch.
    """
    spans, openers, trailing_unclosed = _scan_lean_blocks(text or "")
    return max(len(spans), openers - int(trailing_unclosed))


def lean_block_opener_count(text: str) -> int:
    """How many ```lean4 openers the scanner consumed, trailing unclosed one INCLUDED.

    The RAW opener count, and deliberately not lean_block_attempt_count: this one answers
    "did the response ever start a second attempt", including the attempt the generation
    cap cut off mid-fence. That question is what the give-up penalty
    (lean_reward._give_up_penalty) is gated on, and no existing count can answer it --

        one closed block, then an opener the cap cut off
          closed_lean_block_count -> 1     (the trailing opener closed nothing)
          lean_block_attempt_count -> 1    (a trailing unclosed opener is not charged)
          lean_block_opener_count -> 2     (it DID try again)

    -- so pricing "gave up after one attempt" off either of the other two would charge a
    rollout that was still going when the budget ran out. That row already pays
    LEAN_NO_TERMINATION_PENALTY for exactly that dangling opener; charging it for giving
    up as well would bill one truncation twice under two names, which is the mistake
    lean_block_attempt_count was fixed to stop making.

    Same walk as every other count (see _scan_lean_blocks): openers >= closed blocks by
    construction, so the three can be compared without any risk that a second regex has
    drifted from this one.

    NOT a metric of self-repair and not the thing the excess ramp is priced on. If you
    want "how many attempts is this rollout being charged for", that is
    lean_block_attempt_count.
    """
    return _scan_lean_blocks(text or "")[1]


def has_trailing_unclosed_lean_block(text: str) -> bool:
    """Did the response end with a ```lean4 opener it never closed?

    The third element of the scanner walk, exposed because it is the ONLY count-shaped
    fact about a response that an in-comment fence cannot forge for free.

    WHY THE GIVE-UP CHARGE IS GATED ON THIS AND NOT ON lean_block_opener_count. The
    scanner has no notion of Lean comments, so ``-- ```lean4`` written INSIDE a block
    reads as a second opener. Gating the give-up charge on ``openers <= 1`` therefore let
    one comment line buy the exemption at zero cost, measured on the real functions:

        honest  "```lean4\n<bad proof>\n```"                closed 1 openers 1 -> pays 0.05
        dodge   "```lean4\n-- ```lean4\n<bad proof>\n```"   closed 1 openers 2 -> paid 0.00

    _extract_last_lean_code returns the byte-identical body for both, so the Lean verdict,
    the termination flag, the mask boundary and the token count are all unchanged -- the
    comment was pure profit (+0.05 = 0.141 advantage sigma at the 1/sqrt(8) floor). It was
    not even two-sided via the excess ramp: that row goes from 1 attempt to 2, still
    inside the free band below LEAN_MAX_CLOSED_BLOCKS, so the ramp charges 0.00 either way.

    This flag closes it because every route to the exemption now costs at least as much as
    it saves. ``trailing_unclosed`` is True only when the last opener has no ``` anywhere
    after it, which means the response does not end at a closing fence, which means
    ends_at_last_closed_lean_block is False and the row already pays
    LEAN_NO_TERMINATION_PENALTY (0.05, the same size as the give-up charge). A policy that
    appends "-- ```lean4" after its closing fence to buy the exemption pays exactly what
    it saves, and those tokens are past the mask boundary so they carry no gradient either.

    It keeps the population the exemption exists for, which is the whole reason
    lean_block_opener_count was introduced: a rollout that closed one block, opened a
    second and was cut off by the length cap has trailing_unclosed True and stays exempt.
    What it no longer exempts is a LAUNDERED second attempt (one closed block, an earlier
    opener superseded with no fence between) -- and that is correct rather than a
    regression, because that shape is verbatim the laundering dodge _scan_lean_blocks
    exists to charge, and lean_block_attempt_count already prices it as 2 attempts.
    """
    return _scan_lean_blocks(text or "")[2]


def last_closed_lean_block_end(text: str) -> int:
    """Character offset in ``text`` just PAST the last *closed* ```lean4 block, or -1.

    This is the boundary the trainer zeroes the GRPO response mask after (see
    verl/trainer/ppo/ray_trainer.py in the veRL fork). The scalar group advantage is
    broadcast over EVERY generated token, so text the reward never read still carries
    gradient.

    It is NOT that the tail gets reinforced -- that was measured and is false. Derailed
    rollouts almost never verify (6 of 2852 verified rollouts carried a tail), so the
    tail rides a negative advantage. The failure is that nothing CORRECTS it: at step 165,
    56 of 88 gibberish rows sat at advantage exactly 0.0, and seq-mean-token-mean thins
    what negative signal there is by 14-26x per token. Unscored and uncorrected, the mode
    plateaued at 20-43% of rollouts for 36 steps. Nothing after this offset was ever read
    by the reward, so nothing after it should carry loss either way.

    Two properties the trainer depends on, both load-bearing:

    * -1 means "no closed block", and the trainer MUST read it as "keep the whole
      mask", never as "cut at 0". A fully masked row is dropped from the sequence
      average outright, so the no_lean_code penalty would yield no gradient at all and
      the degenerate mode this is meant to price would become unpunishable.
    * The offset is PAST the closing fence, not at the end of the block body. Cutting
      at the body end starves the closing ``` of gradient, so the policy is never
      reinforced for closing its fence -- precisely the collapse
      closed_lean_block_count() documents, where "corrected" phrasing stayed at ~26% of
      rollouts while completed second attempts fell to 0.4%.

    The offset indexes the ORIGINAL response string, exactly as the reward manager
    decoded it (skip_special_tokens=True over the attention-masked response ids), so
    the trainer's char->token mapping must run against that same decode.
    """
    spans = _closed_lean_block_spans(text or "")
    return spans[-1][2] if spans else -1


def text_after_last_closed_lean_block(text: str) -> str | None:
    """Everything the policy wrote AFTER its last closed ```lean4 block, or None if none.

    None and "" are different answers and the caller must keep them apart: None means no
    block ever closed, so there is no "after" at all, while "" means a block closed and
    the response stopped on the closing fence -- the shape strict termination wants.

    Same scanner as everything else in this file, for the same reason
    (_scan_lean_blocks): the boundary the tail is measured from is the boundary the
    reward SCORED at and the trainer MASKS at, so "the response ends at its proof"
    cannot mean one thing to termination and another to scoring.

    NOT the termination test on its own -- ends_at_last_closed_lean_block also requires
    the block body to be non-blank, because ```` ```lean4``` ```` has an empty tail and
    is scored no_lean_code. Use that function, not a tail check on this one.
    """
    spans = _closed_lean_block_spans(text or "")
    if not spans:
        return None
    return (text or "")[spans[-1][2] :]


def ends_at_last_closed_lean_block(
    text: str, *, max_trailing_ws: int = DEFAULT_MAX_TRAILING_WS
) -> bool:
    """Is the response ``` ```lean4 <code> ``` ``` plus at most N whitespace characters?

    <code> must be non-blank. ```` ```lean4``` ```` scans as a closed block, so asking
    only "does a span exist" made two characters enough to be TERMINATED while the
    reward scored the row no_lean_code -- reopening by the back door the close-early-
    and-stop dodge that _response_terminated_strict deliberately refuses to exempt
    (-0.10 terminated, versus -0.15 for stopping with no fence at all). It is not the
    cheapest route to a free stop -- a block holding `theorem t ... := by sorry` scores
    0.0 outright -- so this is mostly metric integrity: an empty-fence drift would raise
    lean/terminated_rate and lean/attempts_mean and lower lean/non_termination_rate, and
    read as the termination rule working.

    Only TERMINATION is gated on the body. The block still counts for
    closed_lean_block_count and still sets the mask boundary, because an empty block is
    a real fence pair that the reward really did read up to.

    Condition 3 of strict termination (lean_reward._response_terminated_strict): a
    rollout that stopped on EOS but wrote three more paragraphs after its proof did not
    "finish", it merely ran out of things to say. The reward never read those paragraphs
    (see last_closed_lean_block_end for what that costs), so counting them as a clean
    finish prices "stop eventually" the same as "stop when you are done".

    Whitespace is Python's, i.e. unicode-aware: a trailing NBSP is whitespace and still
    counts as terminated, a zero-width space is NOT and does not. Erring toward "did not
    terminate" on invisible junk is the safe direction -- the cost is 0.05 on a rollout
    that emitted an invisible character it had no reason to emit, and the alternative is
    a character class the policy can hide a tail behind.

    The whitespace allowance is BOUNDED (``max_trailing_ws``, default
    DEFAULT_MAX_TRAILING_WS = 3), which it was not when this first shipped. The rule
    being taught is "end on the closed fence and stop", and an unbounded allowance is not
    that rule: a policy can emit arbitrary padding after its proof at zero cost, which is
    the same unscored-region problem the mask and the non-termination penalty exist to
    close, in a cheaper disguise. Padding sits past last_closed_lean_block_end, so the
    reward never read it and the mask cuts it -- but on a verified row it still costs
    generation budget and still holds up the batch, and nothing charged for it.

    Over the bound it is a tail like any other: NOT terminated, so the row pays the same
    0.05 as a row that wrote three paragraphs. 0 is a legal setting and means the
    response must end on the closing fence itself, with nothing after it at all.

    Deliberately not a text heuristic on the END of the string: `text.endswith("```")` is
    satisfied by appending three backticks, which also perturbs _closed_lean_block_spans
    and would literally pay the policy to corrupt the parser the reward depends on. This
    asks the scanner where the block ended and reads what follows.
    """
    spans = _closed_lean_block_spans(text or "")
    if not spans:
        return False
    body_start, body_end, block_end = spans[-1]
    if not (text or "")[body_start:body_end].strip():
        return False
    tail = (text or "")[block_end:]
    # Two separate rejections, not one: .strip() decides WHAT the tail is made of
    # (whitespace or not) and len() decides how much of it there is. A non-whitespace
    # tail fails on the first test at any length, so the bound never buys a policy three
    # free characters of prose.
    if tail.strip():
        return False
    return len(tail) <= max_trailing_ws


DECLARATION_START_RE = re.compile(
    r"(?m)^\s*(?:@\[[^\n]*\]\s*)*"
    r"(?:(?:private|protected|noncomputable|unsafe|local)\s+)*"
    r"(?:theorem|lemma|example)\b"
)


DECLARATION_NAME_RE = re.compile(
    r"(?m)^\s*(?:@\[[^\n]*\]\s*)*"
    r"(?:(?:private|protected|noncomputable|unsafe|local)\s+)*"
    r"(theorem|lemma)\s+([^\s:\(\{\[\|]+)"
)


MAX_HEARTBEATS_RE = re.compile(
    # Lean accepts digit separators: `maxHeartbeats 0_000` is a legal way to say
    # "unlimited" that a \d+ pattern silently walks past, leaving the cap unapplied.
    r"(?m)^(\s*set_option\s+maxHeartbeats\s+)(\d[\d_]*)(\b.*)$"
)


SORRY_RE = re.compile(r"(?<![A-Za-z0-9_'])sorry(?![A-Za-z0-9_'])", re.IGNORECASE)


ADMIT_RE = re.compile(r"(?<![A-Za-z0-9_'])admit(?![A-Za-z0-9_'])", re.IGNORECASE)


ESCAPE_HATCH_RE = re.compile(
    # Modifiers and attributes must be tolerated before the keyword, exactly as
    # DECLARATION_START_RE does. `private axiom cheat : False` compiles, `target`
    # can then be proved from it, and without this the row scores a full 1.0 --
    # the policy could prove any proposition it liked.
    r"(?m)^[ \t]*(?:@\[[\s\S]*?\][ \t]*\n?[ \t]*)*"
    r"(?:(?:private|protected|noncomputable|unsafe|local|scoped)[ \t]+)*"
    r"(?:axiom|constant|opaque)\b"
    r"|(?<![A-Za-z0-9_'])unsafe(?![A-Za-z0-9_'])"
    # Metaprogramming can install an axiom with no declaration syntax at all --
    # `run_cmd Lean.addDecl (.axiomDecl ...)` elaborates cleanly, and neither the
    # keyword pattern above nor DeclarationInfo.kind can see it, because the
    # declaration extractor reports syntax while run_cmd mutates the environment.
    r"|(?<![A-Za-z0-9_'])(?:run_cmd|run_elab|addDecl|elab|macro_rules|macro|syntax)"
    r"(?![A-Za-z0-9_'])"
)


DECLARATION_PROOF_START_RE = re.compile(r":=\s*by\b")


def _split_preserving_comments(code: str) -> tuple[str, str, bool]:
    """Split at the target declaration while retaining original comments."""
    text = (code or "").strip()
    if not text:
        return "", "", False
    match = DECLARATION_START_RE.search(_mask_lean_comments(text))
    if match is None:
        return "", text, False
    return text[: match.start()].strip(), text[match.start() :].strip(), True


def _replace_max_heartbeats(code: str, max_heartbeats: int) -> str:
    if max_heartbeats <= 0:
        return code

    def replace(match: re.Match[str]) -> str:
        value = int(match.group(2).replace("_", ""))
        if value == 0 or value > max_heartbeats:
            return f"{match.group(1)}{max_heartbeats}{match.group(3)}"
        return match.group(0)

    return MAX_HEARTBEATS_RE.sub(replace, code)


def _has_lean_declaration(code: str) -> bool:
    return DECLARATION_START_RE.search(code or "") is not None


def _declaration_names(code: str) -> list[str]:
    return [match.group(2) for match in DECLARATION_NAME_RE.finditer(code or "")]


def _target_declaration_name(code: str) -> str | None:
    names = _declaration_names(code)
    return names[-1] if names else None


def _declaration_statement_for_elaboration(code: str) -> str | None:
    _, proof_cmd, found_decl = _split_context_and_command(code)
    if not found_decl:
        return None
    match = DECLARATION_PROOF_START_RE.search(proof_cmd)
    if match is None:
        return None
    return _statement_for_declaration_elaboration(proof_cmd[: match.end()])


def _theorem_statement_ce_target(problem_lean: str) -> str:
    _, theorem_code, found_decl = _split_context_and_command(problem_lean)
    if not found_decl:
        return ""

    match = DECLARATION_PROOF_START_RE.search(theorem_code)
    if match is not None:
        return theorem_code[: match.end()].rstrip() + "\n"

    theorem_code = theorem_code.rstrip()
    if theorem_code.endswith(":="):
        return theorem_code + " by\n"
    if theorem_code.endswith("by"):
        return theorem_code + "\n"
    return ""


# --- what the candidate actually declared -------------------------------------------

# Reward for proving the requested statement under a different name. The proposition
# is what matters mathematically, so this is not a failure -- but the task asked for a
# named theorem, so it is not full marks either.
# Proving the requested SIGNATURE under a different name is detected and reported as
# its own status, but scores 0.0 like any other wrong declaration -- the task asks for
# a named theorem. A partial-credit tier was tried and removed: it fired on 0 of 314
# observed verified proofs (the SFT format has the model restate the statement
# verbatim), while making the reward non-binary, which forced the group-std floor down
# 3.3x and weakened its protection. If the status ever shows a non-trivial rate,
# reintroducing partial credit is a two-line change -- and MIN_REWARD_GAP must move
# with it, or the floor will suppress the very signal the tier adds.
RENAMED_DECLARATION_REWARD = 0.0

# Smallest distance between two distinct successful outcomes; sets the GRPO group-std
# floor (grpo.sh computes MIN_REWARD_GAP / sqrt(rollout.n)). The floor must sit just
# below the smallest std any group with real correctness variance can have, which for
# a binary 0/1 reward is 1/sqrt(G).
MIN_REWARD_GAP = 1.0


def _declaration_identifiers(declaration) -> tuple[str, ...]:
    """Every name a declaration answers to, including its namespace-qualified form."""
    names = []
    for attr in ("name", "full_name"):
        value = getattr(declaration, attr, None)
        if value:
            names.append(str(value))
            names.append(str(value).rsplit(".", 1)[-1])
    return tuple(dict.fromkeys(names))


def classify_declaration_match(response, expected_signature, expected_name):
    """How the candidate's declarations relate to the one that was requested.

    Returns "exact", "renamed" or "missing".

    Signature and name must come from the SAME declaration. Checking them
    independently lets a candidate satisfy the name with one declaration and the
    signature with another -- e.g. `theorem target : True` alongside
    `theorem decoy : (1:Nat) = 1` -- and collect full reward for proving neither.
    """
    if not expected_signature:
        return "missing"
    renamed = False
    for declaration in getattr(response, "declarations", None) or []:
        signature = getattr(getattr(declaration, "signature", None), "pp", None)
        if signature != expected_signature:
            continue
        identifiers = _declaration_identifiers(declaration)
        full_name = str(getattr(declaration, "full_name", "") or "")
        if full_name.startswith("_private."):
            # `private theorem target` elaborates as _private.0.target: the requested
            # global declaration was never created, even though the short name matches.
            renamed = True
            continue
        # No name information at all means we cannot SEE a rename, and absent evidence
        # is not evidence: downgrading here would penalise a correct proof whenever a
        # Lean response happens not to carry names.
        if not expected_name or not identifiers or expected_name in identifiers:
            return "exact"
        renamed = True
    return "renamed" if renamed else "missing"


def declaration_fingerprints(response) -> set[tuple[str, str]]:
    """(signature, value) for each declaration, so a changed BODY is visible.

    Signatures alone cannot see it: redefining `def hard : Prop := False` as
    `:= True` keeps the signature `hard : Prop` intact while inverting what the
    theorem means.
    """
    out = set()
    for declaration in getattr(response, "declarations", None) or []:
        signature = getattr(getattr(declaration, "signature", None), "pp", None)
        if not signature:
            continue
        value = getattr(getattr(declaration, "value", None), "pp", None) or ""
        # Keyed by identity too: without the name, an unrelated decoy declaration with
        # the same type and body satisfies the fingerprint of one that was tampered with.
        name = str(getattr(declaration, "full_name", "") or getattr(declaration, "name", "") or "")
        out.add((name, signature, str(value)))
    return out


def declares_axiom(response) -> bool:
    """Whether the candidate introduced an axiom, opaque or constant.

    Lean considers an axiom perfectly valid code, so lean_code_is_valid cannot see
    this; asserting the goal as an axiom would otherwise verify and score full marks.
    ESCAPE_HATCH_RE catches it in the source before Lean runs; this catches it after,
    from what Lean actually elaborated, and so cannot be dodged by formatting.
    """
    for declaration in getattr(response, "declarations", None) or []:
        kind = str(getattr(declaration, "kind", "") or "").lower()
        if kind in {"axiom", "opaque", "constant"}:
            return True
    return False


# --- what the proof actually depends on ------------------------------------------------

# The three axioms classical Mathlib is built on. Anything else in a proof's dependency
# list was introduced by the candidate.
#
# The likeliest arrival is not a hand-written `axiom` but `native_decide`, which closes
# any decidable goal by trusting the compiler instead of the kernel and shows up here as
# Lean.ofReduceBool. Lean accepts it, so it scores a full 1.0, and no source pattern
# catches it. It is absent from the rollouts so far, but 7% of them already reach for
# plain `decide`, and RL is precisely the process that would find the stronger version.
PERMITTED_AXIOMS = frozenset({"propext", "Classical.choice", "Quot.sound"})

_AXIOM_LIST_RE = re.compile(r"depends on axioms:\s*\[([^\]]*)\]")


def axiom_probe_command(theorem_name: str) -> str:
    """The `#print axioms` line to append to a verification command."""
    return f"#print axioms {theorem_name}"


def axiom_probe_report(response, after_line: int) -> tuple[bool, tuple[str, ...]]:
    """(did the probe report at all, axioms it named that Mathlib does not sanction).

    The first element is what makes a silent regression visible. A proof that depends on
    nothing forbidden and a probe that never ran both yield an empty second element, and
    only the flag tells them apart. If a Lean upgrade reworded the message, or the target
    name stopped resolving, every probe would quietly report nothing and the gate would
    fail open across a whole run without a single failure appearing anywhere.
    """
    seen = False
    found: list[str] = []
    for message in getattr(response, "messages", None) or []:
        start = getattr(getattr(message, "start_pos", None), "line", None)
        if start is not None and start <= after_line:
            continue
        text = str(getattr(message, "data", "") or "")
        if "depend" in text and "axiom" in text:
            seen = True
        match = _AXIOM_LIST_RE.search(text)
        if not match:
            continue
        for name in match.group(1).split(","):
            name = name.strip()
            if name and name not in PERMITTED_AXIOMS:
                found.append(name)
    return seen, tuple(dict.fromkeys(found))


def forbidden_axioms(response, after_line: int) -> tuple[str, ...]:
    """Axioms the proof depends on that Mathlib does not sanction.

    This is the only gate on the goal-assertion family that cannot be dodged by
    formatting. Every text-level check -- the keyword regex, DeclarationInfo.kind, the
    metaprogramming patterns -- matches on how an axiom was WRITTEN, and Lean has more
    ways to install one than a pattern can enumerate (`run_cmd Lean.addDecl`, attributes,
    tactic-level assignment). `#print axioms` reports what the kernel actually depends
    on, so it sees all of them at once.

    Only messages after ``after_line`` are considered: that is where the probe's output
    lives, and the proof's own diagnostics must not be parsed as an axiom list.
    """
    return axiom_probe_report(response, after_line)[1]
