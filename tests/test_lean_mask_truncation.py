"""Guards for the GRPO response-mask truncation after the last CLOSED ```lean4 block.

The reward reads exactly one thing out of a rollout: the last closed lean block. Nothing
after that block's closing fence is compiled, scored, or even looked at. GRPO, though,
broadcasts the single scalar advantage over EVERY generated token, so on a VERIFIED
rollout the trailing garbage was reinforced exactly as hard as the proof -- up to +2.83 at
the 1/sqrt(8) std floor. Measured: rollout gibberish 1.2% -> 46.9% in two steps
(128 -> 130), entropy 0.019 -> 3.5, kl_loss 5.7e-03 -> 1.4e-01.

These tests exercise the char/byte -> token mapping and the mask zeroing on synthetic
tensors, with no GPU and no model, plus the WIRED advantage path -- the previous mask
change in this fork passed a direct-call test while the mask was never forwarded.

The fake tokenizer below is a real byte-level BPE in miniature: it stores each token as
its UTF-8 bytes run through the GPT-2 byte->unicode map, one character per byte, which is
the single property the byte-length table depends on.
"""

import importlib.util
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("verl")

from omegaconf import OmegaConf  # noqa: E402

import verl  # noqa: E402
from verl.protocol import DataProto  # noqa: E402
from verl.trainer.config.algorithm import AlgoConfig  # noqa: E402
from verl.trainer.ppo.core_algos import AdvantageEstimator  # noqa: E402
from verl.trainer.ppo.ray_trainer import (  # noqa: E402
    _LEAN_TAIL_VALIDATION_ATTEMPTS,
    RayPPOTrainer,
    build_token_byte_lengths,
    build_token_trailing_ws_bytes,
    compute_advantage,
    lean_tail_response_mask,
    token_byte_lengths_agree_with_decode,
)

REPO = Path(__file__).resolve().parents[1]
# The veRL fork under test: the checkout that is imported.
VERL = Path(verl.__file__).resolve().parents[1]


def _load(name, relative):
    spec = importlib.util.spec_from_file_location(name, REPO / relative)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


lcu = _load("lcu_for_mask", "src/training/grpo/lean_code_utils.py")


def _bytes_to_unicode():
    """The GPT-2 byte->unicode map: exactly one character per byte."""
    printable = (
        list(range(ord("!"), ord("~") + 1))
        + list(range(ord("¡"), ord("¬") + 1))
        + list(range(ord("®"), ord("ÿ") + 1))
    )
    mapped = printable[:]
    extra = 0
    for byte in range(256):
        if byte not in printable:
            printable.append(byte)
            mapped.append(256 + extra)
            extra += 1
    return {byte: chr(code) for byte, code in zip(printable, mapped)}


BYTE_ENCODER = _bytes_to_unicode()


def _surface(piece: str) -> str:
    return "".join(BYTE_ENCODER[byte] for byte in piece.encode("utf-8"))


class ByteBPETokenizer:
    """Minimal byte-level BPE stand-in (Qwen3-shaped), no model and no files."""

    def __init__(self, pieces, special_names=("<|im_end|>", "<|endoftext|>")):
        unique = sorted(set(pieces))
        self._vocab = {}
        self._text = {}
        for token_id, piece in enumerate(unique):
            self._vocab[_surface(piece)] = token_id
            self._text[token_id] = piece
        self.all_special_ids = []
        self.special = {}
        for offset, name in enumerate(special_names):
            token_id = len(unique) + offset
            self._vocab[name] = token_id
            self._text[token_id] = ""
            self.all_special_ids.append(token_id)
            self.special[name] = token_id
        self.vocab_size = len(self._vocab)
        self.eos_token_id = self.special["<|im_end|>"]
        self.added_tokens_decoder = {}

    def get_vocab(self):
        return dict(self._vocab)

    def decode(self, ids, skip_special_tokens=False):
        out = []
        for token_id in ids:
            token_id = int(token_id)
            if token_id in self.all_special_ids and skip_special_tokens:
                continue
            out.append(self._text[token_id])
        return "".join(out)

    def ids(self, pieces):
        return [self._vocab[_surface(piece)] for piece in pieces]


PROOF = [
    "Here", " is", " the", " proof", ":\n",
    "```lean4", "\n", "theorem", " foo", " :", " True", " :=", " by", " trivial", "\n", "```", "\n",
]
TAIL = ["Wait", ",", " actually", " let", " me", " try", " again", ".", " ```lean4", "\n", "sorry"]
UNICODE = ["-- ", "θ", " \U0001d55c", " étape", "\n"]

# Real Qwen3 merges the closing fence with the newlines that follow it into ONE token
# ("```\n\n"), so the boundary genuinely lands mid-token on ordinary rollouts.
FUSED = PROOF[:-2] + ["```\n\n"] + TAIL

TOK = ByteBPETokenizer(PROOF + TAIL + UNICODE + FUSED + [" ", "x"])
EOS = TOK.eos_token_id
PAD = TOK.special["<|endoftext|>"]
TABLE = build_token_byte_lengths(TOK)
# The companion table the EOS adjacency rule reads: trailing ASCII-whitespace bytes per
# token. Passing None instead is the FAIL-OPEN path and keeps the pre-adjacency
# behaviour, so a test that means to exercise the rule must pass this one.
WS = build_token_trailing_ws_bytes(TOK, TABLE)


def _rows(rows, width=None):
    """Pack per-row piece lists into (responses, response_mask, texts).

    A row is a list of pieces, optionally ending with the int EOS id.
    """
    encoded = []
    texts = []
    for pieces in rows:
        ids = []
        text = []
        for piece in pieces:
            if isinstance(piece, int):
                ids.append(piece)
            else:
                ids.extend(TOK.ids([piece]))
                text.append(piece)
        encoded.append(ids)
        texts.append("".join(text))
    width = width or max(len(ids) for ids in encoded)
    responses = torch.full((len(encoded), width), PAD, dtype=torch.long)
    response_mask = torch.zeros((len(encoded), width), dtype=torch.long)
    for row, ids in enumerate(encoded):
        responses[row, : len(ids)] = torch.tensor(ids, dtype=torch.long)
        response_mask[row, : len(ids)] = 1
    return responses, response_mask, texts


def _byte_offset(text):
    """The boundary the reward manager emits, via the REAL project parser."""
    end_char = lcu.last_closed_lean_block_end(text)
    if end_char < 0:
        return -1
    return len(text[:end_char].encode("utf-8"))


# --------------------------------------------------------------------------- byte table


def test_byte_table_is_the_byte_length_of_every_token():
    for surface, token_id in TOK.get_vocab().items():
        if token_id in TOK.all_special_ids:
            continue
        assert TABLE[token_id] == len(TOK.decode([token_id]).encode("utf-8")), surface


def test_special_ids_contribute_zero_bytes():
    """skip_special_tokens=True drops them from the string the reward measured."""
    for token_id in TOK.all_special_ids:
        assert TABLE[token_id] == 0


def test_table_reproduces_the_decoded_response():
    responses, response_mask, _ = _rows([PROOF + TAIL + [EOS]])
    lengths = response_mask.sum(dim=1).numpy()
    assert token_byte_lengths_agree_with_decode(TOK, TABLE, responses.numpy(), lengths)


def test_a_wrong_table_is_rejected_rather_than_trusted():
    """A non-byte-level vocabulary must disable the cut, not shift it."""
    responses, response_mask, _ = _rows([PROOF + TAIL + [EOS]])
    lengths = response_mask.sum(dim=1).numpy()
    wrong = TABLE.copy()
    wrong[TOK.ids([" proof"])[0]] += 1
    assert not token_byte_lengths_agree_with_decode(TOK, wrong, responses.numpy(), lengths)


# ------------------------------------------------------------------------ the mapping


def test_the_kept_prefix_ends_at_the_closing_fence():
    responses, response_mask, texts = _rows([PROOF + TAIL])
    mask, stats = lean_tail_response_mask(
        responses, response_mask, [_byte_offset(texts[0])], TABLE, eos_ids=[EOS]
    )
    keep = int(mask[0].long().sum())
    kept_text = TOK.decode(responses[0, :keep].tolist(), skip_special_tokens=True)
    # PAST the closing fence, never at the start of it: cutting at the body end would
    # starve the closing ``` of gradient, which is the collapse this change is fixing.
    assert kept_text.startswith("".join(PROOF[:-1]))
    # ...and then exactly ONE token more -- here PROOF's own trailing newline. The whole
    # garbage tail is still gone.
    assert kept_text == "".join(PROOF)
    assert stats["truncated_rows"] == 1.0
    assert stats["fallback_rows"] == 0.0


def test_everything_after_the_last_closed_block_is_zeroed():
    responses, response_mask, texts = _rows([PROOF + TAIL])
    mask, stats = lean_tail_response_mask(
        responses, response_mask, [_byte_offset(texts[0])], TABLE, eos_ids=[EOS]
    )
    keep = len(TOK.ids(PROOF))  # through the closing fence, plus the one token after it
    assert mask[0, :keep].all()
    assert not mask[0, keep:].any()
    assert stats["masked_tokens"] == float(int(response_mask[0].sum()) - keep)


def test_a_multibyte_prefix_needs_the_byte_offset_not_the_char_offset():
    """The mapping is over BYTES; a char offset would cut early on any non-ASCII prose."""
    pieces = UNICODE + PROOF + TAIL
    responses, response_mask, texts = _rows([pieces])
    text = texts[0]
    end_char = lcu.last_closed_lean_block_end(text)
    end_byte = len(text[:end_char].encode("utf-8"))
    assert end_byte > end_char  # the row really does contain multi-byte characters

    by_bytes, _ = lean_tail_response_mask(responses, response_mask, [end_byte], TABLE)
    by_chars, _ = lean_tail_response_mask(responses, response_mask, [end_char], TABLE)
    kept_bytes = TOK.decode(responses[0, : int(by_bytes[0].long().sum())].tolist(), True)
    kept_chars = TOK.decode(responses[0, : int(by_chars[0].long().sum())].tolist(), True)
    # Stated as "everything the reward read survives" rather than "ends with ```", because
    # the cut keeps one token PAST the fence and that token is usually whitespace.
    assert kept_bytes.startswith(text[:end_char])
    # Feeding the char offset would drop real proof tokens -- silent, sign-correct-looking
    # gradient loss on a verified rollout. One token of grace does not rescue it (measured
    # here: the closing fence itself is still cut off). Pinned so nobody "simplifies" the key.
    assert not kept_chars.startswith(text[:end_char])
    assert not kept_chars.rstrip().endswith("```")


def test_a_boundary_inside_a_token_keeps_that_token_whole():
    """The closing fence usually shares a token with the newlines after it. Keeping that
    token whole errs toward one extra character of whitespace; cutting it would delete the
    fence itself, which is the collapse mode (the policy stopped closing its fences)."""
    responses, response_mask, texts = _rows([FUSED])
    text = texts[0]
    end_char = lcu.last_closed_lean_block_end(text)
    mask, stats = lean_tail_response_mask(
        responses, response_mask, [_byte_offset(text)], TABLE
    )
    kept = TOK.decode(responses[0, : int(mask[0, : int(response_mask[0].sum())].long().sum())].tolist(), True)
    assert stats["truncated_rows"] == 1.0
    # Everything the reward READ is kept.
    assert kept.startswith(text[:end_char])
    # The "\n\n" fused onto the closing fence, and then the ONE token of grace -- which on
    # this row is the first token of the garbage tail, kept deliberately so the loss can
    # push it down. Everything past it is gone.
    assert kept == text[:end_char] + "\n\n" + TAIL[0]
    assert TAIL[1] not in kept


# ------------------------------------------------------------------- the fatal sentinel


def test_no_closed_block_keeps_the_entire_mask():
    """-1 means KEEP EVERYTHING. Read as "cut at 0" the row would be fully masked, drop
    out of the sequence average, and the -0.10 no_lean_code penalty would produce no
    gradient at all -- making the degenerate mode this change targets unpunishable."""
    responses, response_mask, texts = _rows([["Here", " is", " the", " proof", ":\n"]])
    assert lcu.last_closed_lean_block_end(texts[0]) == -1
    mask, stats = lean_tail_response_mask(responses, response_mask, [-1], TABLE)
    assert mask.all()
    assert (mask.long() * response_mask).sum() == response_mask.sum()
    assert stats["no_block_rows"] == 1.0
    assert stats["truncated_rows"] == 0.0


def test_no_row_is_ever_masked_to_nothing():
    """Whatever the offset, a row that had tokens keeps at least one."""
    rows = [PROOF + TAIL, ["Here", " is", " the", " proof", ":\n"], PROOF]
    responses, response_mask, texts = _rows(rows)
    offsets = [_byte_offset(text) for text in texts]
    for shift in (-1, 0, 1, 5, 10 ** 6):
        candidates = [-1 if off < 0 else max(off + shift, 0) for off in offsets]
        mask, _ = lean_tail_response_mask(responses, response_mask, candidates, TABLE)
        kept = (mask.long() * response_mask).sum(dim=1)
        assert int(kept.min()) >= 1


# -------------------------------------------------------------- the EOS adjacency carve
#
# The carve-out used to be unconditional: the terminal EOS was force-kept wherever it sat.
# skip_special_tokens hides it from the decoded string, so it always sorts past the
# boundary, and masking it would remove all gradient on "stop here" -- the exact behaviour
# the non-termination penalty is meant to teach. That reasoning holds for an EOS that
# follows the proof. It inverts for one that follows 5000 garbage tokens: the row then
# keeps exactly two islands of gradient, the proof and the EOS, and the EOS collects the
# ROW's advantage. A derailed row sits BELOW its group mean (it pays the 0.15
# non-termination penalty, and rollouts that never stop cleanly verified 0.1% of the time
# over steps 100-125), so that advantage is NEGATIVE and the force-keep was spending it to
# teach the policy not to stop.


def _eos_kept(pieces, ws=WS, max_trailing_ws=3):
    """(was the terminal EOS kept, stats) for one row."""
    responses, response_mask, texts = _rows([pieces])
    mask, stats = lean_tail_response_mask(
        responses,
        response_mask,
        [_byte_offset(texts[0])],
        TABLE,
        eos_ids=[EOS],
        token_trailing_ws=ws,
        max_trailing_ws=max_trailing_ws,
    )
    valid_len = int(response_mask[0].sum())
    return bool(mask[0, valid_len - 1]), stats


def test_a_distant_eos_behind_a_garbage_tail_is_masked_out():
    """The row this rule exists for. The EOS is the last token of a long tail the reward
    never read, and force-keeping it hands that tail a negative gradient on the one token
    that means "stop"."""
    responses, response_mask, texts = _rows([PROOF + TAIL + [EOS]])
    mask, stats = lean_tail_response_mask(
        responses,
        response_mask,
        [_byte_offset(texts[0])],
        TABLE,
        eos_ids=[EOS],
        token_trailing_ws=WS,
    )
    valid_len = int(response_mask[0].sum())
    assert not mask[0, valid_len - 1]
    assert stats["eos_masked_rows"] == 1.0
    # The whole tail INCLUDING the EOS, and nothing before the token of grace.
    assert stats["masked_tokens"] == float(len(TOK.ids(TAIL)) + 1)
    # Stated the other way round too: everything from the token of grace (PROOF's own
    # trailing newline) onwards, and not one token before it.
    assert stats["masked_tokens"] == float(valid_len - len(TOK.ids(PROOF)))
    assert stats["truncated_rows"] == 1.0


def test_the_eos_adjacent_to_the_kept_boundary_is_still_force_kept():
    """The ordinary clean shape: closing fence, the token of grace, then stop. Nothing
    separates the EOS from what was kept, so it keeps its gradient -- and the row is not
    counted as truncated, because nothing was removed from it."""
    kept, stats = _eos_kept(PROOF + [EOS])
    assert kept
    assert stats["eos_masked_rows"] == 0.0
    assert stats["masked_tokens"] == 0.0
    assert stats["truncated_rows"] == 0.0


def test_an_eos_behind_permitted_whitespace_is_still_force_kept():
    """A rollout that ends its proof and pads with a couple of newlines is TERMINATED by
    the reward's own rule (lean_code_utils.ends_at_last_closed_lean_block, at most
    LEAN_MAX_TRAILING_WS characters) and pays nothing. Deleting its stop token would
    punish in the mask what the reward deliberately does not charge."""
    kept, stats = _eos_kept(PROOF[:-1] + ["\n", "\n", "\n"] + [EOS])
    assert kept
    assert stats["eos_masked_rows"] == 0.0
    # The padding past the token of grace is still masked -- it was never read by the
    # reward. Only the EOS decision changed.
    assert stats["masked_tokens"] == 2.0


def test_the_whitespace_allowance_is_bounded_exactly_as_the_reward_bounds_it():
    """One character over LEAN_MAX_TRAILING_WS and the reward stops calling the row
    terminated; the mask stops force-keeping its EOS at the same place. An unbounded
    allowance is a free tail in a cheaper disguise."""
    assert _eos_kept(PROOF[:-1] + ["\n"] * 3 + [EOS])[0]
    kept, stats = _eos_kept(PROOF[:-1] + ["\n"] * 4 + [EOS])
    assert not kept
    assert stats["eos_masked_rows"] == 1.0
    # ...and the same row IS terminated once the knob permits it, which is what makes this
    # one rule rather than two that happen to agree today.
    assert _eos_kept(PROOF[:-1] + ["\n"] * 4 + [EOS], max_trailing_ws=4)[0]


def test_a_short_non_whitespace_gap_does_not_buy_the_eos_a_carve_out():
    """The length bound alone is not the rule. Two characters of prose after the fence is
    a tail, not padding, and the reward scores it exactly as it scores three paragraphs."""
    kept, stats = _eos_kept(PROOF[:-1] + ["x", "x"] + [EOS])
    assert not kept
    assert stats["eos_masked_rows"] == 1.0


def test_the_whitespace_fused_onto_the_closing_fence_counts_toward_the_allowance():
    """Qwen3 merges the fence with the newlines behind it into one "```\n\n" token, so
    part of the trailing whitespace lives INSIDE the boundary token, past the boundary.
    Counting only whole tokens after it would let a row spend that whitespace twice."""
    row = PROOF[:-2] + ["```\n\n"] + [" ", " "] + [EOS]
    assert not _eos_kept(row)[0]  # 2 fused + 2 spaces = 4 > 3
    assert _eos_kept(row, max_trailing_ws=4)[0]


def test_zero_byte_specials_are_transparent_between_a_fence_and_an_eos():
    """A special id contributes nothing to the string the reward measured, so it cannot be
    the thing separating a proof from its EOS."""
    kept, stats = _eos_kept(PROOF + [PAD, EOS])
    assert kept
    assert stats["eos_masked_rows"] == 0.0


def test_a_missing_whitespace_table_keeps_every_eos():
    """Fail OPEN. A tokenizer that will not hand over a usable vocab is not evidence that
    a row rambled, and deleting a real stop token is the more expensive mistake."""
    kept, stats = _eos_kept(PROOF + TAIL + [EOS], ws=None)
    assert kept
    assert stats["eos_masked_rows"] == 0.0
    assert stats["masked_tokens"] == float(len(TOK.ids(TAIL)))


def test_a_whitespace_table_of_the_wrong_size_is_treated_as_absent():
    """Indexing it by the same ids would read whichever token happened to sit at that
    offset -- a silent, wrong answer where None is a safe one."""
    kept, _ = _eos_kept(PROOF + TAIL + [EOS], ws=WS[:-3])
    assert kept


def test_the_whitespace_table_measures_the_trailing_run_not_the_whole_token():
    assert WS[TOK.ids(["\n"])[0]] == 1
    assert WS[TOK.ids([" "])[0]] == 1
    assert WS[TOK.ids(["x"])[0]] == 0
    # The fused token: 5 bytes, of which the last 2 are whitespace.
    fused = TOK.ids(["```\n\n"])[0]
    assert TABLE[fused] == 5
    assert WS[fused] == 2
    # " proof" is whitespace-LED, not whitespace-trailing; only the end can sit past a
    # boundary, so a leading space must not make a token count as padding.
    assert WS[TOK.ids([" proof"])[0]] == 0
    for special in TOK.all_special_ids:
        assert WS[special] == 0 and TABLE[special] == 0


def test_the_eos_counter_separates_the_rows_it_took_a_stop_token_from():
    rows = [PROOF + [EOS], PROOF + TAIL + [EOS], PROOF[:-1] + ["\n"] + [EOS]]
    responses, response_mask, texts = _rows(rows)
    mask, stats = lean_tail_response_mask(
        responses,
        response_mask,
        [_byte_offset(text) for text in texts],
        TABLE,
        eos_ids=[EOS],
        token_trailing_ws=WS,
    )
    assert stats["rows"] == 3.0
    assert stats["eos_masked_rows"] == 1.0
    assert stats["truncated_rows"] == 1.0
    for row in (0, 2):
        assert int((mask[row].long() * response_mask[row]).sum()) == int(response_mask[row].sum())


def test_a_truncated_rollout_has_no_eos_to_carve_out():
    responses, response_mask, texts = _rows([PROOF + TAIL])
    mask, _ = lean_tail_response_mask(
        responses, response_mask, [_byte_offset(texts[0])], TABLE, eos_ids=[EOS]
    )
    assert not mask[0, int(response_mask[0].sum()) - 1]


# ------------------------------------------------- one token past the closing fence


def test_the_token_after_the_fence_carries_gradient_on_a_derailed_row():
    """The whole point of the +1: SOMETHING must answer "what comes after a closing
    fence", and the boundary token cannot -- it is the fence. Keeping one more token puts
    the first token of the garbage tail under the row's own advantage, and a
    non-terminating row is charged 0.15 and sits below its group mean, so it is pushed
    DOWN. Exactly one token, never two: the rest of the tail was never read by the reward
    and stays unscored."""
    responses, response_mask, texts = _rows([PROOF[:-1] + TAIL])
    mask, stats = lean_tail_response_mask(
        responses, response_mask, [_byte_offset(texts[0])], TABLE, eos_ids=[EOS]
    )
    first_tail = len(TOK.ids(PROOF[:-1]))  # the index right after the closing fence
    assert mask[0, first_tail]
    assert not mask[0, first_tail + 1 :].any()
    kept = TOK.decode(responses[0, : int(mask[0].long().sum())].tolist(), True)
    assert kept == "".join(PROOF[:-1]) + TAIL[0]
    assert stats["truncated_rows"] == 1.0
    assert stats["masked_tokens"] == float(len(TOK.ids(TAIL)) - 1)


def test_the_eos_is_kept_by_the_boundary_not_only_by_the_carve_out():
    """On a clean rollout the token after the fence IS the EOS, so the +1 keeps it even
    when the carve-out cannot fire (an eos id the trainer failed to collect from the
    tokenizer). "Stop here" then gets its gradient from the boundary rule rather than from
    two mechanisms having to agree."""
    responses, response_mask, texts = _rows([PROOF[:-1] + [EOS]])
    mask, stats = lean_tail_response_mask(
        responses, response_mask, [_byte_offset(texts[0])], TABLE, eos_ids=()
    )
    valid_len = int(response_mask[0].sum())
    assert mask[0, valid_len - 1]  # the EOS, with no carve-out available
    assert stats["masked_tokens"] == 0.0
    assert stats["truncated_rows"] == 0.0


def test_a_clean_row_with_a_trailing_newline_is_not_counted_as_truncated():
    """The metric regression the +1 could reintroduce. "```\\n<EOS>" is the ORDINARY clean
    shape: the newline is the token of grace and the EOS behind it is force-kept, so
    nothing is dropped. Counting it would put mask/truncated_row_rate near 1.0 on a
    perfect batch and kill the one metric that answers "how many rollouts rambled"."""
    responses, response_mask, texts = _rows([PROOF + [EOS]])
    mask, stats = lean_tail_response_mask(
        responses,
        response_mask,
        [_byte_offset(texts[0])],
        TABLE,
        eos_ids=[EOS],
        token_trailing_ws=WS,
    )
    assert stats["masked_tokens"] == 0.0
    assert stats["truncated_rows"] == 0.0
    assert stats["eos_masked_rows"] == 0.0
    assert int((mask.long() * response_mask).sum()) == int(response_mask.sum())


def test_the_grace_token_never_reaches_past_the_row():
    """keep + 1 must not walk off the end of a row that stops exactly at its fence, and it
    must never mask a row to nothing."""
    rows = [PROOF[:-1], PROOF[:-1] + [EOS], PROOF, PROOF + TAIL]
    responses, response_mask, texts = _rows(rows)
    mask, stats = lean_tail_response_mask(
        responses,
        response_mask,
        [_byte_offset(text) for text in texts],
        TABLE,
        eos_ids=[EOS],
    )
    kept = (mask.long() * response_mask).sum(dim=1)
    assert int(kept.min()) >= 1
    # Only the row with a real tail loses anything.
    assert stats["truncated_rows"] == 1.0
    assert stats["fallback_rows"] == 0.0
    for row in range(3):
        assert int(kept[row]) == int(response_mask[row].sum())


# ------------------------------------------------------------------------- failing open


def test_an_offset_past_the_row_fails_open():
    responses, response_mask, texts = _rows([PROOF + TAIL])
    total = len(texts[0].encode("utf-8"))
    mask, stats = lean_tail_response_mask(responses, response_mask, [total + 1], TABLE)
    assert mask.all()
    assert stats["fallback_rows"] == 1.0
    assert stats["truncated_rows"] == 0.0


def test_an_id_outside_the_table_fails_open():
    responses, response_mask, texts = _rows([PROOF + TAIL])
    responses[0, 0] = TABLE.shape[0] + 3
    mask, stats = lean_tail_response_mask(
        responses, response_mask, [_byte_offset(texts[0])], TABLE
    )
    assert mask.all()
    assert stats["fallback_rows"] == 1.0


def test_a_byte_count_below_the_char_count_fails_open():
    """UTF-8 is never fewer bytes than characters, so this can only be a wrong table."""
    responses, response_mask, texts = _rows([PROOF + TAIL])
    mask, stats = lean_tail_response_mask(
        responses,
        response_mask,
        [_byte_offset(texts[0])],
        TABLE,
        response_chars=[len(texts[0]) + 50],
    )
    assert mask.all()
    assert stats["fallback_rows"] == 1.0


def test_a_byte_count_above_four_times_the_char_count_fails_open():
    """The symmetric bound, and the one that can eat a proof. UTF-8 is at most 4 bytes per
    character, so total_bytes > 4 * chars is exactly as impossible as total_bytes < chars.
    The two failures are NOT equally harmful: an under-reporting table makes the cumulative
    sum reach end_byte LATE, so the boundary lands late and extra tokens are kept, while an
    OVER-reporting one reaches it EARLY and masks off the end of a valid proof -- silent,
    sign-correct-looking gradient loss on exactly the rollouts that worked."""
    responses, response_mask, texts = _rows([PROOF + TAIL])
    total = len(texts[0].encode("utf-8"))
    mask, stats = lean_tail_response_mask(
        responses,
        response_mask,
        [_byte_offset(texts[0])],
        TABLE,
        response_chars=[total // 4 - 1],
    )
    assert mask.all()
    assert stats["fallback_rows"] == 1.0
    assert stats["truncated_rows"] == 0.0


def test_the_overcount_bound_is_inclusive_so_all_4_byte_text_still_truncates():
    """4 bytes per character is legal UTF-8 (a row of astral-plane characters), not
    evidence of a broken table. A strict `>=` here would disable the cut on precisely the
    rows the byte mapping exists for."""
    responses, response_mask, texts = _rows([PROOF + TAIL])
    total = len(texts[0].encode("utf-8"))
    mask, stats = lean_tail_response_mask(
        responses,
        response_mask,
        [_byte_offset(texts[0])],
        TABLE,
        response_chars=[-(-total // 4)],  # ceil: 4 * chars >= total_bytes, just barely
    )
    assert stats["fallback_rows"] == 0.0
    assert stats["truncated_rows"] == 1.0
    assert not mask.all()


def test_a_real_multibyte_row_is_not_mistaken_for_an_over_reporting_table():
    responses, response_mask, texts = _rows([UNICODE + PROOF + TAIL])
    text = texts[0]
    assert len(text.encode("utf-8")) > len(text)  # genuinely multi-byte
    mask, stats = lean_tail_response_mask(
        responses,
        response_mask,
        [_byte_offset(text)],
        TABLE,
        response_chars=[len(text)],
    )
    assert stats["fallback_rows"] == 0.0
    assert stats["truncated_rows"] == 1.0
    kept = TOK.decode(responses[0, : int(mask[0].long().sum())].tolist(), True)
    assert kept.startswith(text[: lcu.last_closed_lean_block_end(text)])


def test_an_over_reporting_table_cannot_silently_eat_the_end_of_a_proof():
    """The failure the new bound exists for, demonstrated end to end: a table that reports
    5x the real byte lengths reaches end_byte long before the closing fence, so the cut
    lands INSIDE the proof and the fence itself loses its gradient -- with no guard firing
    and no metric moving. response_chars makes the impossibility visible."""
    responses, response_mask, texts = _rows([PROOF])
    inflated = TABLE * 5

    unguarded, _ = lean_tail_response_mask(
        responses, response_mask, [_byte_offset(texts[0])], inflated
    )
    end_char = lcu.last_closed_lean_block_end(texts[0])
    eaten = TOK.decode(responses[0, : int(unguarded[0].long().sum())].tolist(), True)
    # The cut lands INSIDE the proof: what the reward actually read no longer survives,
    # and on a verified rollout those are the tokens that earned the advantage.
    assert not eaten.startswith(texts[0][:end_char])
    assert "```lean4" not in eaten

    guarded, stats = lean_tail_response_mask(
        responses,
        response_mask,
        [_byte_offset(texts[0])],
        inflated,
        response_chars=[len(texts[0])],
    )
    assert guarded.all()
    assert stats["fallback_rows"] == 1.0


def test_an_unparsable_char_count_disables_both_bounds_rather_than_either():
    """response_chars is an object array from the reward manager; a None or a string means
    "no evidence", and evidence is the only thing allowed to stop the cut."""
    responses, response_mask, texts = _rows([PROOF + TAIL])
    mask, stats = lean_tail_response_mask(
        responses,
        response_mask,
        [_byte_offset(texts[0])],
        TABLE,
        response_chars=np.array([None], dtype=object),
    )
    assert stats["fallback_rows"] == 0.0
    assert stats["truncated_rows"] == 1.0
    assert not mask.all()


def test_a_missing_or_unparsable_offset_fails_open():
    responses, response_mask, _ = _rows([PROOF + TAIL, PROOF + TAIL])
    mask, stats = lean_tail_response_mask(
        responses, response_mask, np.array([None, "n/a"], dtype=object), TABLE
    )
    assert mask.all()
    assert stats["no_block_rows"] == 2.0


def test_a_padding_only_row_is_skipped():
    responses, response_mask, _ = _rows([PROOF, []], width=len(TOK.ids(PROOF)))
    mask, stats = lean_tail_response_mask(responses, response_mask, [-1, -1], TABLE)
    assert stats["rows"] == 1.0
    assert mask[1].all()


def test_an_absent_table_truncates_nothing():
    responses, response_mask, texts = _rows([PROOF + TAIL])
    mask, stats = lean_tail_response_mask(
        responses, response_mask, [_byte_offset(texts[0])], None
    )
    assert mask.all()
    assert stats["truncated_rows"] == 0.0


# ---------------------------------------------------------------------- batch behaviour


def test_a_mixed_batch_truncates_only_the_rows_that_closed_a_block():
    rows = [PROOF + TAIL, ["Here", " is", " the", " proof", ":\n"], PROOF + [EOS]]
    responses, response_mask, texts = _rows(rows)
    mask, stats = lean_tail_response_mask(
        responses,
        response_mask,
        [_byte_offset(text) for text in texts],
        TABLE,
        eos_ids=[EOS],
        response_chars=[len(text) for text in texts],
    )
    assert stats["rows"] == 3.0
    assert stats["truncated_rows"] == 1.0
    assert stats["no_block_rows"] == 1.0
    assert stats["fallback_rows"] == 0.0
    assert not mask[0].all()  # a long garbage tail
    assert mask[1].all()  # no closed block: keep everything
    # Row 2 stops right after its fence: its trailing newline is the token of grace and
    # the EOS behind it is force-kept, so NOTHING is dropped -- and it must not be counted
    # as a truncated row either, or the headline metric reads high on a clean batch.
    valid_len = int(response_mask[2].sum())
    assert int((mask[2].long() * response_mask[2]).sum()) == valid_len
    assert mask[2, valid_len - 1]


def test_the_masked_token_rate_matches_the_mask():
    rows = [PROOF + TAIL, PROOF + TAIL + TAIL]
    responses, response_mask, texts = _rows(rows)
    mask, stats = lean_tail_response_mask(
        responses, response_mask, [_byte_offset(text) for text in texts], TABLE
    )
    dropped = int(response_mask.sum()) - int((mask.long() * response_mask).sum())
    assert stats["masked_tokens"] == float(dropped)
    assert stats["response_tokens"] == float(int(response_mask.sum()))
    rate = stats["masked_tokens"] / stats["response_tokens"]
    assert 0.0 < rate < 1.0


# ------------------------------------------------------------------------- composition


def test_truncation_composes_with_the_other_two_maskings():
    """The tail mask must MULTIPLY into ppo_response_mask, never be assigned over it:
    assignment would clobber the generated-<feedback> masking or the valid_reward row
    zeroing depending on which ran first."""
    responses, response_mask, texts = _rows([PROOF + TAIL, PROOF + TAIL])
    tail, _ = lean_tail_response_mask(
        responses, response_mask, [_byte_offset(text) for text in texts], TABLE
    )
    feedback = response_mask.clone()
    feedback[0, 1:3] = 0  # a generated <feedback> span inside the kept prefix
    row_mask = torch.tensor([[1], [0]], dtype=response_mask.dtype)  # row 1 invalid_reward

    forward = feedback * tail.to(feedback.dtype) * row_mask
    reordered = feedback * row_mask * tail.to(feedback.dtype)
    assert torch.equal(forward, reordered)
    assert int(forward[1].sum()) == 0
    assert int(forward[0, 1:3].sum()) == 0
    assert not forward[0, len(TOK.ids(PROOF)) :].any()


def test_the_call_site_multiplies_instead_of_assigning():
    source = (VERL / "verl/trainer/ppo/ray_trainer.py").read_text()
    assert 'batch.batch["ppo_response_mask"] = base_ppo_mask * lean_tail_mask' in source


# -------------------------------------------------------------------- the wired paths


def _advantages(tail_mask=None):
    """One GRPO group through the REAL compute_advantage path."""
    width = 8
    rewards = [1.0] + [0.0] * 7
    token_level_rewards = torch.zeros(len(rewards), width)
    token_level_rewards[:, -1] = torch.tensor(rewards)
    tensors = {
        "token_level_rewards": token_level_rewards,
        "response_mask": torch.ones(len(rewards), width),
    }
    if tail_mask is not None:
        tensors["lean_tail_mask"] = tail_mask
    data = DataProto.from_dict(
        tensors=tensors,
        non_tensors={"uid": np.array(["prompt"] * len(rewards), dtype=object)},
    )
    out = compute_advantage(
        data,
        adv_estimator=AdvantageEstimator.GRPO,
        num_repeat=len(rewards),
        config=AlgoConfig(),
    )
    return out.batch["advantages"]


def test_the_tail_gets_no_advantage_through_compute_advantage():
    """The wiring, not the helper: the previous mask change in this fork passed a
    direct-call test while the config never reached the estimator."""
    baseline = _advantages()
    assert baseline[0, -1] > 0.0
    assert baseline[0, 3] == baseline[0, -1]  # today every token shares the scalar

    tail = torch.ones(8, 8, dtype=torch.bool)
    tail[0, 4:] = False
    truncated = _advantages(tail_mask=tail)
    assert truncated[0, 3] == baseline[0, 3]  # the proof keeps its full advantage
    assert float(truncated[0, 4:].abs().sum()) == 0.0


def test_masking_the_tail_does_not_change_the_row_score():
    """token_level_rewards.sum(-1) is read BEFORE any mask, and the reward scalar sits at
    the LAST valid index -- inside the tail. If anyone starts masking token_level_scores,
    every truncated row silently scores 0."""
    tail = torch.zeros(8, 8, dtype=torch.bool)
    tail[:, 0] = True
    truncated = _advantages(tail_mask=tail)
    baseline = _advantages()
    assert truncated[0, 0] == pytest.approx(float(baseline[0, 0]), abs=1e-6)


def test_the_config_flag_is_declared_everywhere_hydra_looks():
    """A key that exists only in the dataclass raises a struct error and kills the run at
    launch; one that exists only in the yaml is silently unreadable from AlgoConfig."""
    assert AlgoConfig().mask_after_last_lean_block is False
    for name in ("ppo_trainer.yaml", "ppo_megatron_trainer.yaml"):
        text = (VERL / "verl/trainer/config" / name).read_text()
        assert "mask_after_last_lean_block: False" in text
    launcher = (REPO / "src/training/grpo/grpo.sh").read_text()
    assert "MASK_AFTER_LAST_LEAN_BLOCK=${MASK_AFTER_LAST_LEAN_BLOCK:-False}" in launcher
    assert 'algorithm.mask_after_last_lean_block="${MASK_AFTER_LAST_LEAN_BLOCK}"' in launcher


def test_response_length_metrics_stay_blind_to_every_mask():
    """response_length/* and clip_ratio must measure the FULL response. They survive only
    because _compute_response_info recomputes from attention_mask; a "cleanup" that
    switched it to batch.batch['response_mask'] would make the truncation look like the
    model suddenly generating shorter answers."""
    source = (VERL / "verl/trainer/ppo/metric_utils.py").read_text()
    assert 'response_mask = batch.batch["attention_mask"][:, -response_length:]' in source
    assert '"response_mask"]' not in source.split("def _compute_response_info")[1].split("def ")[0]


def test_the_entropy_collapse_detector_still_sees_the_whole_response():
    """actor/entropy at old_log_prob time is how the 0.019 -> 3.5 blow-up was caught. It
    must keep using response_mask, or the diagnostic goes blind to the failure mode."""
    source = (VERL / "verl/trainer/ppo/ray_trainer.py").read_text()
    block = source.split('entropys = old_log_prob.batch["entropys"]')[1][:600]
    assert 'loss_mask=response_masks' in block or 'response_mask' in block
    assert "ppo_response_mask" not in block


# ------------------------------------------------------------------- the trainer method


class _FakeTrainer:
    """Just enough of RayPPOTrainer to run the real methods: they read only self.config,
    self.tokenizer, and the caches they set on themselves. Borrowing the methods rather
    than reimplementing them is the point -- the trainer itself needs Ray and GPUs."""

    _lean_tail_eos_ids = RayPPOTrainer._lean_tail_eos_ids
    _lean_tail_max_trailing_ws = RayPPOTrainer._lean_tail_max_trailing_ws
    _lean_tail_response_mask = RayPPOTrainer._lean_tail_response_mask

    def __init__(self, enabled=True):
        self.config = OmegaConf.create({"algorithm": {"mask_after_last_lean_block": enabled}})
        self.tokenizer = TOK


def _batch(rows):
    responses, response_mask, texts = _rows(rows)
    return (
        DataProto.from_dict(
            tensors={"responses": responses, "response_mask": response_mask},
            non_tensors={
                "lean_last_block_end_byte": np.array(
                    [_byte_offset(text) for text in texts], dtype=object
                ),
                "response_chars": np.array([len(text) for text in texts], dtype=object),
            },
        ),
        response_mask,
    )


def test_the_trainer_method_truncates_and_reports():
    batch, response_mask = _batch([PROOF + TAIL, ["Here", " is", " the", " proof", ":\n"]])
    metrics = {}
    mask = _FakeTrainer()._lean_tail_response_mask(batch, metrics)
    assert mask is not None
    assert not mask[0].all()
    assert mask[1].all()
    dropped = int(response_mask.sum()) - int((mask.long() * response_mask).sum())
    assert metrics["mask/truncated_token_rate"] == pytest.approx(dropped / int(response_mask.sum()))
    assert metrics["mask/masked_tokens"] == float(dropped)
    assert metrics["mask/truncated_rows"] == 1.0
    assert metrics["mask/truncated_row_rate"] == 0.5
    assert metrics["mask/no_closed_block_rows"] == 1.0
    assert metrics["mask/map_fallback_rows"] == 0.0
    assert metrics["mask/eos_masked_rows"] == 0.0  # neither row ends on a stop id


def test_the_trainer_builds_the_whitespace_table_and_drops_a_distant_eos():
    """The wiring for the adjacency rule: the table is built from the trainer's own
    tokenizer, cached, and reported. Reaching the helper with token_trailing_ws=None would
    silently restore the unconditional carve-out and every metric would still look sane."""
    trainer = _FakeTrainer()
    batch, response_mask = _batch([PROOF + TAIL + [EOS], PROOF + [EOS]])
    metrics = {}
    mask = trainer._lean_tail_response_mask(batch, metrics)
    assert mask is not None
    assert trainer._lean_tail_ws_table is not None

    valid_len = int(response_mask[0].sum())
    assert not mask[0, valid_len - 1]  # the rambling row loses its stop token
    assert metrics["mask/eos_masked_rows"] == 1.0
    # ...and the clean row keeps everything, EOS included.
    assert int((mask[1].long() * response_mask[1]).sum()) == int(response_mask[1].sum())


def test_the_trailing_whitespace_allowance_comes_from_the_reward_s_own_knob(monkeypatch):
    """One knob, not two. The trainer is answering the same question the reward's
    termination rule answers -- "did this row end at its proof" -- so it reads the same
    LEAN_MAX_TRAILING_WS. A second Hydra key would let the two drift apart silently."""
    padded = PROOF[:-1] + ["\n", "\n"] + [EOS]

    monkeypatch.setenv("LEAN_MAX_TRAILING_WS", "0")
    strict = {}
    trainer = _FakeTrainer()
    batch, response_mask = _batch([padded])
    mask = trainer._lean_tail_response_mask(batch, strict)
    assert trainer._lean_tail_max_trailing_ws() == 0
    assert not mask[0, int(response_mask[0].sum()) - 1]
    assert strict["mask/eos_masked_rows"] == 1.0

    monkeypatch.setenv("LEAN_MAX_TRAILING_WS", "3")
    relaxed = {}
    mask = _FakeTrainer()._lean_tail_response_mask(batch, relaxed)
    assert mask[0, int(response_mask[0].sum()) - 1]
    assert relaxed["mask/eos_masked_rows"] == 0.0

    # An unusable value falls back to the shipped default rather than to 0, which would
    # start deleting stop tokens off a typo.
    monkeypatch.setenv("LEAN_MAX_TRAILING_WS", "not-a-number")
    assert _FakeTrainer()._lean_tail_max_trailing_ws() == 3
    monkeypatch.delenv("LEAN_MAX_TRAILING_WS")
    assert _FakeTrainer()._lean_tail_max_trailing_ws() == 3


def test_the_metrics_are_emitted_even_when_the_flag_is_off():
    """A metric that disappears when a knob flips is unreadable in a run comparison."""
    batch, _ = _batch([PROOF + TAIL])
    metrics = {}
    assert _FakeTrainer(enabled=False)._lean_tail_response_mask(batch, metrics) is None
    assert metrics["mask/truncated_token_rate"] == 0.0
    assert metrics["mask/masked_tokens"] == 0.0
    assert metrics["mask/truncated_rows"] == 0.0
    assert metrics["mask/map_fallback_rows"] == 0.0
    assert metrics["mask/eos_masked_rows"] == 0.0


def test_a_reward_manager_that_emits_no_offset_is_a_no_op():
    batch, _ = _batch([PROOF + TAIL])
    batch.non_tensor_batch.pop("lean_last_block_end_byte")
    metrics = {}
    assert _FakeTrainer()._lean_tail_response_mask(batch, metrics) is None
    assert metrics["mask/truncated_token_rate"] == 0.0


def test_a_tokenizer_the_table_cannot_model_disables_the_cut_for_the_run():
    class NotByteLevel(ByteBPETokenizer):
        def decode(self, ids, skip_special_tokens=False):
            return super().decode(ids, skip_special_tokens) + "!!"

    trainer = _FakeTrainer()
    trainer.tokenizer = NotByteLevel(PROOF + TAIL + UNICODE + [" ", "x"])
    batch, _ = _batch([PROOF + TAIL])
    metrics = {}
    assert trainer._lean_tail_response_mask(batch, metrics) is None
    assert trainer._lean_tail_byte_table is None
    # And it stays off rather than being re-derived every step.
    assert trainer._lean_tail_response_mask(batch, metrics) is None


# ------------------------------------------------- the truncated-row counter (regression)


def test_a_row_whose_only_tail_is_the_eos_is_not_counted_as_truncated():
    """Every well-formed rollout ends "``` <EOS>", and the EOS carries 0 bytes under
    skip_special_tokens, so it always sorts past the boundary and lands in the truncate
    branch -- where it is immediately carved back in. Counting that row made
    mask/truncated_row_rate read 1.0 on a perfectly clean batch, killing the one metric
    that answers "how many rollouts carried a garbage tail". Reproduced against the real
    Qwen3-8B tokenizer before this guard existed."""
    clean = PROOF[:-1] + [EOS]  # ends exactly at the closing fence, then stops
    responses, response_mask, texts = _rows([clean])
    mask, stats = lean_tail_response_mask(
        responses,
        response_mask,
        [_byte_offset(texts[0])],
        TABLE,
        eos_ids=[EOS],
        token_trailing_ws=WS,
    )
    assert stats["eos_masked_rows"] == 0.0
    assert stats["masked_tokens"] == 0.0
    assert stats["truncated_rows"] == 0.0
    assert int((mask.long() * response_mask).sum()) == int(response_mask.sum())


def test_the_row_counter_moves_only_with_real_tails():
    """The headline signal: it must fall as the tails disappear."""
    rows = [PROOF[:-1] + [EOS], PROOF + TAIL + [EOS], PROOF[:-1] + [EOS]]
    responses, response_mask, texts = _rows(rows)
    _, stats = lean_tail_response_mask(
        responses,
        response_mask,
        [_byte_offset(text) for text in texts],
        TABLE,
        eos_ids=[EOS],
        token_trailing_ws=WS,
    )
    assert stats["rows"] == 3.0
    assert stats["truncated_rows"] == 1.0
    assert stats["truncated_rows"] / stats["rows"] == pytest.approx(1 / 3)


def test_the_trainer_metrics_ignore_the_rows_the_grace_token_saves():
    """The three headline mask metrics, end to end through the trainer method, on a batch
    of two clean rows and one rambling row. Under the +1 the clean rows must contribute
    NOTHING to any of them."""
    rows = [PROOF + [EOS], PROOF[:-1] + [EOS], PROOF + TAIL + [EOS]]
    batch, response_mask = _batch(rows)
    metrics = {}
    mask = _FakeTrainer()._lean_tail_response_mask(batch, metrics)
    assert mask is not None

    dropped = int(response_mask.sum()) - int((mask.long() * response_mask).sum())
    # The tail AND the EOS behind it: on this row the stop token is the last thing in a
    # stretch the reward never read, so the adjacency rule drops it too.
    assert dropped == len(TOK.ids(TAIL)) + 1
    assert metrics["mask/eos_masked_rows"] == 1.0
    assert metrics["mask/truncated_rows"] == 1.0
    assert metrics["mask/truncated_row_rate"] == pytest.approx(1 / 3)
    assert metrics["mask/masked_tokens"] == float(dropped)
    assert metrics["mask/truncated_token_rate"] == pytest.approx(
        dropped / int(response_mask.sum())
    )
    assert metrics["mask/no_closed_block_rows"] == 0.0
    assert metrics["mask/map_fallback_rows"] == 0.0
    # The clean rows are untouched, EOS included.
    for row in (0, 1):
        assert int((mask[row].long() * response_mask[row]).sum()) == int(response_mask[row].sum())


# ------------------------------------------------ the validator is per-row, not per-run


class _FffdTokenizer(ByteBPETokenizer):
    """A generation cut at max_response_length ends mid-character, and decode then emits a
    3-byte U+FFFD where the table counted the 1 raw byte."""

    def decode(self, ids, skip_special_tokens=False):
        return super().decode(ids, skip_special_tokens) + "�"


def test_a_partial_character_row_is_skipped_not_treated_as_a_wrong_table():
    responses, response_mask, _ = _rows([PROOF + TAIL + [EOS]])
    lengths = response_mask.sum(dim=1).numpy()
    verdict = token_byte_lengths_agree_with_decode(
        _FffdTokenizer(PROOF + TAIL + UNICODE + [" ", "x"]), TABLE, responses.numpy(), lengths
    )
    # None means "no evidence, ask again", NOT "disable the feature for the whole run".
    assert verdict is None


def test_an_id_outside_the_table_is_skipped_not_treated_as_a_wrong_table():
    """The table is sized from the tokenizer vocab (151669 on Qwen3) while the model
    config's vocab_size is larger (151936), so 267 ids are samplable and out of range."""
    responses, response_mask, _ = _rows([PROOF + TAIL])
    responses = responses.clone()
    responses[0, 0] = TABLE.shape[0] + 5
    lengths = response_mask.sum(dim=1).numpy()
    assert token_byte_lengths_agree_with_decode(TOK, TABLE, responses.numpy(), lengths) is None


def test_one_unusable_row_does_not_hide_the_checkable_rows_behind_it():
    responses, response_mask, _ = _rows([PROOF + TAIL, PROOF + TAIL])
    responses = responses.clone()
    responses[0, 0] = TABLE.shape[0] + 5  # first row unusable, second row fine
    lengths = response_mask.sum(dim=1).numpy()
    assert token_byte_lengths_agree_with_decode(TOK, TABLE, responses.numpy(), lengths) is True


def test_a_wrong_table_is_still_a_hard_no():
    """The protection that matters must survive the row tolerance: a table that is wrong
    cuts at the wrong token and silently starves proof tokens on a verified rollout."""
    responses, response_mask, _ = _rows([PROOF + TAIL])
    lengths = response_mask.sum(dim=1).numpy()
    wrong = TABLE.copy()
    wrong[TOK.ids([" proof"])[0]] += 1
    assert token_byte_lengths_agree_with_decode(TOK, wrong, responses.numpy(), lengths) is False


def test_an_inconclusive_batch_retries_instead_of_disabling_the_run():
    trainer = _FakeTrainer()
    trainer.tokenizer = _FffdTokenizer(PROOF + TAIL + UNICODE + FUSED + [" ", "x"])
    batch, _ = _batch([PROOF + TAIL])
    metrics = {}
    assert trainer._lean_tail_response_mask(batch, metrics) is None
    # Still armed: one unlucky batch (a resume-from-collapse is exactly that) must not
    # cost the whole run, and a disabled run is otherwise invisible.
    assert trainer._lean_tail_byte_table is not None
    assert not getattr(trainer, "_lean_tail_byte_table_validated", False)
    assert metrics["mask/enabled"] == 0.0

    for _ in range(_LEAN_TAIL_VALIDATION_ATTEMPTS):
        trainer._lean_tail_response_mask(batch, metrics)
    # ... but it does give up eventually rather than re-decoding every step forever.
    assert trainer._lean_tail_byte_table is None
    assert getattr(trainer, "_lean_tail_byte_table_validated", False)


def test_mask_enabled_says_whether_the_cut_actually_ran():
    batch, _ = _batch([PROOF + TAIL])
    live = {}
    assert _FakeTrainer()._lean_tail_response_mask(batch, live) is not None
    assert live["mask/enabled"] == 1.0

    off = {}
    assert _FakeTrainer(enabled=False)._lean_tail_response_mask(batch, off) is None
    assert off["mask/enabled"] == 0.0


# ------------------------------------------------------------ the shaping is observable


class _DiagnosticsTrainer:
    _lean_reward_diagnostics = RayPPOTrainer._lean_reward_diagnostics


def test_the_shaping_terms_reach_wandb():
    """lean/reward_mean silently changed meaning to the PENALIZED score. Without
    lean/base_reward_mean beside it, a shaping-driven level shift and a real capability
    change are indistinguishable -- and there is one run in which to tell them apart."""
    rows = 4
    reward_tensor = torch.zeros(rows, 3)
    reward_tensor[:, -1] = torch.tensor([1.0, 0.95, 0.9, -0.15])
    info = {
        "lean_score": [1.0, 0.95, 0.90, -0.15],
        "lean_base_score": [1.0, 1.0, 1.0, -0.10],
        "lean_penalty_total": [0.0, 0.05, 0.10, 0.05],
        "lean_no_termination_penalty": [0.0, 0.05, 0.0, 0.05],
        "lean_excess_blocks_penalty": [0.0, 0.0, 0.10, 0.0],
        "lean_terminated": [True, False, True, False],
        "ends_with_eval_stop": [True, True, True, False],
    }
    metrics = _DiagnosticsTrainer()._lean_reward_diagnostics(reward_tensor, info)
    assert metrics["lean/reward_mean"] == pytest.approx(0.675)
    assert metrics["lean/base_reward_mean"] == pytest.approx(0.725)
    # The gap between the two IS the shaping. It must be readable without a rerun.
    assert metrics["lean/penalty_total_mean"] == pytest.approx(0.05)
    assert metrics["lean/penalized_rate"] == pytest.approx(0.75)
    assert metrics["lean/non_termination_rate"] == pytest.approx(0.5)
    assert metrics["lean/terminated_rate"] == pytest.approx(0.5)
    assert metrics["lean/excess_block_rate"] == pytest.approx(0.25)
    assert metrics["lean/no_termination_penalty_mean"] == pytest.approx(0.025)
    assert metrics["lean/excess_block_penalty_mean"] == pytest.approx(0.025)
    # The text proxy is kept precisely so its divergence from the token-level trigger is
    # visible: here 75% vs 50%.
    assert metrics["lean/ends_with_eval_stop_rate"] == pytest.approx(0.75)


def test_the_give_up_charge_has_its_own_rate_series():
    """grpo.sh tells the operator to watch lean/give_up_rate, and for a while nothing
    emitted it -- the charge reached non_tensor_batch like every other reward key, but
    _lean_reward_diagnostics enumerates lean/* keys explicitly and this one was not in the
    list, so it was visible only as its contribution to lean/penalty_total_mean.

    It cannot be left folded in there. At the measured 16.4% incidence it is
    0.164 * 0.05 = 0.0082 of mean reward, smaller than the non-termination term sharing
    that series, so nothing separated "firing as designed" from "never fires". And it
    matters more after (D) than before: inside all-fail groups -- 44.1% of groups -- the
    excess ramp is refunded, which leaves this charge as the only per-row shaping term
    still separating rows there. It is the single term the (D)+(G) pair is betting on."""
    rows = 4
    reward_tensor = torch.zeros(rows, 3)
    reward_tensor[:, -1] = torch.tensor([1.0, -0.05, 0.0, -0.05])
    info = {
        "lean_score": [1.0, -0.05, 0.0, -0.05],
        "lean_base_score": [1.0, 0.0, 0.0, 0.0],
        "lean_penalty_total": [0.0, 0.05, 0.0, 0.05],
        "lean_no_termination_penalty": [0.0, 0.0, 0.0, 0.05],
        "lean_excess_blocks_penalty": [0.0, 0.0, 0.0, 0.0],
        "lean_give_up_penalty": [0.0, 0.05, 0.0, 0.0],
        "lean_terminated": [True, True, True, False],
    }
    metrics = _DiagnosticsTrainer()._lean_reward_diagnostics(reward_tensor, info)
    assert metrics["lean/give_up_rate"] == pytest.approx(0.25)
    assert metrics["lean/give_up_penalty_mean"] == pytest.approx(0.0125)
    # Separable from the term it used to be indistinguishable from: same
    # penalty_total_mean, different rows.
    assert metrics["lean/non_termination_rate"] == pytest.approx(0.25)
    assert metrics["lean/penalty_total_mean"] == pytest.approx(0.025)


def test_the_three_termination_signals_are_separately_readable():
    """(B) made lean_terminated the STRICT flag (stop id AND at most LEAN_MAX_TRAILING_WS
    whitespace characters after the last closed block), so a fall in
    lean/terminated_rate no longer says WHICH half broke. lean/stopped_on_eos_rate is condition 1 alone, and the gap between them is the
    population the strict trigger newly charges: rollouts that stopped, but not at their
    proof. ends_with_eval_stop stays the loosest signal and a pure drift metric."""
    reward_tensor = torch.zeros(4, 3)
    reward_tensor[:, -1] = torch.tensor([1.0, 0.95, 0.95, -0.15])
    info = {
        "lean_status": ["verified", "verified", "failed", "no_lean_code"],
        "lean_terminated": [True, False, False, False],
        "lean_terminated_strict": [True, False, False, False],
        "lean_stopped_on_eos": [True, True, False, False],
        "ends_with_eval_stop": [True, True, True, False],
    }
    metrics = _DiagnosticsTrainer()._lean_reward_diagnostics(reward_tensor, info)
    assert metrics["lean/terminated_rate"] == pytest.approx(0.25)
    assert metrics["lean/non_termination_rate"] == pytest.approx(0.75)
    assert metrics["lean/stopped_on_eos_rate"] == pytest.approx(0.5)
    # Row 1: it stopped on a stop id, just not at its proof.
    assert metrics["lean/stopped_not_at_block_rate"] == pytest.approx(0.25)
    # Row 1 again, and this is the exposure the mask's +1 accepts: verified (so a positive
    # advantage) and not terminated (so the kept token is garbage, not an EOS). Measured
    # at 0.1% of truncated rollouts when the rule landed; logged so growth is visible.
    assert metrics["lean/verified_not_terminated_rate"] == pytest.approx(0.25)
    assert metrics["lean/ends_with_eval_stop_rate"] == pytest.approx(0.75)


def test_the_shaping_metrics_are_absent_rather_than_wrong_without_the_keys():
    reward_tensor = torch.zeros(2, 2)
    metrics = _DiagnosticsTrainer()._lean_reward_diagnostics(
        reward_tensor, {"lean_status": ["verified", "verified"]}
    )
    assert "lean/base_reward_mean" not in metrics
    # Including the ones added with the strict trigger: a 0.0 here would read as "nothing
    # rambled" on a reward manager that never emitted the flag.
    assert "lean/stopped_on_eos_rate" not in metrics
    assert "lean/stopped_not_at_block_rate" not in metrics
    assert "lean/verified_not_terminated_rate" not in metrics
    # lean/valid_proof_rate is gone -- it was byte-identical to lean/status_rate/verified,
    # which is now pinned present so it can carry the series on its own.
    assert "lean/valid_proof_rate" not in metrics
    assert metrics["lean/status_rate/verified"] == 1.0


# --------------------------------------------------------------- the collapse detectors


def test_the_kl_collapse_detector_keeps_a_whole_response_view():
    """The 5.7e-03 -> 1.4e-01 drift lived in the TAIL, outside ppo_response_mask. The KL
    brake no longer just WATCHES the whole response, it aggregates over it: the loss KL
    uses the full response_mask, so the tail is anchored to the reference policy instead of
    being left with neither a gradient nor a brake.

    This test pins the metric KEY SET, since renaming a key silently breaks the dashboards
    without failing any behavioural test."""
    source = (VERL / "verl/workers/actor/dp_actor.py").read_text()
    # The keys are per-update appends; the KEY SET is what dashboards depend on, so pin
    # the emission site. The full_response key was a literal copy of actor/kl_loss (two
    # names, one number). Pin its ABSENCE so it cannot quietly return as a second series.
    assert "actor/kl_loss_full_response" not in source
    assert '"actor/kl_loss_ppo_mask"] = (' in source
    block = source.split("kld = kl_penalty(")[1].split("feedback_cfg =")[0]
    code = "\n".join(line for line in block.splitlines() if not line.strip().startswith("#"))
    in_loss, diagnostic = code.split("with torch.no_grad():")

    # The brake: the FULL mask inside the graph. ppo_response_mask appears in-loss in
    # exactly ONE role -- a per-ROW gate that drops rows carrying no policy gradient at all
    # (the auxiliary CE rows, whose ref_log_prob is a zero placeholder rather than the
    # reference policy). It must never come back as the per-TOKEN aggregation mask, which
    # is what would re-narrow the brake and undo this change.
    assert "kl_loss_mask = response_mask.to(bool) & kl_row" in in_loss
    assert "kl_row = ppo_response_mask.any(dim=-1, keepdim=True)" in in_loss
    assert "kl_loss = agg_loss(loss_mat=kld, loss_mask=kl_loss_mask" in in_loss
    # the ONLY in-loss mention of the narrowed mask is that row gate
    assert in_loss.count("ppo_response_mask") == 1
    assert "loss_mask=ppo_response_mask" not in in_loss
    # The loss block ACCUMULATES the update-wide numerator that the
    # per-update actor/kl_loss mean is emitted from post-loop.
    assert "kl_sum_local += kl_loss.detach().item() * float(kl_rows_micro)" in in_loss
    # The narrowed KL survives, but only as a diagnostic outside the graph.
    assert "loss_mask=ppo_response_mask," in diagnostic
    assert "kl_ppo_mask_sum_local += ppo_mask_kl.detach().item()" in diagnostic


def test_the_in_loss_entropy_metric_keeps_a_whole_response_view():
    """calculate_entropy=True -- the natural thing to switch on while watching for a
    collapse -- makes dp_actor's actor/entropy override the whole-response one computed at
    old_log_prob time, and dp_actor's is over ppo_response_mask."""
    source = (VERL / "verl/workers/actor/dp_actor.py").read_text()
    block = source.split('micro_batch_metrics["actor/entropy"]')[1][:800]
    assert 'micro_batch_metrics["actor/entropy_full_response"]' in block
    assert "loss_mask=response_mask," in block
