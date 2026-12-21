"""CPU acceptance contract for the construction-reward revision (Equation 1 of the world-model paper).

Only the verifier's final verdict is stubbed. Source classification, response parsing,
termination, score composition, diagnostics and GRPO normalization use production code.
The dump tests replay saved strings/verdicts; they never launch Lean or a model.
"""

import asyncio
import itertools
import json

import pytest

pytest.importorskip("torch")
pytest.importorskip("verl")
pytest.importorskip("lean_interact")

from test_lean_reward_shaping import _data, _fake_tokenizer, _make_manager  # noqa: E402
from training.grpo.lean_reward import LeanRewardManager, RewardResult  # noqa: E402


CONFIG = {
    "LEAN_CONSTRUCTION_PENALTY": "0.2",
    "LEAN_GIVE_UP_EXEMPT_ONLY_IF_NOT_EOS": "true",
    "LEAN_GIVE_UP_PENALTY": "0.05",
    "LEAN_NO_TERMINATION_PENALTY": "0.15",
    "LEAN_EXCESS_BLOCKS_PENALTY": "0.02",
    "LEAN_EXCESS_BLOCKS_PENALTY_CAP": "0.4",
    "LEAN_MAX_CLOSED_BLOCKS": "4",
    "LEAN_MAX_TRAILING_WS": "3",
    "LEAN_NO_CODE_PENALTY": "0.1",
}
QUESTION = "```lean4\ntheorem target : True := by sorry\n```"


def block(body="exact True.intro", declaration="theorem target : True"):
    return f"```lean4\n{declaration} := by\n  {body}\n```"


FIRST = block()
SECOND = block("constructor")
BAD = block("trivial", "theorem target : False")
PARTIAL = "\n```lean4\ntheorem target : True := by\n  exact"
WRONG_PARTIAL = "\n```lean4\ntheorem target : False := by\n  exact"
BARE_OPENER = "\n```lean4\n"


@pytest.fixture(autouse=True)
def release_reward_executor():
    yield
    executor = LeanRewardManager._executor
    if executor is not None:
        executor.shutdown(wait=True, cancel_futures=True)
    LeanRewardManager._executor = None
    LeanRewardManager._executor_workers = None
    LeanRewardManager._dump_count = 0


def run_reward(
    text,
    *,
    status="invalid_proof",
    stopped_on_eos=True,
    question=QUESTION,
    base_score=None,
    valid=True,
    config=None,
):
    """Exercise run_single without tokenizing or compiling a saved response."""
    if base_score is None:
        base_score = {"verified": 1.0, "no_lean_code": -0.1, "lean_timeout": -0.02}.get(
            status, 0.0
        )
    env = dict(CONFIG)
    env.update(config or {})
    manager = _make_manager(env, tokenizer=_fake_tokenizer(text))
    manager.loop = asyncio.new_event_loop()
    manager._verify = lambda response_str, uid, question: RewardResult(
        score=base_score, valid_reward=valid, status=status
    )
    data = _data(
        valid_len=32 if stopped_on_eos else 64,
        response_length=64,
        last_id=7 if stopped_on_eos else 3,
        question=question,
    )
    try:
        return manager.loop.run_until_complete(manager.run_single(data))
    finally:
        manager.loop.run_until_complete(manager.loop.shutdown_default_executor())
        manager.loop.close()


# The 16-row acceptance table of the construction reward, with the EOS-gated exemption
# applied to its unfinished-opener laundering row. The ordinary unfinished-retry row is a
# genuine budget stop, as required by the new exemption.
CASES = [
    pytest.param(FIRST, "verified", True, 0, 0, 0, 1.0, id="verified_single"),
    pytest.param(BAD + "\n" + FIRST + "\n" + FIRST, "verified", True, 0, 0, 0, 1.0,
                 id="verified_malformed_and_repeated_intermediates"),
    pytest.param(FIRST, "invalid_proof", True, 0, .05, 0, -.05, id="single_failed"),
    pytest.param(FIRST + "\n" + SECOND, "invalid_proof", True, 0, 0, 0, 0,
                 id="distinct_failed_retry"),
    pytest.param(FIRST + PARTIAL, "invalid_proof", False, 0, 0, .15, -.15,
                 id="honest_retry_budget_truncation"),
    pytest.param(FIRST + WRONG_PARTIAL, "invalid_proof", False, .2, 0, .15, -.35,
                 id="altered_declaration_in_partial_retry"),
    pytest.param(BAD, "wrong_declaration", True, .2, 0, 0, -.2, id="malformed_first"),
    pytest.param(BAD + "\n" + BAD, "wrong_declaration", True, .2, 0, 0, -.2,
                 id="malformed_first_duplicated"),
    pytest.param(FIRST + "\n" + FIRST, "invalid_proof", True, .2, 0, 0, -.2,
                 id="exact_repeat"),
    pytest.param(BAD + "\nI will keep trying." + BARE_OPENER, "wrong_declaration", True,
                 .2, 0, .15, -.35, id="malformed_plus_unclosed_tail"),
    pytest.param(PARTIAL, "no_lean_code", False, .2, 0, .15, -.35,
                 id="no_closed_candidate"),
    pytest.param("```lean4\n-- only a comment\n```", "no_lean_code", True,
                 .2, 0, 0, -.2, id="comments_only"),
    pytest.param("```lean4\n \n```", "no_lean_code", True, .2, 0, .15, -.35,
                 id="empty_closed_candidate"),
    pytest.param(FIRST + "\nI will keep trying.", "invalid_proof", True, 0, .05, .15,
                 -.2, id="failed_single_plus_prose"),
    pytest.param(FIRST + "\nI will keep trying." + BARE_OPENER, "invalid_proof", True,
                 0, .05, .15, -.2, id="eos_dangling_opener_no_longer_launders_giveup"),
    pytest.param("\n".join([FIRST] * 24) + "\nUnfinished explanation", "verified", True,
                 0, 0, .15, .45, id="verified_floor"),
]


@pytest.mark.parametrize("text,status,eos,construction,giveup,nonterm,score", CASES)
def test_report_acceptance_table(text, status, eos, construction, giveup, nonterm, score):
    result = run_reward(text, status=status, stopped_on_eos=eos)
    info = result["reward_extra_info"]
    assert result["reward_score"] == pytest.approx(score)
    assert info["lean_construction_penalty"] == pytest.approx(construction)
    assert info["lean_give_up_penalty"] == pytest.approx(giveup)
    assert info["lean_no_termination_penalty"] == pytest.approx(nonterm)
    assert info["lean_score"] == pytest.approx(result["reward_score"])
    assert info["lean_base_score"] - info["lean_penalty_total"] == pytest.approx(score)


@pytest.mark.parametrize("suffix", [PARTIAL, BARE_OPENER])
def test_retry_exemption_uses_engine_stop_reason_in_both_directions(suffix):
    text = FIRST + "\nI will keep trying." + suffix
    budget = run_reward(text, stopped_on_eos=False)
    chosen_stop = run_reward(text, stopped_on_eos=True)
    assert budget["reward_score"] == pytest.approx(-.15)
    assert chosen_stop["reward_score"] == pytest.approx(-.20)
    for result in (budget, chosen_stop):
        info = result["reward_extra_info"]
        assert info["lean_closed_blocks"] == 1
        assert info["lean_trailing_unclosed_block"]
        assert not info["lean_terminated"]
        assert info["lean_construction_penalty"] == 0
    assert budget["reward_extra_info"]["lean_give_up_penalty"] == 0
    assert chosen_stop["reward_extra_info"]["lean_give_up_penalty"] == pytest.approx(.05)


def test_appending_an_eos_opener_cannot_launder_an_existing_prose_tail():
    text = FIRST + "\nThe proof failed."
    before = run_reward(text)
    after = run_reward(text + BARE_OPENER)
    assert before["reward_score"] == pytest.approx(-.20)
    assert after["reward_score"] == pytest.approx(before["reward_score"])


@pytest.mark.parametrize("tail", ["", "\nProse tail"])
def test_duplicating_malformed_candidate_cannot_remove_a_stacked_giveup_charge(tail):
    single = run_reward(BAD + tail, status="wrong_declaration")
    duplicate = run_reward(BAD + "\n" + BAD + tail, status="wrong_declaration")
    assert single["reward_score"] == pytest.approx(duplicate["reward_score"])
    assert single["reward_extra_info"]["lean_give_up_penalty"] == 0
    assert duplicate["reward_extra_info"]["lean_give_up_penalty"] == 0


def test_no_code_replaces_old_base_charge_instead_of_stacking():
    result = run_reward("```lean4\n", status="no_lean_code", stopped_on_eos=False)
    info = result["reward_extra_info"]
    assert result["reward_score"] == pytest.approx(-.35)
    assert info["lean_base_score"] == 0
    assert info["lean_original_base_score"] == pytest.approx(-.1)
    assert info["lean_penalty_total"] == pytest.approx(.35)


def test_verified_intermediate_violations_remain_visible_without_charging_them():
    text = BAD + "\n" + FIRST + "\n" + FIRST
    verified = run_reward(text, status="verified")
    failed = run_reward(text)
    verified_info = verified["reward_extra_info"]
    failed_info = failed["reward_extra_info"]
    assert verified_info["lean_construction_detected"] == 1
    assert verified_info["lean_duplicate_detected"] == 1
    assert verified_info["lean_malformed_intermediate_count"] >= 1
    assert verified_info["lean_construction_penalty"] == 0
    assert verified_info["lean_give_up_penalty"] == 0
    assert verified["reward_score"] == 1
    assert failed_info["lean_construction_penalty"] == pytest.approx(.2)
    assert json.loads(verified_info["lean_construction_details"])
    # verl batches arrays using row0's keys; verified/failed cannot differ in schema.
    assert verified_info.keys() == failed_info.keys()


def test_policy_timeout_and_infrastructure_invalid_verdicts_retain_their_contract():
    timeout = run_reward(FIRST, status="lean_timeout")
    assert timeout["reward_score"] == pytest.approx(-.07)
    invalid = run_reward(BAD, status="lean_infra_failed", valid=False)
    info = invalid["reward_extra_info"]
    assert not info["lean_valid_reward"]
    assert info["lean_penalty_total"] == 0
    assert info["lean_construction_penalty"] == 0


def test_verified_floor_across_construction_termination_and_effort_combinations():
    """Exhaust the categorical charges and both sides of the excess cap."""
    verified_scores = []
    for count, malformed, tail in itertools.product(
        (1, 4, 5, 24, 30), (False, True), ("", "\nExtra prose", PARTIAL)
    ):
        pieces = [FIRST] * count
        if malformed:
            # The verified verdict intentionally belongs to the selected LAST closed
            # candidate. A bad earlier candidate must still be diagnosed, never charged.
            pieces.insert(0, BAD)
        result = run_reward("\n".join(pieces) + tail, status="verified")
        info = result["reward_extra_info"]
        assert info["lean_construction_penalty"] == 0
        assert info["lean_give_up_penalty"] == 0
        expected = 1 - info["lean_no_termination_penalty"] - info["lean_excess_blocks_penalty"]
        assert result["reward_score"] == pytest.approx(expected)
        assert result["reward_score"] >= .45 - 1e-9
        verified_scores.append(result["reward_score"])
    best_failure = run_reward(FIRST + "\n" + SECOND)["reward_score"]
    assert best_failure == 0
    assert min(verified_scores) == pytest.approx(.45)
    assert min(verified_scores) > best_failure


def test_legacy_configuration_retains_old_no_code_and_retry_behavior():
    disabled = {"LEAN_CONSTRUCTION_PENALTY": "0", "LEAN_GIVE_UP_EXEMPT_ONLY_IF_NOT_EOS": "false"}
    no_code = run_reward("```lean4\n", status="no_lean_code", config=disabled)
    dangling = run_reward(FIRST + BARE_OPENER, config=disabled)
    assert no_code["reward_score"] == pytest.approx(-.25)
    assert dangling["reward_score"] == pytest.approx(-.15)


@pytest.mark.parametrize("coefficient", ["nan", "inf", "-inf", "-0.01", "0.01"])
def test_invalid_or_smaller_than_giveup_construction_coefficient_is_rejected(coefficient):
    config = {**CONFIG, "LEAN_CONSTRUCTION_PENALTY": coefficient}
    with pytest.raises(ValueError, match="LEAN_CONSTRUCTION_PENALTY"):
        _make_manager(config)


@pytest.mark.parametrize("text,status", [(PARTIAL, "no_lean_code"), (BAD + "\n" + FIRST, "verified")])
def test_debug_dump_components_and_new_diagnostics_match_returned_reward(tmp_path, text, status):
    result = run_reward(
        text, status=status,
        config={"LEAN_REWARD_DUMP_DIR": str(tmp_path), "LEAN_REWARD_DUMP_MAX": "1"},
    )
    files = list(tmp_path.glob("reward_samples_*.jsonl"))
    assert len(files) == 1
    rows = files[0].read_text().splitlines()
    assert len(rows) == 1
    dumped = json.loads(rows[0])
    info = result["reward_extra_info"]
    for key in (
        "lean_score", "lean_base_score", "lean_original_base_score",
        "lean_construction_penalty", "lean_give_up_penalty",
        "lean_no_termination_penalty", "lean_excess_blocks_penalty",
        "lean_construction_detected", "lean_duplicate_detected",
        "lean_construction_uncertain", "lean_malformed_intermediate_count",
        "lean_construction_details", "lean_give_up_exempt_only_if_not_eos",
    ):
        assert dumped[key] == info[key], key
    charged = sum(dumped[key] for key in (
        "lean_construction_penalty", "lean_give_up_penalty",
        "lean_no_termination_penalty", "lean_excess_blocks_penalty",
    ))
    assert dumped["lean_base_score"] - charged == pytest.approx(dumped["lean_score"])
    assert charged == pytest.approx(info["lean_penalty_total"])
