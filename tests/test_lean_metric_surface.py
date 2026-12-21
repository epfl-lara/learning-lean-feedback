"""What the trainer is allowed to log, and what it must never stop logging.

The last full run emitted 268 distinct step keys over 226 steps. 28 of them were 0.0 on
every single step, 13 were constant, and 28 groups were byte-identical series -- so the
dashboard was mostly the same handful of numbers wearing different names, and the one
family that would have answered the question the run was asked (does the model's predicted
Lean feedback match what Lean actually said, ON THE TRAINING DISTRIBUTION) was not there at
all. It was computed on every rollout and aggregated only into val-aux/, which lands every
50 steps and against the validation set.

Every deletion pinned below was re-derived from that run's worker log before it was made;
the numbers quoted in the docstrings are measured, not assumed. The rule these tests
enforce is not "fewer keys" -- it is that nothing a reader could have learned from the old
surface is unlearnable from the new one:

  * a duplicate is removed only if its SURVIVOR is present on every step it could have
    fired, which is why two lean/status_rate/* keys are now pinned to 0.0 rather than left
    absent;
  * a counter's per-rollout MEAN is dropped only while it provably equals the per-rollout
    RATE, and comes back on any step where a rollout fires twice;
  * the dead infrastructure counters are gated, not deleted -- one always-present gauge,
    and the full detail the instant it moves.
"""

import importlib.util
import json
import os
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("verl")

import verl  # noqa: E402
from verl.trainer.ppo.ray_trainer import RayPPOTrainer  # noqa: E402
import pathlib
import re

# The veRL fork under test: the checkout that is imported.
VERL = Path(verl.__file__).resolve().parents[1]
REPO = Path(__file__).resolve().parents[1]

_spec = importlib.util.spec_from_file_location(
    "fq_for_metric_surface", REPO / "src" / "training" / "grpo" / "lean_feedback_quality.py"
)
fq = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(fq)


class _Diagnostics:
    """_lean_reward_diagnostics needs nothing off self, so it runs without a trainer."""

    _lean_reward_diagnostics = RayPPOTrainer._lean_reward_diagnostics


def _metrics(extra, rows=None):
    rows = rows if rows is not None else len(next(iter(extra.values())))
    return _Diagnostics()._lean_reward_diagnostics(torch.zeros(rows, 2), extra)


# ------------------------------------------------------ (1) the event triples collapse


def test_each_event_counter_logs_one_rate_not_three_names_for_it():
    """lean/X_events, lean/X_per_rollout and lean/X_rollout_rate were three views of one
    number. events == per_rollout * rollout_count, and per_rollout == rollout_rate exactly
    while no rollout fires the counter twice -- which, measured over 226 steps, is true of
    five of the seven counters on every step. Three panels, one fact."""
    extra = {
        "lean_timeouts": [0, 1, 0, 0],
        "lean_feedback_fallback_timeouts": [0, 0, 0, 0],
        "lean_setup_timeouts": [0, 0, 0, 0],
        "lean_replay_timeouts": [0, 0, 0, 0],
        "lean_replay_failures": [0, 0, 0, 0],
        "lean_retries": [0, 0, 0, 0],
        "lean_command_attempts": [1, 1, 1, 1],
    }
    metrics = _metrics(extra)

    assert metrics["lean/timeout_rate"] == pytest.approx(0.25)
    for stem in ("timeout", "feedback_fallback_timeout", "retry", "command_attempt"):
        assert f"lean/{stem}_rate" in metrics
        assert f"lean/{stem}_events" not in metrics
        assert f"lean/{stem}_rollout_rate" not in metrics
    # The five that never multi-fire lose the mean; see the next two tests for the two
    # that keep it.
    for stem in ("timeout", "feedback_fallback_timeout"):
        assert f"lean/{stem}_per_rollout" not in metrics


def test_retry_keeps_its_per_rollout_mean_because_one_rollout_can_retry_twice():
    """The exception, and it is load-bearing: on step 64 of the last run
    lean/retry_events was 2.0 while lean/retry_rollout_rate was 1/256 -- one rollout
    retried twice. The rate counts AFFECTED ROLLOUTS, so on that step it under-reports the
    work done by half, and a rate alone could never show a rollout thrashing."""
    one_rollout_retried_twice = _metrics({"lean_retries": [2, 0, 0, 0]})

    assert one_rollout_retried_twice["lean/retry_rate"] == pytest.approx(0.25)
    assert one_rollout_retried_twice["lean/retry_per_rollout"] == pytest.approx(0.5)
    # The two series say different things here, which is the whole reason both survive.
    assert (
        one_rollout_retried_twice["lean/retry_rate"]
        != one_rollout_retried_twice["lean/retry_per_rollout"]
    )
    # And it is kept unconditionally, not only on the steps it diverges, so the series has
    # no gaps to read across.
    assert "lean/retry_per_rollout" in _metrics({"lean_retries": [0, 0, 0, 0]})


def test_command_attempts_keep_their_mean_for_the_same_reason():
    """Measured 1.10-1.26 attempts per rollout, i.e. lean/command_attempt_per_rollout and
    lean/command_attempt_rollout_rate differed on 226 of 226 steps. Collapsing this one to
    a rate alone would have thrown away the retry-amplification factor on the Lean
    executor -- the number the executor is sized against."""
    metrics = _metrics({"lean_command_attempts": [1, 2, 1, 1]})

    assert metrics["lean/command_attempt_rate"] == pytest.approx(1.0)
    assert metrics["lean/command_attempt_per_rollout"] == pytest.approx(1.25)


def test_a_counter_that_starts_multi_firing_gets_its_mean_back_on_that_step():
    """The five collapsed counters are collapsed because of what the DATA does, not
    because of what they are. If a rollout ever times out twice the rate stops being the
    whole story, and the mean reappears on exactly that step rather than being lost until
    someone edits the trainer."""
    quiet = _metrics({"lean_timeouts": [1, 0, 1, 0]})
    assert "lean/timeout_per_rollout" not in quiet
    assert quiet["lean/timeout_rate"] == pytest.approx(0.5)

    thrashing = _metrics({"lean_timeouts": [3, 0, 1, 0]})
    assert thrashing["lean/timeout_rate"] == pytest.approx(0.5)
    assert thrashing["lean/timeout_per_rollout"] == pytest.approx(1.0)


# ------------------------------------------- (2) the dead infra counters roll up to one


def _healthy_infra():
    return {
        "lean_replay_failures": [0, 0, 0, 0],
        "lean_replay_timeouts": [0, 0, 0, 0],
        "lean_setup_timeouts": [0, 0, 0, 0],
        "lean_warmup_attempts_total": [0, 0, 0, 0],
        "lean_warmup_failures_total": [0, 0, 0, 0],
        "lean_restart_warmups_total": [0, 0, 0, 0],
        "lean_restart_warmup_failures_total": [0, 0, 0, 0],
    }


INFRA_DETAIL_KEYS = (
    "lean/replay_failure_rate",
    "lean/replay_failure_events",
    "lean/replay_timeout_rate",
    "lean/replay_timeout_events",
    "lean/setup_timeout_rate",
    "lean/setup_timeout_events",
    "lean/warmup_attempts_total",
    "lean/warmup_failures_total",
    "lean/restart_warmups_total",
    "lean/restart_warmup_failures_total",
)


def test_a_healthy_step_logs_one_infra_number_instead_of_thirteen():
    """Thirteen keys -- three counters times three names each, plus four warmup gauges --
    all 0.0 on all 226 steps, and all of them the Lean executor's health rather than the
    policy's behaviour. Permanently flat panels train the reader to stop looking, which is
    the worst state for a metric whose whole job is to fire once."""
    metrics = _metrics(_healthy_infra())

    assert metrics["lean/infra_events_total"] == 0.0
    for key in INFRA_DETAIL_KEYS:
        assert key not in metrics


def test_a_real_infra_problem_brings_every_key_back_on_the_same_step():
    """Gated, not deleted. The moment the roll-up moves off zero the full detail is
    logged, so the operator can tell a replay failure from a setup timeout without a
    rerun -- which is the only thing the thirteen panels were ever for."""
    extra = _healthy_infra()
    extra["lean_replay_failures"] = [1, 0, 2, 0]
    metrics = _metrics(extra)

    assert metrics["lean/infra_events_total"] == pytest.approx(3.0)
    for key in INFRA_DETAIL_KEYS:
        assert key in metrics
    assert metrics["lean/replay_failure_events"] == pytest.approx(3.0)
    # Two rollouts of four were hit, and one of them twice -- so the mean comes back too.
    assert metrics["lean/replay_failure_rate"] == pytest.approx(0.5)
    assert metrics["lean/replay_failure_per_rollout"] == pytest.approx(0.75)


def test_the_warmup_gauges_are_summed_into_the_total_as_gauges_not_counts():
    """They are cumulative process-level numbers echoed onto every row, so the batch
    reduction is max, not sum -- summing them would report 256x the real figure and the
    roll-up would look like a catastrophe on a run that merely warmed up."""
    extra = _healthy_infra()
    extra["lean_warmup_attempts_total"] = [64, 64, 64, 64]
    metrics = _metrics(extra)

    assert metrics["lean/warmup_attempts_total"] == pytest.approx(64.0)
    assert metrics["lean/infra_events_total"] == pytest.approx(64.0)


def test_the_infra_gauge_is_present_even_when_no_infra_key_was_emitted():
    """A gap in the series is indistinguishable from a logger that died. The roll-up is
    the one key here that must never be absent."""
    metrics = _metrics({"lean_status": ["verified", "verified"]})
    assert metrics["lean/infra_events_total"] == 0.0


def test_a_varying_metric_key_set_survives_the_loggers():
    """The gating above changes the key set from step to step, which is only safe because
    nothing between here and the backend requires a fixed one -- every logger in
    verl/utils/tracking.py iterates data.items(). The last run already proved it in
    anger: lean/status_rate/contains_sorry appeared on 16 of its 226 steps and
    lean/error_kind_rate/infrastructure_error on exactly 1, and the run did not care.

    This is a DIFFERENT invariant from the per-row reward_extra_info one, which does
    require every row to carry every key and is pinned in test_feedback_quality.py.
    """
    from verl.utils.logger import LocalLogger  # noqa: PLC0415
    from verl.utils.tracking import FileLogger  # noqa: PLC0415

    LocalLogger(print_to_console=False).log({"lean/infra_events_total": 0.0}, step=1)
    LocalLogger(print_to_console=False).log(
        {"lean/infra_events_total": 3.0, "lean/replay_failure_events": 3.0}, step=2
    )

    path = Path(os.environ["PYTEST_TMP_JSONL"])
    os.environ["VERL_FILE_LOGGER_PATH"] = str(path)
    logger = FileLogger("proj", "exp")
    try:
        logger.log({"lean/infra_events_total": 0.0}, step=1)
        logger.log({"lean/infra_events_total": 3.0, "lean/replay_failure_events": 3.0}, step=2)
    finally:
        logger.finish()
        os.environ.pop("VERL_FILE_LOGGER_PATH", None)

    rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    assert [sorted(row["data"]) for row in rows] == [
        ["lean/infra_events_total"],
        ["lean/infra_events_total", "lean/replay_failure_events"],
    ]


@pytest.fixture(autouse=True)
def _tmp_jsonl(tmp_path, monkeypatch):
    monkeypatch.setenv("PYTEST_TMP_JSONL", str(tmp_path / "metrics.jsonl"))


# --------------------------------------------------- (3) the exact duplicates are gone


def test_the_verified_rate_has_one_name_and_it_never_gaps():
    """lean/valid_proof_rate and lean/status_rate/verified were byte-identical on all 226
    steps -- same numerator, same denominator, computed four lines apart. One had to go,
    and the survivor had to stop being sparse first: the status families only emit the
    statuses a step actually produced, so on the step a run stops verifying anything, the
    naive survivor would VANISH rather than print 0.0. That is the single step you cannot
    afford to lose."""
    verified = _metrics({"lean_status": ["verified", "invalid_proof", "verified", "verified"]})
    assert verified["lean/status_rate/verified"] == pytest.approx(0.75)
    assert "lean/valid_proof_rate" not in verified

    collapsed = _metrics({"lean_status": ["invalid_proof"] * 4})
    assert collapsed["lean/status_rate/verified"] == 0.0
    assert collapsed["lean/status/verified"] == 0


def test_the_candidate_timeout_family_is_gone_and_the_status_rate_carries_it():
    """lean/candidate_timeout_per_rollout and lean/candidate_timeout_rollout_rate were
    byte-identical to lean/status_rate/lean_timeout on all 226 steps, and
    lean/candidate_timeout_events to lean/status/lean_timeout -- a candidate timeout IS
    the lean_timeout status. Pinned present for the same reason as verified above."""
    extra = {
        "lean_status": ["lean_timeout", "verified", "invalid_proof", "verified"],
        "lean_candidate_timeouts": [1, 0, 0, 0],
    }
    metrics = _metrics(extra)

    assert metrics["lean/status_rate/lean_timeout"] == pytest.approx(0.25)
    assert metrics["lean/status/lean_timeout"] == 1
    for dropped in (
        "lean/candidate_timeout_events",
        "lean/candidate_timeout_per_rollout",
        "lean/candidate_timeout_rollout_rate",
        "lean/candidate_timeout_rate",
    ):
        assert dropped not in metrics

    quiet = _metrics({"lean_status": ["verified", "verified"]})
    assert quiet["lean/status_rate/lean_timeout"] == 0.0


def test_the_wall_timeout_rate_has_one_name_but_the_error_kind_count_stays():
    """lean/error_kind_rate/wall_timeout was byte-identical to lean/timeout_rollout_rate
    on all 226 steps: the same population counted twice. The RATE is dropped for that one
    kind. The COUNT is not -- the rest of lean/error_kind/* keeps its counts, and a hole
    in that family would read as 'wall timeouts stopped happening'."""
    extra = {
        "lean_status": ["lean_timeout", "invalid_proof", "verified", "verified"],
        "lean_error_kind": ["wall_timeout", "compiler_error", "", ""],
        "lean_timeouts": [1, 0, 0, 0],
    }
    metrics = _metrics(extra)

    assert "lean/error_kind_rate/wall_timeout" not in metrics
    assert metrics["lean/error_kind/wall_timeout"] == 1
    assert metrics["lean/timeout_rate"] == pytest.approx(0.25)
    # Every other kind keeps both.
    assert metrics["lean/error_kind_rate/compiler_error"] == pytest.approx(0.25)
    assert metrics["lean/error_kind/compiler_error"] == 1


def test_the_reward_mean_is_not_logged_under_three_names():
    """lean/loss_reward_mean == critic/rewards/mean == critic/score/mean on all 226
    steps: all three are reward_tensor.sum(-1).mean(). The critic pair is upstream verl's
    and is left alone; this fork's third name goes."""
    reward_tensor = torch.zeros(4, 2)
    reward_tensor[:, -1] = torch.tensor([1.0, 0.0, 1.0, 0.0])
    metrics = _Diagnostics()._lean_reward_diagnostics(
        reward_tensor, {"lean_score": [1.0, 0.0, 1.0, 0.0]}
    )

    assert "lean/loss_reward_mean" not in metrics
    assert metrics["lean/reward_mean"] == pytest.approx(0.5)


def test_the_reward_mean_still_falls_back_when_the_manager_emits_no_lean_score():
    """Dropping the KEY must not drop the VALUE: lean/reward_mean falls back to the
    tensor mean, and on a reward manager that emits no lean_score that fallback is the
    only reward series this fork has."""
    reward_tensor = torch.zeros(4, 2)
    reward_tensor[:, -1] = torch.tensor([1.0, 0.0, 1.0, 1.0])
    metrics = _Diagnostics()._lean_reward_diagnostics(reward_tensor, {"lean_status": ["x"] * 4})

    assert metrics["lean/reward_mean"] == pytest.approx(0.75)


def test_the_actor_no_longer_logs_the_feedback_token_count_under_a_second_name():
    """actor/feedback_active_tokens reduced to exactly feedback/avg_feedback_tokens on all
    226 steps, and the surviving name is the honest one: the actor's key says 'active
    tokens' but reports a mean over the micro-batches that carried feedback.

    Pinned against the source, because this one is emitted deep inside update_policy and
    a behavioural test would need a real actor and a GPU. actor/feedback_weight_sum must
    NOT go with it: weights are real-valued, active_tokens counts the non-zero ones, and
    the two series are not the same number."""
    source = (VERL / "verl/workers/actor/dp_actor.py").read_text()

    assert '"actor/feedback_active_tokens"' not in source
    assert '"actor/feedback_weight_sum"' in source
    assert '"actor/feedback_ce_loss"' in source


# ------------------------------------------ (4) feedback quality reaches the TRAIN step


def _quality_rows(scored_flags, **overrides):
    extra = {"feedback_quality_scored": [float(flag) for flag in scored_flags]}
    for name in fq.UNSCORED:
        if name == "scored":
            continue
        value = overrides.get(name, 1.0)
        extra[f"feedback_quality_{name}"] = [value if flag else 0.0 for flag in scored_flags]
    return extra


REQUIRED_QUALITY_KEYS = (
    "lean/feedback_quality/block_f1",
    "lean/feedback_quality/block_precision",
    "lean/feedback_quality/block_recall",
    "lean/feedback_quality/token_f1",
    "lean/feedback_quality/error_presence_correct",
    "lean/feedback_quality/predicted_blocks",
    "lean/feedback_quality/gold_blocks",
    "lean/feedback_quality/scored_rate",
)


def test_feedback_quality_is_aggregated_on_every_training_step():
    """THE gap this whole pass exists to close. All eleven feedback_quality_* scores are
    computed on every training rollout -- the per-row keys have been in reward_extra_info
    all along -- and were aggregated nowhere except val-aux/, which lands every 50 steps
    and against the validation set. The feedback objective is trained on every step and
    was measurable on 2% of them, on a distribution the policy is not being updated on."""
    metrics = _metrics(_quality_rows([True, True, True, True]))

    for key in REQUIRED_QUALITY_KEYS:
        assert key in metrics, key
    assert metrics["lean/feedback_quality/scored_rate"] == pytest.approx(1.0)


def test_the_scores_average_over_scored_rows_not_over_the_batch():
    """Unscored rows carry 0.0 for every score, because verl's per-key array build
    demands an identical key set on every row. So a plain batch mean is the true score
    times the scoring rate: it moves when feedback quality moves and it moves just as far
    when the fraction of rows with a gold side moves, and nothing tells the two apart.

    Here two of four rows scored 0.8. The batch mean would say 0.4 -- a number that is
    neither the quality nor the coverage."""
    metrics = _metrics(_quality_rows([True, False, True, False], block_f1=0.8))

    assert metrics["lean/feedback_quality/block_f1"] == pytest.approx(0.8)
    assert metrics["lean/feedback_quality/scored_rate"] == pytest.approx(0.5)


def test_a_step_with_nothing_to_score_emits_the_rate_and_no_scores():
    """0.0 for block_f1 would read as 'the model predicted feedback and got it entirely
    wrong'. Nothing was compared. The scores are withheld; scored_rate is not, because it
    is a statement about the DENOMINATOR -- zero is its literal truth, and it is the only
    thing that explains why the panels beside it are empty."""
    metrics = _metrics(_quality_rows([False, False, False]))

    assert metrics["lean/feedback_quality/scored_rate"] == 0.0
    for key in REQUIRED_QUALITY_KEYS:
        if key.endswith("scored_rate"):
            continue
        assert key not in metrics


def test_nothing_is_emitted_when_the_reward_manager_never_scored_feedback():
    """A reward manager with the feedback arm switched off emits no feedback_quality_*
    keys at all, and a 0.0 scored_rate there would be a claim about a measurement that
    was never attempted."""
    metrics = _metrics({"lean_status": ["verified", "verified"]})

    assert not [key for key in metrics if key.startswith("lean/feedback_quality/")]


def test_every_metric_the_scorer_can_report_reaches_the_step_metrics():
    """The names are pinned against the scorer itself, so a metric added to
    lean_feedback_quality.py cannot quietly stay train-invisible the way this whole
    family just did."""
    metrics = _metrics(_quality_rows([True, True]))

    expected = {f"lean/feedback_quality/{name}" for name in fq.UNSCORED if name != "scored"}
    expected.add("lean/feedback_quality/scored_rate")
    assert {key for key in metrics if key.startswith("lean/feedback_quality/")} == expected


def test_the_per_row_full_key_set_invariant_is_untouched():
    """The trainer-side key set now varies from step to step. The PER-ROW one must not:
    verl builds one array per reward-info key across the whole batch, and a row missing a
    key kills the job at agent_loop.py:863. Aggregating over scored rows is done by
    READING feedback_quality_scored, never by omitting keys from the unscored rows."""
    assert set(fq.feedback_quality("theorem t : True := by trivial", "theorem t : True := by trivial")) == set(
        fq.UNSCORED
    )
    assert fq.UNSCORED["scored"] == 0.0

    # And the aggregation reads the flag rather than assuming a shape.
    metrics = _metrics(_quality_rows([True, False]))
    assert metrics["lean/feedback_quality/scored_rate"] == pytest.approx(0.5)


# ----------------------------------------------------------------- nothing else moved


def test_the_diagnostics_do_not_touch_the_reward():
    """This pass is logging only. The reward tensor and the per-row info it reads are
    inputs, and a metric change that mutated either would change training."""
    reward_tensor = torch.zeros(4, 2)
    reward_tensor[:, -1] = torch.tensor([1.0, 0.0, 1.0, 0.0])
    before = reward_tensor.clone()
    extra = {
        "lean_status": ["verified", "invalid_proof", "verified", "lean_timeout"],
        "lean_score": [1.0, 0.0, 1.0, 0.0],
        "lean_timeouts": [0, 0, 0, 1],
        **_quality_rows([True, True, False, False]),
    }
    snapshot = {key: list(value) for key, value in extra.items()}

    _Diagnostics()._lean_reward_diagnostics(reward_tensor, extra)

    assert torch.equal(reward_tensor, before)
    assert {key: list(value) for key, value in extra.items()} == snapshot


def test_the_surviving_keys_that_upstream_owns_are_left_alone():
    """critic/*, response_length_non_aborted/*, timing_s/* and num_turns/* carry
    duplicates of their own (critic/advantages/* == critic/returns/*,
    response_length/* == response_length_non_aborted/* on a run with no aborts). They are
    upstream verl's, we did not add them, and deleting them would be surgery on the
    rebase surface for no benefit. Pinned so a later cleanup does not quietly take them."""
    upstream = (VERL / "verl/trainer/ppo/metric_utils.py").read_text()

    assert '"response_length_non_aborted/mean"' in upstream
    assert '"critic/score/mean"' in upstream
    assert '"critic/rewards/mean"' in upstream
    # And this fork's own third name for that same series is the one that went.
    ours = (VERL / "verl/trainer/ppo/ray_trainer.py").read_text()
    assert 'metrics["lean/loss_reward_mean"]' not in ours


def test_entropy_full_response_is_emitted_unconditionally():
    """actor/entropy_full_response must exist whether or not calculate_entropy is on.

    It is the collapse tripwire. When one feedback GRPO run degenerated, entropy
    went 0.019 -> 3.5 with 75-90% of that excursion in the tail ppo_response_mask now masks
    away, so a detector confined to the kept prefix can miss the next one.

    dp_actor.py computes the narrowed and full views properly, but only inside
    ``if calculate_entropy``, which is OFF by default -- and with it off there is no entropy
    tensor there at all, so the key simply never appeared on a default run. The old-log-prob
    path already aggregates over the full response_mask, so it emits both names.
    """
    trainer = (VERL / "verl/trainer/ppo/ray_trainer.py").read_text()
    block = re.search(r"old_log_prob_metrics = \{(.*?)\}", trainer, re.DOTALL)
    assert block is not None, "old_log_prob_metrics dict not found"
    body = block.group(1)
    assert '"actor/entropy"' in body
    assert '"actor/entropy_full_response"' in body, (
        "actor/entropy_full_response is no longer emitted unconditionally -- the collapse "
        "tripwire has no series on a default run (calculate_entropy defaults False)"
    )
    assert body.count("entropy_value") == 2, (
        "the two keys must share one value here; this path runs before compute_advantage "
        "narrows anything, so only one mask exists and both names mean it"
    )


def test_dp_actor_still_distinguishes_the_two_entropy_views():
    """With calculate_entropy ON, dp_actor overrides both keys and they must differ.

    actor/entropy becomes the narrowed (ppo_response_mask) view; actor/entropy_full_response
    stays the whole response. Computing both over the same mask would make the tripwire
    useless in that configuration too.
    """
    actor = (VERL / "verl/workers/actor/dp_actor.py").read_text()
    full = re.search(
        r'micro_batch_metrics\["actor/entropy_full_response"\] = agg_loss\((.*?)\)',
        actor, re.DOTALL,
    )
    assert full is not None, "dp_actor no longer emits actor/entropy_full_response"
    args = full.group(1)
    assert "loss_mask=response_mask" in args, (
        "actor/entropy_full_response must aggregate over the FULL response_mask, got: "
        + " ".join(args.split())
    )
