"""LLM-only labels never use Lean; validation keeps the real Lean route."""
import asyncio
import os
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock, patch

import numpy as np
import pytest

torch = pytest.importorskip('torch')
pytest.importorskip('verl')
pytest.importorskip('lean_interact')
from verl import DataProto  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))

from training.grpo.lean_reward import LeanRewardManager, RewardResult  # noqa: E402
from training.grpo.lean_reward_hybrid import VERDICT_STOPS, EvalOutcome  # noqa: E402
from training.grpo.lean_reward_llm_only import LLMOnlyFeedbackRewardManager  # noqa: E402

QUESTION = '```lean4\ntheorem foo (x : Nat) : x = x := by\n  sorry\n```'
PROOF = '```lean4\ntheorem foo (x : Nat) : x = x := by\n  rfl\n```'


class Tokenizer:
    eos_token_id = 7

    def __init__(self, texts):
        self.texts = texts

    def decode(self, ids, skip_special_tokens=True):
        return self.texts[int(ids[0])]

    def encode(self, text, add_special_tokens=False):
        return [0] * max(1, len(text) // 4)


@pytest.fixture
def manager_factory():
    managers = []
    saved_executor = LeanRewardManager._executor
    saved_workers = LeanRewardManager._executor_workers
    LeanRewardManager._executor = None
    LeanRewardManager._executor_workers = None

    def make(texts, routers=None, **env):
        config = {'reward': {'reward_model': {'model_path': '/models/feedback'}}}
        settings = dict(LEAN_EAGER_INIT='0', HYBRID_EVAL_MODE='feedback',
                        HYBRID_VAL_EVALUATE='0', LEAN_FEEDBACK_AUX='0',
                        LEAN_CONSTRUCTION_PENALTY='0', LEAN_NUM_WORKERS='2',
                        LEAN_EXECUTOR_WORKERS='2', LEAN_TIMEOUT='30',
                        LEAN_RETRY_ATTEMPTS='1')
        settings.update(env)
        with patch.dict(os.environ, settings, clear=True):
            manager = LLMOnlyFeedbackRewardManager(
                config, Tokenizer(texts), None, reward_router_address='fb:1',
                reward_router_addresses=routers, reward_model_tokenizer=Tokenizer([]),
            )
        manager.loop = asyncio.new_event_loop()
        managers.append(manager)
        return manager

    yield make
    for manager in managers:
        manager.loop.run_until_complete(manager.loop.shutdown_default_executor())
        manager.loop.close()
    if LeanRewardManager._executor is not None:
        LeanRewardManager._executor.shutdown(wait=True)
    LeanRewardManager._executor = saved_executor
    LeanRewardManager._executor_workers = saved_workers


def batch(n, *, validate=False):
    responses = torch.zeros((n, 16), dtype=torch.long)
    responses[:, 0] = torch.arange(n)
    responses[:, 3] = 7
    mask = torch.zeros((n, 18), dtype=torch.long)
    mask[:, :6] = 1
    return DataProto.from_dict(
        tensors={'responses': responses, 'attention_mask': mask},
        non_tensors={'extra_info': np.array([{'uuid': str(i), 'question': QUESTION}
                                           for i in range(n)], dtype=object)},
        meta_info={'validate': validate},
    )


def run(manager, data):
    return manager.loop.run_until_complete(manager.run_batch(data))


def test_positive_negative_unavailable_and_precheck_labels_never_call_lean(manager_factory):
    manager = manager_factory([PROOF, PROOF, PROOF, PROOF.replace('rfl', 'sorry')])
    manager._get_pool = Mock(side_effect=AssertionError('Training created a Lean pool'))
    manager._verify = Mock(side_effect=AssertionError('Training ran the compiler'))
    manager._evaluate = AsyncMock(side_effect=[
        EvalOutcome(True, True, 'feedback_only'),
        EvalOutcome(True, False, 'feedback_only'),
        EvalOutcome(False, False, 'error', error='server refused request'),
    ])
    outputs = run(manager, batch(4))
    info = [out['reward_extra_info'] for out in outputs]
    assert [i['lean_base_score'] for i in info] == [1.0, 0.0, 0.0, 0.0]
    assert [i['lean_valid_reward'] for i in info] == [True, True, False, True]
    assert [i['hybrid_label_source'] for i in info] == [
        'evaluator', 'evaluator', 'evaluator_unavailable', 'precheck',
    ]
    assert info[3]['lean_status'] == 'contains_sorry'
    assert manager._evaluate.await_count == 3
    assert manager._last_batch_summary['reached_lean'] == 0
    assert all(i['hybrid_lean_definitive'] == 0 and i['lean_command_attempts'] == 0 for i in info)
    assert all(set(i) == set(info[0]) for i in info)
    assert manager._batch_validate
    manager._get_pool.assert_not_called()
    manager._verify.assert_not_called()


@pytest.mark.parametrize('text,finish,available,verdict', [
    ('theorem foo := by rfl', 'stop', True, True),
    ('/- <feedback>\n-- type: error\n-- unknown constant\n</feedback> -/', 'stop', True, False),
    ('/- <feedback>\n-- type: warning\n</feedback> -/', 'stop', True, True),
    ('theorem foo := by\n  /- <feedback>\n  -- proof state:\n  \u22a2 True\n  </feedback> -/\n', 'stop', True, False),
    ('theorem foo := by rfl', 'length', True, False),
    ('', 'stop', False, False),
])
def test_raw_completion_protocol_and_paper_rule(manager_factory, text, finish, available, verdict):
    manager = manager_factory([PROOF])
    manager._post_json = AsyncMock(return_value={
        'choices': [{'text': text, 'finish_reason': finish}],
        'usage': {'completion_tokens': 10},
    })
    outcome = manager.loop.run_until_complete(manager._evaluate('theorem foo : True := by trivial'))
    assert (outcome.available, outcome.verdict) == (available, verdict)
    args = manager._post_json.await_args.args
    assert args[:2] == ('fb:1', 'v1/completions')
    payload = args[2]
    assert payload['prompt'] == 'theorem foo : True := by trivial\n\n'
    assert payload['model'] == '/models/feedback'
    assert payload['temperature'] == 0 and payload['add_special_tokens'] is False
    assert payload['stop'] == list(VERDICT_STOPS) and payload['include_stop_str_in_output'] is True


def test_validation_uses_real_lean_route_and_never_uses_predicted_fill(manager_factory):
    manager = manager_factory([PROOF])
    manager._get_pool = Mock(return_value=SimpleNamespace(cancel=lambda event: 0))
    budgets = []

    def verify(*args):
        budgets.append((manager.lean_timeout, manager.lean_retry_attempts, manager._batch_validate))
        return RewardResult(score=0.0, valid_reward=True, status='invalid_proof')

    manager._verify = Mock(side_effect=verify)
    manager._evaluate = AsyncMock(side_effect=AssertionError('Validation used evaluator rewards'))
    output = run(manager, batch(1, validate=True))[0]['reward_extra_info']
    assert budgets == [(60, 2, True)]
    assert output['hybrid_label_source'] == 'lean'
    assert output['lean_status'] == 'invalid_proof'
    assert output['hybrid_filled'] == 0 and output['hybrid_eval_ran'] == 0
    assert (manager.lean_timeout, manager.lean_retry_attempts) == (30, 1)
    manager._evaluate.assert_not_called()


def test_guard_methods_reject_accidental_training_lean_calls(manager_factory):
    manager = manager_factory([PROOF])
    manager._batch_validate = False
    with pytest.raises(RuntimeError, match='pool requested'):
        manager._get_pool()
    with pytest.raises(RuntimeError, match='verification requested'):
        manager._verify(PROOF, 'uid', QUESTION)


def test_constructor_rejects_eager_lean_and_gate_mode(manager_factory):
    with pytest.raises(ValueError, match='LEAN_EAGER_INIT=0'):
        manager_factory([PROOF], LEAN_EAGER_INIT='1')
    with pytest.raises(ValueError, match='HYBRID_EVAL_MODE=cascade or feedback'):
        manager_factory([PROOF], HYBRID_EVAL_MODE='gate')


def test_cascade_mode_labels_training_rows_with_gate_then_feedback(manager_factory):
    manager = manager_factory([PROOF, PROOF], routers={'primary': 'fb:1', 'gate': 'gate:1'},
                              HYBRID_EVAL_MODE='cascade', HYBRID_GATE_MODEL_NAME='/models/gate',
                              HYBRID_GATE_THRESHOLD='0.5')
    manager._gate_tokenizer = Tokenizer([])
    manager._gate_label_keys = (('true',), ('false',))
    manager._get_pool = Mock(side_effect=AssertionError('Training created a Lean pool'))
    manager._verify = Mock(side_effect=AssertionError('Training ran the compiler'))
    gate_logprobs = iter([(-0.05, -3.0), (-3.0, -0.05)])  # row 0 passes the gate, row 1 does not
    calls = []

    async def post(address, endpoint, payload):
        calls.append(address)
        if address == 'gate:1':
            p_true, p_false = next(gate_logprobs)
            return {'choices': [{'logprobs': {'top_logprobs': [{'true': p_true, 'false': p_false}]}}]}
        return {'choices': [{'text': 'theorem foo (x : Nat) : x = x := by\n  rfl\n', 'finish_reason': 'stop'}],
                'usage': {'completion_tokens': 10}}

    manager._post_json = post
    info = [out['reward_extra_info'] for out in run(manager, batch(2))]
    assert manager.eval_mode == 'cascade'
    assert sorted(calls) == ['fb:1', 'gate:1', 'gate:1']
    by_stage = {i['hybrid_eval_stage']: i for i in info}
    assert set(by_stage) == {'feedback', 'gate_reject'}
    assert by_stage['feedback']['lean_base_score'] == 1.0
    assert by_stage['gate_reject']['lean_base_score'] == 0.0
    assert all(i['hybrid_label_source'] == 'evaluator' and i['lean_valid_reward'] for i in info)
    assert all(i['hybrid_eval_gate_ran'] == 1.0 for i in info)
    assert by_stage['feedback']['hybrid_eval_gate_pass'] == 1.0
    assert by_stage['gate_reject']['hybrid_eval_gate_pass'] == 0.0
    assert by_stage['feedback']['hybrid_eval_gate_prob'] > 0.5 > by_stage['gate_reject']['hybrid_eval_gate_prob']
    assert all(set(i) == set(info[0]) for i in info)
    manager._get_pool.assert_not_called()
    manager._verify.assert_not_called()
