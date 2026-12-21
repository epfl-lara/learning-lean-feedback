"""Single-evaluator routing, ModernBERT input/probability protocol and launcher configs."""
import asyncio
import math
import os
import subprocess
import sys
import unittest
from pathlib import Path
from unittest.mock import AsyncMock, patch
from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("verl")
pytest.importorskip("lean_interact")
from hydra import compose, initialize_config_dir  # noqa: E402
from omegaconf import OmegaConf  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from training.grpo.lean_reward_classifiers import HybridClassifierRewardManager  # noqa: E402
from training.grpo.lean_reward_hybrid import EvaluatorRequestError  # noqa: E402,F401

class ClassifierTests(unittest.TestCase):
    def make_manager(self, family='qwen', address='primary:123'):
        config={'reward':{'reward_model':{'model_path':'/model'}}}
        with patch.dict(os.environ, {'LEAN_EAGER_INIT':'0','HYBRID_EVAL_MODE':'gate',
             'HYBRID_CLASSIFIER_FAMILY':family,'HYBRID_GATE_MODEL_NAME':'/model',
             'HYBRID_EVAL_CONTEXT_TOKENS':'8192' if family=='modernbert' else '32768'}, clear=True):
            m=HybridClassifierRewardManager(config,SimpleNamespace(),None,
                reward_router_address=address,reward_model_tokenizer=object())
        return m

    def test_primary_router_and_tokenizer_are_used(self):
        m=self.make_manager()
        self.assertEqual(m.gate_address,'primary:123')
        self.assertEqual(m.gate_model_name,'/model')
        self.assertIsNotNone(m._gate_tokenizer)

    def test_missing_primary_fails_at_startup(self):
        with self.assertRaises(ValueError): self.make_manager(address=None)

    def test_modernbert_uses_exact_ids_without_padding_or_added_specials(self):
        m=self.make_manager('modernbert')
        m._post_json=AsyncMock(return_value={'data':[{'data':[0.0,math.log(4)]}]})
        encoded={'input_ids':torch.tensor([[50281,42,50282,50283]]),
                 'attention_mask':torch.tensor([[1,1,1,0]])}
        with patch('lean_compilation_models.encoder_classifier.train.encode_head_tail',return_value=encoded) as encode:
            p,both=asyncio.run(m._gate_probability('source'))
        self.assertEqual((p,both),(0.8,True))
        encode.assert_called_once_with(m._gate_tokenizer,['source'],max_length=8192)
        m._post_json.assert_awaited_once_with('primary:123','pooling',{
            'model':'/model','input':[50281,42,50282],'task':'classify',
            'use_activation':False,'add_special_tokens':False})

    def test_bad_classifier_logits_become_unavailable(self):
        m=self.make_manager('modernbert')
        encoded={'input_ids':torch.tensor([[1]]),'attention_mask':torch.tensor([[1]])}
        for probs in [[float('nan'),0.4],[0.2],[0.8,float('inf')],[0.1,0.2,0.3]]:
            m._post_json=AsyncMock(return_value={'data':[{'data':probs}]})
            with patch('lean_compilation_models.encoder_classifier.train.encode_head_tail',return_value=encoded):
                out=asyncio.run(m._evaluate('source'))
            self.assertFalse(out.available)
            self.assertEqual(out.stage,'error')

    def test_qwen_verdict_uses_raw_true_false_protocol(self):
        m=self.make_manager()
        m._gate_probability=AsyncMock(return_value=(0.7,True))
        out=asyncio.run(m._evaluate('source'))
        self.assertEqual(out.stage,'qwen_only')
        self.assertTrue(out.verdict)

    def test_verl_does_not_apply_language_model_patch_to_pooling_models(self):
        pytest.importorskip("vllm")
        from verl.workers.rollout.vllm_rollout.utils import vLLMColocateWorkerExtension
        stub=SimpleNamespace(model_runner=SimpleNamespace(model=SimpleNamespace(is_pooling_model=True)))
        with patch('verl.workers.rollout.vllm_rollout.utils.monkey_patch_compute_logits') as logits, \
             patch('verl.workers.rollout.vllm_rollout.utils.patch_vllm_moe_model_weight_loader') as weights:
            vLLMColocateWorkerExtension.monkey_patch_model(stub,50368)
            logits.assert_not_called()
            weights.assert_not_called()
            stub.model_runner.model=SimpleNamespace(is_pooling_model=False)
            vLLMColocateWorkerExtension.monkey_patch_model(stub,151936)
            logits.assert_called_once_with(stub.model_runner.model,151936)
            weights.assert_called_once_with(stub.model_runner.model)

    def test_both_launcher_configs_compose(self):
        import verl
        config_dir=str(Path(verl.__file__).parent/'trainer'/'config')
        expected={'one-token':('EPFL-LARA/lean-one-token-qwen3-8b','0.86'),
                  'modernbert':('EPFL-LARA/lean-encoder-modernbert-large','0.5')}
        for name,family in [('one-token','qwen'),('modernbert','modernbert')]:
            env={'PATH':os.environ['PATH'],'CLASSIFIER':name}
            r=subprocess.run(['bash',str(ROOT/'src/training/grpo/run_hybrid_classifier_grpo.sh'),'--print-config'],
                             env=env,check=True,capture_output=True,text=True)
            with initialize_config_dir(config_dir=config_dir,version_base=None):
                cfg=compose(config_name='ppo_trainer',overrides=r.stdout.splitlines())
            self.assertEqual(OmegaConf.to_container(cfg.reward.reward_model.extra_models),{})
            self.assertEqual(cfg.reward.reward_model.routing_policy,'round_robin')
            self.assertEqual(cfg.reward.reward_model.model_path,expected[name][0])
            self.assertEqual(cfg.reward.reward_model.rollout.max_model_len,8192 if family=='modernbert' else 32768)
            if family=='modernbert':
                self.assertEqual(cfg.reward.reward_model.rollout.engine_kwargs.vllm.runner,'pooling')
                self.assertFalse(cfg.reward.reward_model.rollout.enable_chunked_prefill)

    def test_launcher_pins_threshold_timeout_and_manager(self):
        text=(ROOT/'src/training/grpo/run_hybrid_classifier_grpo.sh').read_text()
        self.assertIn('export HYBRID_GATE_THRESHOLD=${HYBRID_GATE_THRESHOLD:-0.86}',text)
        self.assertIn('export HYBRID_GATE_THRESHOLD=${HYBRID_GATE_THRESHOLD:-0.5}',text)
        self.assertIn('export LEAN_TIMEOUT=${LEAN_TIMEOUT:-60}',text)
        self.assertIn('export LEAN_TIMEOUT_VAL=${LEAN_TIMEOUT_VAL:-60}',text)
        self.assertIn('HybridClassifierRewardManager',text)
        self.assertIn('exec "${SCRIPT_DIR}/run_lean_grpo.sh"',text)

if __name__=='__main__': unittest.main()
