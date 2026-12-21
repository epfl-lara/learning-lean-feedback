"""Single-classifier variants of the Lean/evaluator race (run_hybrid_classifier_grpo.sh).

Use the primary verl server for either Qwen's one-token verdict or ModernBERT's
sequence classification. The base manager owns cancellation, merging and Lean-only
validation, so these experiments differ only in their learned label source.
"""

import math
import os
from dataclasses import replace

from training.grpo.lean_reward_hybrid import (
    EvaluatorRequestError,
    HybridCascadeRewardManager,
    _cfg_get,
    gate_probability_from_top_logprobs,
)


class HybridClassifierRewardManager(HybridCascadeRewardManager):
    def __init__(self, config, tokenizer, compute_score, *,
                 reward_router_address=None, reward_router_addresses=None,
                 reward_model_tokenizer=None, **kwargs):
        self.classifier_family = os.environ.get("HYBRID_CLASSIFIER_FAMILY", "qwen")
        if self.classifier_family not in {"qwen", "modernbert"}:
            raise ValueError("HYBRID_CLASSIFIER_FAMILY must be qwen|modernbert")
        if os.environ.get("HYBRID_EVAL_MODE") != "gate":
            raise ValueError("Single-classifier jobs require HYBRID_EVAL_MODE=gate")
        addresses = dict(reward_router_addresses or {})
        primary = reward_router_address or addresses.get("primary")
        addresses["gate"] = primary
        # The parent takes an explicit name from the launcher; check it against
        # the actual primary config rather than silently scoring another model.
        path = _cfg_get(config, "reward", "reward_model", "model_path", default="")
        if path != os.environ.get("HYBRID_GATE_MODEL_NAME"):
            raise ValueError("HYBRID_GATE_MODEL_NAME must match the primary model_path")
        super().__init__(config, tokenizer, compute_score,
                         reward_router_address=primary,
                         reward_router_addresses=addresses,
                         reward_model_tokenizer=reward_model_tokenizer, **kwargs)
        self._gate_tokenizer = reward_model_tokenizer
        if self.classifier_family == "modernbert" and self.eval_context_tokens != 8192:
            raise ValueError("ModernBERT uses its trained 8192-token head/tail window")

    async def _gate_probability(self, source):
        if self.classifier_family == "qwen":
            return await super()._gate_probability(source)
        from lean_compilation_models.encoder_classifier.train import encode_head_tail

        # Reuse the training/benchmark formatter exactly: 25% head, 75% tail,
        # including character bounding and the tokenizer's special tokens.
        encoded = encode_head_tail(self._gate_tok(), [source], max_length=8192)
        ids = encoded["input_ids"][0][encoded["attention_mask"][0].bool()].tolist()
        out = await self._post_json(self.gate_address, "pooling", {
            "model": self.gate_model_name, "input": ids,
            "task": "classify", "use_activation": False,
            "add_special_tokens": False,
        })
        logits = out["data"][0]["data"]
        if len(logits) != 2 or not all(
            isinstance(p, (float, int)) and math.isfinite(p) for p in logits
        ):
            raise EvaluatorRequestError("ModernBERT response lacks two finite class logits")
        # EPFL-LARA/lean-encoder-modernbert-large (encoder_classifier/train.py) maps
        # 0=INVALID, 1=VALID.
        # Compute softmax in full precision, as the benchmark does. A BF16
        # server softmax can round a probability across the 0.5 threshold.
        return gate_probability_from_top_logprobs(
            {"true": float(logits[1]), "false": float(logits[0])},
            ("true",), ("false",),
        )

    async def _evaluate(self, source):
        outcome = await super()._evaluate(source)
        if outcome.available:
            return replace(outcome, stage=f"{self.classifier_family}_only")
        return outcome
