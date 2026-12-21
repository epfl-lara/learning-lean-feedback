"""Evaluator-only training rewards; real Lean verification only in validation.

HYBRID_EVAL_MODE=cascade (run_cascade_only_grpo.sh) scores each training candidate
with the one-token gate and then the 4B feedback model; HYBRID_EVAL_MODE=feedback
uses the 4B feedback model alone. Reuse the classic text prechecks, shaping,
evaluator prompts and the paper's feedback rule of lean_reward_hybrid.py.
Training never creates a Lean pool or calls the compiler. Unavailable evaluator
responses are masked, rather than being used as negative labels or sent to Lean.
"""

import asyncio
import json
import os
from time import perf_counter

from training.grpo.lean_reward import RewardResult, _env_bool
from training.grpo.lean_reward_hybrid import (
    EvalOutcome,
    HybridCascadeRewardManager,
    statement_text_match,
)


class LLMOnlyFeedbackRewardManager(HybridCascadeRewardManager):
    def __init__(self, *args, **kwargs):
        if os.environ.get("HYBRID_EVAL_MODE") not in {"cascade", "feedback"}:
            raise ValueError("LLM-only training requires HYBRID_EVAL_MODE=cascade or feedback")
        if _env_bool("LEAN_EAGER_INIT", True):
            raise ValueError("LLM-only training requires LEAN_EAGER_INIT=0")
        super().__init__(*args, **kwargs)
        if self.feedback_aux_enabled:
            raise ValueError("LLM-only rewards require LEAN_FEEDBACK_AUX=0")
        print(f"[lean_reward_llm_only] training={self.eval_mode} evaluator; validation=Lean", flush=True)

    def _get_pool(self):
        if not self._batch_validate:
            raise RuntimeError("Lean pool requested during LLM-only training")
        return super()._get_pool()

    def _verify(self, *args, **kwargs):
        if not self._batch_validate:
            raise RuntimeError("Lean verification requested during LLM-only training")
        return super()._verify(*args, **kwargs)

    async def run_batch(self, data):
        if bool((getattr(data, "meta_info", None) or {}).get("validate", False)):
            return await super().run_batch(data)

        self._batch_validate = False
        try:
            return await self._run_training_batch(data)
        finally:
            self._batch_validate = True

    async def _run_training_batch(self, data):
        preps = list(await asyncio.gather(*(self._prepare_item(data[i]) for i in range(len(data)))))
        prechecks = [self._precheck(p.response_str, p.question) for p in preps]
        semaphore = asyncio.Semaphore(self.eval_max_inflight)

        async def evaluate(i):
            source = (prechecks[i].clean_lean_code if self.eval_source == "clean"
                      else prechecks[i].execution_code)
            async with semaphore:
                return i, await self._evaluate(source)

        started = perf_counter()
        outcomes = dict(await asyncio.gather(*(
            evaluate(i) for i, p in enumerate(prechecks) if p.status is None
        )))
        eval_wall = perf_counter() - started
        results = []
        for i, precheck in enumerate(prechecks):
            outcome = outcomes.get(i)
            available = outcome is not None and outcome.available
            oc = outcome or EvalOutcome(available=False, verdict=False, stage="none")
            stmt = (statement_text_match(precheck.lean_code, precheck.problem_lean,
                                         self._target_name(precheck))
                    if precheck.status is None else -1)
            if precheck.status is not None:
                score, valid, status = precheck.score, precheck.valid_reward, precheck.status
                source = "precheck"
            elif available:
                verdict = bool(oc.verdict) and not (self.statement_guard == "reject" and stmt != 1)
                score, valid = float(verdict), True
                status = "verified" if verdict else "invalid_proof"
                source = "evaluator"
            else:
                score, valid, status = 0.0, False, "llm_eval_unavailable"
                source = "evaluator_unavailable"
            reward = RewardResult(
                score=score, valid_reward=valid, status=status,
                lean_code_chars=precheck.lean_code_chars,
                raw_lean_code=precheck.raw_lean_code,
                clean_lean_code=precheck.clean_lean_code,
                theorem_statement_target=precheck.theorem_statement_target,
            )
            # The diagnostic keys of HybridCascadeRewardManager, so the trainer reports
            # label provenance the same way for both managers.
            extra = {
                "llm_only_training": 1.0,
                "lean_status_raw": precheck.status or "not_run",
                "hybrid_label_source": source,
                "hybrid_validate": 0.0,
                "hybrid_lean_definitive": 0.0,
                "hybrid_lean_positive": 0.0,
                "hybrid_lean_cutoff": 0.0,
                "hybrid_filled": float(source == "evaluator"),
                "hybrid_eval_ran": float(outcome is not None),
                "hybrid_eval_available": float(available),
                "hybrid_eval_verdict": float(available and oc.verdict),
                "hybrid_eval_comparable": 0.0,
                "hybrid_eval_stage": oc.stage,
                "hybrid_eval_gate_ran": float(oc.gate_ran),
                "hybrid_eval_gate_pass": float(oc.gate_pass),
                "hybrid_eval_gate_prob": float(oc.gate_prob),
                "hybrid_eval_gate_both_present": float(oc.gate_both_present),
                "hybrid_eval_latency_s": float(oc.latency_s),
                "hybrid_eval_gen_tokens": int(oc.gen_tokens),
                "hybrid_eval_finish_reason": oc.finish_reason,
                "hybrid_eval_error": oc.error,
                "hybrid_eval_wall_s": eval_wall,
                "hybrid_lean_cutoff_s": -1.0,
                "hybrid_lean_wall_s": 0.0,
                "hybrid_lean_stop_tail_s": 0.0,
                "hybrid_lean_stopped_workers": 0,
                "hybrid_statement_text_match": stmt,
            }
            results.append(self._finalize(preps[i], reward, extra_info=extra, extra_record=extra))
        outputs = list(await asyncio.gather(*results))
        self._last_batch_summary = {
            "rows": len(data), "validate": False, "reached_lean": 0,
            "lean_definitive": 0, "eval_available": sum(o.available for o in outcomes.values()),
            "eval_errors": sum(not o.available for o in outcomes.values()),
            "prechecks": sum(p.status is not None for p in prechecks),
            "eval_wall_s": round(eval_wall, 3), "lean_wall_s": 0.0,
        }
        print(f"[lean_reward_llm_only] {json.dumps(self._last_batch_summary)}", flush=True)
        return outputs
