"""Hybrid reward: race Lean against a learned evaluator, then cancel unfinished Lean.

run_hybrid_grpo.sh uses the cascade (the one-token gate, then the 4B feedback model
on gate positives) with a 60 s timeout per Lean command. Feedback-only and gate-only
modes remain available. After generation, evaluator inference and Lean
verification run concurrently on the same candidates.

Evaluator completion sets a batch cancellation token. Queued commands are skipped;
active REPL process groups owned by this pool are interrupted, including during
environment replay and restart backoff. Idle workers keep their warm environments,
and interrupted workers restart lazily on reuse. HYBRID_LEAN_STOP=drain waits for
in-flight commands instead; HYBRID_LEAN_CUTOFF=none runs the full queue.

Completed definite Lean verdicts take precedence. Unfinished rows take available
model verdicts at 1.0 / 0.0, followed by ordinary classic shaping. An unavailable
prediction leaves an unfinished row masked rather than forcing the queue to drain.
Pool initialization completes before inference; stop/cleanup time is measured
separately and is not an unconditional real-time guarantee.

What is NOT delegated: the text gates (no code, sorry/admit, escape hatches, missing or
misnamed declaration) run before either labeller and are final; validation batches are
Lean-only at the validation timeout (LEAN_TIMEOUT_VAL), with the evaluator run purely as
an audit; and the merge never changes a row Lean actually judged.

Provenance is recorded on every row (hybrid_label_source, lean_status_raw, the gate
probability, the evaluator verdict, whether the two labellers were comparable) so the
trainer can report live disagreement under hybrid/* as the policy adapts.

Configured through the environment like the base manager (the class is loaded by path
into a Ray actor). Model servers come from verl: reward.reward_model is the FEEDBACK model
and reward.reward_model.extra_models.gate is the GATE; their OpenAI-compatible routers
arrive as reward_router_addresses={"primary": ..., "gate": ...}.
"""

# Keep annotations concrete: verl executes file-based reward modules without
# registering their synthetic names in sys.modules. Dataclasses cannot resolve
# postponed annotations under that loader.

import asyncio
import functools
import json
import math
import os
import re
import sys
import threading
from dataclasses import dataclass, replace
from pathlib import Path
from time import perf_counter
from typing import Any

from verl import DataProto

_SRC_ROOT = str(Path(__file__).resolve().parents[2])
if _SRC_ROOT not in sys.path:
    sys.path.append(_SRC_ROOT)
# The evaluator modules are self-contained scripts, not a package; grpo_cascade_timing.py
# imports them the same way.
_LCM_ROOT = Path(_SRC_ROOT) / "lean_compilation_models"
for _sub in ("feedback_generator", "qwen_one_token"):
    _path = str(_LCM_ROOT / _sub)
    if _path not in sys.path:
        sys.path.append(_path)

from training.grpo.lean_reward import (  # noqa: E402
    LeanRewardManager,
    PrecheckResult,
    PreparedItem,
    RewardResult,
    _env_bool,
)
from feedback_validity import classify_generated_feedback  # noqa: E402
from lean_validity_one_token import make_bounded_prompt, verdict_token_ids  # noqa: E402
from predict_feedback_validity import VERDICT_STOPS, format_source  # noqa: E402
from training.grpo.lean_cancellable_pool import CancellableLeanServerPool  # noqa: E402
from training.grpo.lean_errors import LeanCutoffError  # noqa: E402


# Lean statuses whose verdict is a fact about the policy: the row keeps it, whatever the
# evaluator says. Everything with valid_reward=True that is not a priced timeout.
_PRICED_TIMEOUT_STATUSES = frozenset({"lean_timeout", "lean_timeout_soft"})
# Rows the evaluator may fill: ours-to-blame failures plus (optionally) priced timeouts.
_INFRA_FILLABLE_STATUSES = frozenset(
    {"lean_cutoff", "lean_infra_failed", "problem_context_infra_failed"}
)

# A statement can contain `let x := ...`; the bare first `:=` is not its
# proof boundary. This is a conservative diagnostic for the usual `:= by` form.
_DECL_RE_TEMPLATE = r"(?:theorem|lemma)\s+{name}(?=\s|[:({\[])(.*?):=\s*by\b"


class EvaluatorRequestError(RuntimeError):
    """The evaluator server refused or could not answer a request."""


def feedback_prediction_is_valid(text: str, finish_reason: str) -> bool:
    """The paper's feedback rule (feedback_validity.classify_generated_feedback).

    An error marker or a terminal proof-state block means invalid; the last explicit
    \\lean4_valid{True|False} tag wins. A generation stopped at the token cap
    (finish_reason "length") is invalid. Missing completions are unavailable.
    """
    if not isinstance(text, str) or not text.strip() or finish_reason not in {"stop", "length"}:
        raise EvaluatorRequestError("feedback response is empty or has no completed finish reason")
    return finish_reason != "length" and classify_generated_feedback(text).is_valid


@dataclass(frozen=True)
class EvalOutcome:
    """One candidate's pass through the evaluator."""

    available: bool
    verdict: bool
    stage: str  # gate_reject | feedback | gate_only | feedback_only | too_long | error | none
    gate_ran: bool = False
    gate_prob: float = -1.0
    gate_pass: bool = False
    gate_both_present: bool = True
    latency_s: float = -1.0
    gen_tokens: int = -1
    finish_reason: str = ""
    error: str = ""


def gate_probability_from_top_logprobs(
    top: dict[str, float], true_keys: tuple[str, ...], false_keys: tuple[str, ...]
) -> tuple[float, bool]:
    """P(true) from the completion's top-logprob table at the first generated position.

    Both labels must be present to compute a calibrated probability. An incomplete
    or malformed response is an evaluator failure, never an invented 50% verdict."""
    def lookup(keys: tuple[str, ...]) -> float | None:
        for key in keys:
            if key in top:
                return float(top[key])
        return None

    l_true = lookup(true_keys)
    l_false = lookup(false_keys)
    both = l_true is not None and l_false is not None
    if not both or not all(math.isfinite(v) for v in (l_true, l_false)):
        raise EvaluatorRequestError("gate response lacks finite logprobs for both verdict tokens")
    # sigmoid(l_true - l_false), guarded against overflow
    diff = l_true - l_false
    if diff >= 0:
        prob = 1.0 / (1.0 + math.exp(-diff))
    else:
        e = math.exp(diff)
        prob = e / (1.0 + e)
    return prob, both


def statement_text_match(candidate_code: str, problem_code: str, name: str) -> int:
    """-1 when either side lacks the declaration, else 1 if the two statements agree
    after removing all whitespace. Diagnostic only: Lean compares elaborated types, so a
    textual mismatch is a reformatting as often as a changed theorem."""
    if not name:
        return -1
    pattern = re.compile(_DECL_RE_TEMPLATE.replace("{name}", re.escape(name)), re.DOTALL)
    cand = pattern.search(candidate_code or "")
    prob = pattern.search(problem_code or "")
    if cand is None or prob is None:
        return -1
    norm = lambda text: re.sub(r"\s+", "", text)  # noqa: E731
    return int(norm(cand.group(1)) == norm(prob.group(1)))


def _cfg_get(node: Any, *path: str, default: Any = None) -> Any:
    """Read a nested key off a DictConfig/dict/namespace, tolerating missing pieces."""
    current = node
    for key in path:
        if current is None:
            return default
        if isinstance(current, dict):
            current = current.get(key)
        else:
            try:
                current = current.get(key) if hasattr(current, "get") else getattr(current, key)
            except Exception:
                return default
    return default if current is None else current


class HybridCascadeRewardManager(LeanRewardManager):
    """LeanRewardManager whose reward phase races Lean against the learned evaluator."""

    # verl's reward loop worker routes rows to run_single/run_batch instead of its generic
    # discriminative-reward-model path when this is set.
    handles_reward_model = True
    _pool_backend = "cancellable_v1"

    def __init__(
        self,
        config,
        tokenizer,
        compute_score,
        *,
        reward_router_address: str | None = None,
        reward_model_tokenizer=None,
        reward_router_addresses: dict[str, str] | None = None,
        **kwargs,
    ):
        # Base construction can eagerly warm Lean and consult the cutoff hook.
        self._cutoff_event = threading.Event()
        self._batch_validate = True
        self._batch_pool = None
        self.lean_stop = os.environ.get("HYBRID_LEAN_STOP", "cancel").strip().lower()
        if self.lean_stop not in {"cancel", "drain"}:
            raise ValueError("HYBRID_LEAN_STOP must be cancel|drain")
        super().__init__(config, tokenizer, compute_score, **kwargs)
        addresses = dict(reward_router_addresses or {})
        if reward_router_address and "primary" not in addresses:
            addresses["primary"] = reward_router_address
        self.eval_mode = os.environ.get("HYBRID_EVAL_MODE", "cascade").strip().lower()
        if self.eval_mode not in {"cascade", "feedback", "gate"}:
            raise ValueError(
                f"HYBRID_EVAL_MODE must be cascade|feedback|gate, got {self.eval_mode!r}"
            )
        self.gate_threshold = float(os.environ.get("HYBRID_GATE_THRESHOLD", "0.5"))
        if not 0.0 <= self.gate_threshold <= 1.0:
            raise ValueError("HYBRID_GATE_THRESHOLD must be in [0, 1]")
        self.cutoff_mode = os.environ.get("HYBRID_LEAN_CUTOFF", "evaluator").strip().lower()
        if self.cutoff_mode not in {"evaluator", "none"}:
            raise ValueError("HYBRID_LEAN_CUTOFF must be evaluator|none")
        self.lean_grace_s = float(os.environ.get("HYBRID_LEAN_GRACE_S", "0"))
        if not math.isfinite(self.lean_grace_s) or self.lean_grace_s < 0:
            raise ValueError("HYBRID_LEAN_GRACE_S must be a finite non-negative float")
        self.eval_source = os.environ.get("HYBRID_EVAL_SOURCE", "clean").strip().lower()
        if self.eval_source not in {"clean", "execution"}:
            raise ValueError("HYBRID_EVAL_SOURCE must be clean|execution")
        self.eval_context_tokens = int(os.environ.get("HYBRID_EVAL_CONTEXT_TOKENS", "32768"))
        self.feedback_max_tokens = int(os.environ.get("HYBRID_FEEDBACK_MAX_TOKENS", "16384"))
        self.eval_max_inflight = int(os.environ.get("HYBRID_EVAL_MAX_INFLIGHT", "512"))
        self.eval_request_timeout_s = float(
            os.environ.get("HYBRID_EVAL_REQUEST_TIMEOUT_S", "900")
        )
        self.eval_retries = int(os.environ.get("HYBRID_EVAL_RETRIES", "2"))
        self.gate_top_logprobs = int(os.environ.get("HYBRID_GATE_TOP_LOGPROBS", "20"))
        self.val_evaluate = _env_bool("HYBRID_VAL_EVALUATE", True)
        self.fill_timeouts = _env_bool("HYBRID_FILL_TIMEOUTS", True)
        self.statement_guard = os.environ.get("HYBRID_STATEMENT_GUARD", "off").strip().lower()
        if self.statement_guard not in {"off", "reject"}:
            raise ValueError("HYBRID_STATEMENT_GUARD must be off|reject")
        # Validation is scored by Lean alone, at the budget the classic arms use, so
        # held-out numbers stay comparable across arms.
        self.lean_timeout_val = int(os.environ.get("LEAN_TIMEOUT_VAL", "60"))
        self.lean_retry_attempts_val = int(os.environ.get("LEAN_RETRY_ATTEMPTS_VAL", "2"))
        for name, value in (
            ("HYBRID_EVAL_CONTEXT_TOKENS", self.eval_context_tokens),
            ("HYBRID_FEEDBACK_MAX_TOKENS", self.feedback_max_tokens),
            ("HYBRID_EVAL_MAX_INFLIGHT", self.eval_max_inflight),
            ("HYBRID_EVAL_REQUEST_TIMEOUT_S", self.eval_request_timeout_s),
            ("HYBRID_GATE_TOP_LOGPROBS", self.gate_top_logprobs),
            ("LEAN_TIMEOUT_VAL", self.lean_timeout_val),
            ("LEAN_RETRY_ATTEMPTS_VAL", self.lean_retry_attempts_val),
        ):
            if value <= 0:
                raise ValueError(f"{name} must be positive")
        if self.eval_retries < 0:
            raise ValueError("HYBRID_EVAL_RETRIES must be >= 0")

        # Served model names: vLLM registers the model under the path it was launched
        # with, which is the configured model_path for a local checkpoint.
        self.feedback_model_name = os.environ.get("HYBRID_FEEDBACK_MODEL_NAME") or _cfg_get(
            config, "reward", "reward_model", "model_path", default=""
        )
        self.gate_model_name = os.environ.get("HYBRID_GATE_MODEL_NAME") or _cfg_get(
            config, "reward", "reward_model", "extra_models", "gate", "model_path", default=""
        )
        self.feedback_address = addresses.get("primary")
        self.gate_address = addresses.get("gate")
        needs_gate = self.eval_mode in {"cascade", "gate"}
        needs_feedback = self.eval_mode in {"cascade", "feedback"}
        # Fail at construction, not at optimizer step 1: by then Ray, vLLM and the Lean
        # pool are all up.
        if needs_gate and not (self.gate_address and self.gate_model_name):
            raise ValueError(
                "HYBRID_EVAL_MODE=%s needs the gate model: set reward.reward_model."
                "extra_models.gate.model_path and make sure its router address arrives "
                "as reward_router_addresses['gate'] (got address=%r, name=%r)"
                % (self.eval_mode, self.gate_address, self.gate_model_name)
            )
        if needs_feedback and not (self.feedback_address and self.feedback_model_name):
            raise ValueError(
                "HYBRID_EVAL_MODE=%s needs the feedback model: set reward.reward_model."
                "model_path and reward.reward_model.enable=True (got address=%r, name=%r)"
                % (self.eval_mode, self.feedback_address, self.feedback_model_name)
            )
        # Tokenizers are loaded lazily (and are injectable for tests): the gate prompt is
        # bounded in the gate's own tokens, the feedback budget in the feedback model's.
        self._gate_tokenizer = None
        self._feedback_tokenizer = reward_model_tokenizer
        self._gate_label_keys: tuple[tuple[str, ...], tuple[str, ...]] | None = None
        self._session = None
        self._session_loop = None
        self._cutoff_event = threading.Event()
        self._last_batch_summary: dict[str, Any] = {}
        print(
            f"[lean_reward_hybrid] mode={self.eval_mode} gate_threshold={self.gate_threshold} "
            f"cutoff={self.cutoff_mode} stop={self.lean_stop} grace={self.lean_grace_s}s source={self.eval_source} "
            f"fill_timeouts={self.fill_timeouts} val_evaluate={self.val_evaluate} "
            f"train LEAN_TIMEOUT={self.lean_timeout}/{self.lean_retry_attempts} "
            f"val LEAN_TIMEOUT={self.lean_timeout_val}/{self.lean_retry_attempts_val}",
            flush=True,
        )

    # ------------------------------------------------------------------
    # Cutoff hook consulted by LeanRewardManager._verify
    # ------------------------------------------------------------------

    def _lean_cutoff_active(self) -> bool:
        return self._cutoff_event.is_set()

    def _create_lean_pool(self, config):
        return CancellableLeanServerPool(
            config, num_workers=self.lean_num_workers,
            max_total_memory=self.lean_max_total_memory,
            max_process_memory=self.lean_max_process_memory,
        )

    def _run_lean_command(self, cmd, timeout):
        if self._lean_cutoff_active():
            raise LeanCutoffError("evaluator completed before Lean command started")
        # Drain mode cuts only the queue. Validation's token is never set on
        # evaluator completion; it is used only if the entire batch is aborted.
        event = self._cutoff_event if self.lean_stop == "cancel" else None
        return self._get_pool().run(cmd, timeout=timeout, cancel_event=event)

    def _stop_lean_batch(self) -> int:
        self._cutoff_event.set()
        if self.lean_stop == "cancel" and self._batch_pool is not None:
            return self._batch_pool.cancel(self._cutoff_event)
        return 0

    def _run_with_retries(self, cmd, timeout, *, phase="setup"):
        # The base manager budgets setup/context calls at 2x LEAN_TIMEOUT. Keep
        # each explicit command within the short training budget as well.
        if not self._batch_validate:
            timeout = min(timeout, self.lean_timeout)
        return super()._run_with_retries(cmd, timeout, phase=phase)

    # ------------------------------------------------------------------
    # Tokenizers and HTTP
    # ------------------------------------------------------------------

    def _load_tokenizer(self, path: str):
        from verl.utils import hf_tokenizer

        return hf_tokenizer(path, trust_remote_code=True)

    def _gate_tok(self):
        if self._gate_tokenizer is None:
            self._gate_tokenizer = self._load_tokenizer(self.gate_model_name)
        return self._gate_tokenizer

    def _feedback_tok(self):
        if self._feedback_tokenizer is None:
            self._feedback_tokenizer = self._load_tokenizer(self.feedback_model_name)
        return self._feedback_tokenizer

    def _gate_keys(self) -> tuple[tuple[str, ...], tuple[str, ...]]:
        """The strings vLLM may use for the two label tokens in a top-logprob table."""
        if self._gate_label_keys is None:
            tok = self._gate_tok()
            true_id, false_id = verdict_token_ids(tok)

            def variants(token_id: int) -> tuple[str, ...]:
                keys = []
                for fn in (
                    lambda i: tok.decode([i], skip_special_tokens=False),
                    lambda i: tok.convert_ids_to_tokens([i])[0],
                ):
                    try:
                        value = fn(token_id)
                    except Exception:
                        continue
                    if isinstance(value, str) and value and value not in keys:
                        keys.append(value)
                keys.append(f"token_id:{token_id}")
                return tuple(keys)

            self._gate_label_keys = (variants(true_id), variants(false_id))
        return self._gate_label_keys

    async def _http_session(self):
        import aiohttp

        loop = asyncio.get_running_loop()
        if self._session is None or self._session.closed or self._session_loop is not loop:
            self._session = aiohttp.ClientSession(
                timeout=aiohttp.ClientTimeout(total=self.eval_request_timeout_s),
                connector=aiohttp.TCPConnector(limit=self.eval_max_inflight),
            )
            self._session_loop = loop
        return self._session

    async def _post_json(self, address: str, endpoint: str, payload: dict) -> dict:
        """POST to a reward-model router. 4xx is final (a malformed request will not
        become valid by retrying); connection errors and 5xx are retried briefly."""
        url = f"http://{address}/{endpoint}"
        last: Exception | None = None
        for attempt in range(self.eval_retries + 1):
            try:
                session = await self._http_session()
                async with session.post(url, json=payload) as resp:
                    if 400 <= resp.status < 500:
                        text = await resp.text()
                        raise EvaluatorRequestError(f"HTTP {resp.status} from {url}: {text[:400]}")
                    resp.raise_for_status()
                    return await resp.json(content_type=None)
            except EvaluatorRequestError:
                raise
            except Exception as exc:  # noqa: BLE001 - network layer, retried
                last = exc
                if attempt < self.eval_retries:
                    await asyncio.sleep(min(2.0**attempt, 10.0))
        raise EvaluatorRequestError(f"{url}: {last!r}")

    # ------------------------------------------------------------------
    # The two evaluator stages
    # ------------------------------------------------------------------

    async def _gate_probability(self, source: str) -> tuple[float, bool]:
        prompt = make_bounded_prompt(
            source, self._gate_tok(), cutoff_len=self.eval_context_tokens
        ).text
        payload = {
            "model": self.gate_model_name,
            "prompt": prompt,
            "add_special_tokens": False,
            "max_tokens": 1,
            # Sampling settings do not matter for the verdict -- only the logprob table
            # at the first generated position is read -- but temperature 1 / top_p 1 /
            # no top_k keeps vLLM's *processed* logprobs equal to the raw distribution.
            "temperature": 1.0,
            "top_p": 1.0,
            "top_k": -1,
            "logprobs": self.gate_top_logprobs,
            "seed": 0,
        }
        out = await self._post_json(self.gate_address, "v1/completions", payload)
        choice = out["choices"][0]
        table = (choice.get("logprobs") or {}).get("top_logprobs") or []
        top = dict(table[0]) if table else {}
        true_keys, false_keys = self._gate_keys()
        return gate_probability_from_top_logprobs(top, true_keys, false_keys)

    async def _feedback_verdict(self, source: str) -> tuple[bool, str, int, str]:
        """(verdict, stage, generated_tokens, finish_reason) from the feedback model."""
        prompt = format_source(source)
        tok = self._feedback_tok()
        prompt_tokens = len(tok.encode(prompt, add_special_tokens=False))
        if prompt_tokens > self.eval_context_tokens - 9:
            # Paper rule: an input that does not fit the evaluator's context is invalid.
            return False, "too_long", -1, "too_long"
        max_tokens = max(1, min(self.feedback_max_tokens, self.eval_context_tokens - prompt_tokens - 8))
        payload = {
            "model": self.feedback_model_name,
            "prompt": prompt,
            "add_special_tokens": False,
            "max_tokens": max_tokens,
            "temperature": 0.0,
            "stop": list(VERDICT_STOPS),
            "include_stop_str_in_output": True,
            "seed": 0,
        }
        out = await self._post_json(self.feedback_address, "v1/completions", payload)
        choice = out["choices"][0]
        text = choice.get("text") or ""
        finish_reason = str(choice.get("finish_reason") or "")
        gen_tokens = int((out.get("usage") or {}).get("completion_tokens", -1))
        ok = feedback_prediction_is_valid(text, finish_reason)
        return ok, "feedback", gen_tokens, finish_reason

    async def _evaluate(self, source: str) -> EvalOutcome:
        started = perf_counter()
        try:
            gate_ran = False
            gate_prob = -1.0
            gate_pass = False
            both = True
            if self.eval_mode in {"cascade", "gate"}:
                gate_prob, both = await self._gate_probability(source)
                gate_ran = True
                gate_pass = gate_prob >= self.gate_threshold
                if self.eval_mode == "gate":
                    return EvalOutcome(
                        available=True, verdict=gate_pass, stage="gate_only",
                        gate_ran=True, gate_prob=gate_prob, gate_pass=gate_pass,
                        gate_both_present=both, latency_s=perf_counter() - started,
                    )
                if not gate_pass:
                    return EvalOutcome(
                        available=True, verdict=False, stage="gate_reject",
                        gate_ran=True, gate_prob=gate_prob, gate_pass=False,
                        gate_both_present=both, latency_s=perf_counter() - started,
                    )
            verdict, stage, gen_tokens, finish_reason = await self._feedback_verdict(source)
            if self.eval_mode == "feedback" and stage == "feedback":
                stage = "feedback_only"
            return EvalOutcome(
                available=True, verdict=verdict, stage=stage, gate_ran=gate_ran,
                gate_prob=gate_prob, gate_pass=gate_pass, gate_both_present=both,
                latency_s=perf_counter() - started, gen_tokens=gen_tokens,
                finish_reason=finish_reason,
            )
        except Exception as exc:  # noqa: BLE001 - the row falls back to Lean's own status
            return EvalOutcome(
                available=False, verdict=False, stage="error",
                latency_s=perf_counter() - started, error=f"{type(exc).__name__}: {exc}"[:300],
            )

    # ------------------------------------------------------------------
    # Merge rule
    # ------------------------------------------------------------------

    def _fillable(self, reward: RewardResult) -> bool:
        if reward.status in _INFRA_FILLABLE_STATUSES:
            return True
        return self.fill_timeouts and reward.status in _PRICED_TIMEOUT_STATUSES

    @staticmethod
    def _lean_definitive(reward: RewardResult) -> bool:
        return bool(reward.valid_reward) and reward.status not in _PRICED_TIMEOUT_STATUSES

    def _merge(
        self,
        precheck: PrecheckResult,
        reward: RewardResult,
        outcome: EvalOutcome | None,
        *,
        validate: bool,
    ) -> tuple[RewardResult, str]:
        """Decide the row's label. Returns (reward, label_source)."""
        if precheck.status is not None:
            return reward, "precheck"
        if validate or self._lean_definitive(reward):
            return reward, "lean"
        if not self._fillable(reward) or outcome is None or not outcome.available:
            return reward, "lean_unfilled"
        verdict = bool(outcome.verdict)
        if (
            verdict
            and self.statement_guard == "reject"
            and statement_text_match(precheck.lean_code, precheck.problem_lean, self._target_name(precheck)) != 1
        ):
            verdict = False
        filled = replace(
            reward,
            score=1.0 if verdict else 0.0,
            valid_reward=True,
            status="verified" if verdict else "invalid_proof",
            lean_error_kind="",
        )
        return filled, "evaluator"

    @staticmethod
    def _target_name(precheck: PrecheckResult) -> str:
        from training.grpo.lean_code_utils import _target_declaration_name

        return _target_declaration_name(precheck.problem_lean) or ""

    # ------------------------------------------------------------------
    # verl entry points
    # ------------------------------------------------------------------

    async def run_single(self, data: DataProto) -> dict:
        outputs = await self.run_batch(data)
        assert len(outputs) == 1
        return outputs[0]

    async def run_batch(self, data: DataProto) -> list[dict]:
        """Score one chunk of rollouts: Lean and the evaluator in parallel, one cutoff."""
        n = len(data)
        meta = getattr(data, "meta_info", None) or {}
        validate = bool(meta.get("validate", False))
        preps: list[PreparedItem] = list(
            await asyncio.gather(*[self._prepare_item(data[i]) for i in range(n)])
        )
        prechecks: list[PrecheckResult] = [
            self._precheck(p.response_str, p.question) for p in preps
        ]

        # Lean budget for this batch. Attributes are read by _verify at call time; the
        # batch is fully awaited before they are restored, so nothing interleaves.
        saved = (self.lean_timeout, self.lean_retry_attempts)
        self._batch_validate = validate
        if validate:
            self.lean_timeout, self.lean_retry_attempts = (
                self.lean_timeout_val, self.lean_retry_attempts_val,
            )
        self._cutoff_event = threading.Event()
        cutoff_enabled = self.cutoff_mode == "evaluator" and not validate
        lean_done = None
        pool_ready = None
        stopped_workers = 0
        stop_tail_s = 0.0
        try:
            executor = self._get_executor()
            # Usually eager init already did this. Complete any cold pool/header
            # bootstrap BEFORE the race so unleased warmup work cannot outlive the
            # cutoff. This is initialization cost, not evaluator-completion tail.
            pool_ready = self.loop.run_in_executor(executor, self._get_pool)
            self._batch_pool = await asyncio.shield(pool_ready)
            lean_start = perf_counter()
            lean_futures = [
                self.loop.run_in_executor(
                    executor, functools.partial(self._verify, p.response_str, p.uid, p.question)
                )
                for p in preps
            ]
            # An unexpected verifier exception must not make gather finish while
            # other threads are still running against this batch's cutoff token.
            lean_done = asyncio.gather(*lean_futures, return_exceptions=True)

            eval_rows = [
                i for i in range(n)
                if prechecks[i].status is None and (not validate or self.val_evaluate)
            ]
            outcomes: dict[int, EvalOutcome] = {}
            eval_start = perf_counter()
            if eval_rows:
                semaphore = asyncio.Semaphore(self.eval_max_inflight)

                async def one(i: int) -> tuple[int, EvalOutcome]:
                    source = (
                        prechecks[i].clean_lean_code
                        if self.eval_source == "clean"
                        else prechecks[i].execution_code
                    )
                    async with semaphore:
                        return i, await self._evaluate(source)

                for i, outcome in await asyncio.gather(*(one(i) for i in eval_rows)):
                    outcomes[i] = outcome
            eval_wall = perf_counter() - eval_start

            cutoff_s = -1.0
            # Completion ends the race even if some model requests failed. Those
            # rows keep completed Lean results or stay masked; an unavailable
            # prediction must not force the whole Lean queue to drain.
            if cutoff_enabled:
                if self.lean_grace_s > 0:
                    await asyncio.sleep(self.lean_grace_s)
                stop_start = perf_counter()
                stopped_workers = self._stop_lean_batch()
                cutoff_s = perf_counter() - lean_start
            rewards: list[RewardResult] = list(await asyncio.shield(lean_done))
            for reward in rewards:
                if isinstance(reward, BaseException):
                    raise reward
            lean_wall = perf_counter() - lean_start
            if cutoff_enabled:
                stop_tail_s = perf_counter() - stop_start
        except BaseException:
            self._stop_lean_batch()
            if pool_ready is not None:
                await asyncio.shield(pool_ready)
            if lean_done is not None:
                # Cancelling an asyncio Future does not stop its executor thread.
                # Drain owned work before restoring budgets or clearing the flag.
                await asyncio.shield(lean_done)
            raise
        finally:
            self.lean_timeout, self.lean_retry_attempts = saved
            self._batch_validate = True
            self._cutoff_event = threading.Event()
            self._batch_pool = None

        results = []
        for i in range(n):
            precheck, reward, outcome = prechecks[i], rewards[i], outcomes.get(i)
            merged, source = self._merge(precheck, reward, outcome, validate=validate)
            reached_lean = precheck.status is None
            definitive = reached_lean and self._lean_definitive(reward)
            available = outcome is not None and outcome.available
            oc = outcome or EvalOutcome(available=False, verdict=False, stage="none")
            stmt = (
                statement_text_match(precheck.lean_code, precheck.problem_lean, self._target_name(precheck))
                if reached_lean else -1
            )
            extra = {
                "lean_status_raw": reward.status,
                "hybrid_label_source": source,
                "hybrid_validate": float(validate),
                "hybrid_lean_definitive": float(definitive),
                "hybrid_lean_positive": float(reward.status == "verified"),
                "hybrid_lean_cutoff": float(reward.status == "lean_cutoff"),
                "hybrid_filled": float(source == "evaluator"),
                "hybrid_eval_ran": float(outcome is not None),
                "hybrid_eval_available": float(available),
                "hybrid_eval_verdict": float(available and oc.verdict),
                "hybrid_eval_comparable": float(definitive and available),
                "hybrid_eval_stage": oc.stage,
                "hybrid_eval_gate_ran": float(oc.gate_ran),
                "hybrid_eval_gate_pass": float(oc.gate_pass),
                "hybrid_eval_gate_prob": float(oc.gate_prob),
                "hybrid_eval_gate_both_present": float(oc.gate_both_present),
                "hybrid_eval_latency_s": float(oc.latency_s),
                "hybrid_eval_gen_tokens": int(oc.gen_tokens),
                "hybrid_eval_finish_reason": oc.finish_reason,
                "hybrid_eval_error": oc.error,
                "hybrid_eval_wall_s": float(eval_wall),
                "hybrid_lean_cutoff_s": float(cutoff_s),
                "hybrid_lean_wall_s": float(lean_wall),
                "hybrid_lean_stop_tail_s": float(stop_tail_s),
                "hybrid_lean_stopped_workers": int(stopped_workers),
                "hybrid_statement_text_match": int(stmt),
            }
            results.append(
                self._finalize(preps[i], merged, extra_info=extra, extra_record=extra)
            )
        outputs = list(await asyncio.gather(*results))

        summary = {
            "rows": n,
            "validate": validate,
            "reached_lean": sum(1 for p in prechecks if p.status is None),
            "lean_definitive": sum(1 for i in range(n) if prechecks[i].status is None and self._lean_definitive(rewards[i])),
            "lean_cutoff": sum(1 for r in rewards if r.status == "lean_cutoff"),
            "lean_timeouts": sum(1 for r in rewards if r.status in _PRICED_TIMEOUT_STATUSES),
            "eval_available": sum(1 for o in outcomes.values() if o.available),
            "eval_errors": sum(1 for o in outcomes.values() if not o.available),
            "filled": sum(1 for o in outputs if o["reward_extra_info"]["hybrid_filled"] > 0.5),
            "eval_wall_s": round(eval_wall, 1),
            "lean_cutoff_s": round(cutoff_s, 1),
            "lean_wall_s": round(lean_wall, 1),
            "lean_stop_tail_s": round(stop_tail_s, 3),
            "lean_stopped_workers": stopped_workers,
        }
        self._last_batch_summary = summary
        print(f"[lean_reward_hybrid] {json.dumps(summary)}", flush=True)
        return outputs
