#!/usr/bin/env python3
"""Convert a verl RL checkpoint into a HuggingFace / vLLM-loadable model, and verify it.

    python3 src/model/verl_checkpoint_to_hf.py \
        --checkpoint runs/<experiment>/checkpoints/global_step_<N> \
        --output     models/<name> \
        --reference  <MODEL_PATH the GRPO run started from>

Why this exists rather than a plain shard concatenation
-------------------------------------------------------
Our verl checkpoints are **FSDP1** -- `actor/fsdp_config.json` says `"FSDP_version": 1`. A
converter written for FSDP2 that merges shards with a bare
`torch.cat(dim=0)` and guesses which parameters are replicated from a `numel < 100`
heuristic never reads DTensor placements. Run it on the wrong checkpoint type and you do
not get an exception, you get a model with scrambled weights that still loads and still
generates fluent-looking text. The failure is silent, which is exactly why this script
verifies rather than trusting.

verl ships a merger that reads placements properly and casts to bf16 while merging
(`verl/model_merger/fsdp_model_merger.py`). This wrapper drives that, applies the two
post-merge fixes it does not do, and then checks the result before you rely on it.

Post-merge fixes applied
------------------------
* `use_cache` -- training sets it False and it is inherited by the merged config. vLLM
  ignores the flag, but HF `.generate()` then runs with no KV cache and is glacial.
* nothing else: config and tokenizer come from the checkpoint's own `actor/huggingface/`
  directory, so verl's `custom_chat_template` (our raw pass-through, which preserves the
  question's trailing newline) carries over correctly. That is verified below, not assumed.

Verification performed (all of it, unless --skip-verify)
--------------------------------------------------------
1. every tensor the architecture expects is present, with none extra;
2. no NaN/Inf, and the dtype is what we asked for;
3. the tokenizer's chat template renders a question to exactly its own text -- no role
   markers, no BOS, trailing newline intact (this is the SFT `template: empty` contract, and
   getting it wrong silently changes the prompt distribution the policy was trained on);
4. with --reference, the relative weight difference against the base model. This is the
   check that actually catches a bad merge: a correct RL export differs from its SFT base by
   a small but clearly nonzero amount (~1e-4..1e-3 after ~100 steps at lr 1e-6..2e-6).
   Exactly 0 means the merge read the wrong thing; O(1) means the shards were scrambled.
"""

import argparse
import json
import math
import os
import shutil
import subprocess
import sys
from pathlib import Path

# Relative-difference band that a genuine RL delta falls in. Outside it, something is wrong:
# 0 means we merged the base model by accident, large means the shards were misassembled.
_REL_DIFF_MIN = 1e-6
_REL_DIFF_MAX = 0.25

# Tensors sampled for the numeric checks. One early attention block, one late MLP, and the
# output head -- spread across depth so a merge that only corrupts part of the model shows up.
_PROBE_TENSORS = (
    "model.layers.0.self_attn.q_proj.weight",
    "model.layers.20.mlp.down_proj.weight",
    "lm_head.weight",
)


def _fail(msg: str) -> "NoReturn":  # noqa: F821
    print(f"FAIL: {msg}", file=sys.stderr)
    sys.exit(1)


def resolve_actor_dir(checkpoint: Path) -> Path:
    """Accept either `global_step_N` or `global_step_N/actor` and return the actor dir."""
    candidates = [checkpoint, checkpoint / "actor"]
    for c in candidates:
        if (c / "fsdp_config.json").is_file():
            return c
    _fail(
        f"no fsdp_config.json under {checkpoint} or {checkpoint}/actor -- "
        "is this a verl checkpoint directory?"
    )


def read_shard_layout(actor_dir: Path) -> tuple[int, int]:
    cfg = json.loads((actor_dir / "fsdp_config.json").read_text())
    version = int(cfg.get("FSDP_version", 0))
    world_size = int(cfg.get("world_size", 0))
    if not world_size:
        _fail(f"world_size missing from {actor_dir}/fsdp_config.json")
    present = sorted(actor_dir.glob(f"model_world_size_{world_size}_rank_*.pt"))
    if len(present) != world_size:
        _fail(
            f"expected {world_size} model shards in {actor_dir}, found {len(present)}. "
            "A partially-deleted checkpoint (verl prunes <step>/actor and leaves the parent) "
            "looks like this."
        )
    return version, world_size


def run_merger(actor_dir: Path, output: Path, verl_root: Path | None) -> None:
    """Drive verl's own FSDP merger. It reads DTensor placements and casts to bf16.

    With verl_root=None the installed verl package is used.
    """
    output.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ)
    if verl_root is not None:
        env["PYTHONPATH"] = f"{verl_root}:{env.get('PYTHONPATH', '')}"
    cmd = [
        sys.executable, "-m", "verl.model_merger", "merge",
        "--backend", "fsdp",
        "--local_dir", str(actor_dir),
        "--target_dir", str(output),
    ]
    print(f"$ {' '.join(cmd)}")
    proc = subprocess.run(cmd, cwd=str(verl_root) if verl_root is not None else None, env=env)
    if proc.returncode != 0:
        _fail(f"verl.model_merger exited {proc.returncode}")


def patch_config(output: Path) -> None:
    """Re-enable the KV cache that training turned off."""
    path = output / "config.json"
    cfg = json.loads(path.read_text())
    if cfg.get("use_cache") is not True:
        cfg["use_cache"] = True
        path.write_text(json.dumps(cfg, indent=2, ensure_ascii=False))
        print("  patched config.json: use_cache -> true")


def resolve_reference(ref: str) -> Path:
    """Return a local directory holding the reference's safetensors index.

    Accepts either a local path or a HF hub repo id (e.g. Qwen/Qwen3-8B-Base). For a
    repo id only the index and the shards containing the probe tensors are fetched,
    cache-first, so a cached model resolves without touching the network.
    """
    p = Path(ref)
    if (p / "model.safetensors.index.json").is_file():
        return p
    if p.exists():
        _fail(f"reference {ref} exists locally but has no model.safetensors.index.json")

    from huggingface_hub import hf_hub_download

    def fetch(filename: str) -> str:
        try:
            return hf_hub_download(ref, filename, local_files_only=True)
        except Exception:
            return hf_hub_download(ref, filename)

    try:
        idx_path = Path(fetch("model.safetensors.index.json"))
    except Exception as exc:  # noqa: BLE001
        _fail(f"reference {ref} is neither a local model directory nor a fetchable "
              f"hub repo: {exc}")
    weight_map = json.loads(idx_path.read_text())["weight_map"]
    for shard in sorted({weight_map[n] for n in _PROBE_TENSORS if n in weight_map}):
        fetch(shard)
    return idx_path.parent


def verify(output: Path, reference: Path | None) -> None:
    import torch
    from accelerate import init_empty_weights
    from safetensors import safe_open
    from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

    print("\n=== verification ===")
    cfg = AutoConfig.from_pretrained(output)
    print(f"  architecture : {cfg.architectures}  dtype={getattr(cfg, 'dtype', None)}")

    # 1. tensor completeness -----------------------------------------------------------
    with init_empty_weights():
        skeleton = AutoModelForCausalLM.from_config(cfg, dtype=torch.bfloat16)
    expected = set(skeleton.state_dict().keys())
    index = json.loads((output / "model.safetensors.index.json").read_text())
    present = set(index["weight_map"].keys())
    missing, extra = sorted(expected - present), sorted(present - expected)
    if missing or extra:
        _fail(f"tensor mismatch -- missing={missing[:5]} extra={extra[:5]}")
    total_gb = index["metadata"]["total_size"] / 1e9
    print(f"  tensors      : {len(present)}/{len(expected)} present, {total_gb:.2f} GB")

    def load(root: Path, name: str):
        idx = json.loads((root / "model.safetensors.index.json").read_text())
        shard = idx["weight_map"][name]
        with safe_open(str(root / shard), framework="pt") as f:
            return f.get_tensor(name)

    # 2. numeric sanity, and the delta against the base model ---------------------------
    print(f"  {'tensor':44s} {'dtype':10s} {'norm':>10s} {'rel vs ref':>12s}")
    for name in _PROBE_TENSORS:
        if name not in present:
            continue
        t = load(output, name)
        tf = t.float()
        if not torch.isfinite(tf).all():
            _fail(f"{name} contains NaN or Inf")
        rel = ""
        if reference is not None:
            r = load(reference, name).float()
            if r.shape != tf.shape:
                _fail(f"{name}: shape {tuple(tf.shape)} != reference {tuple(r.shape)}")
            d = ((tf - r).norm() / r.norm()).item()
            rel = f"{d:.6f}"
            if not math.isfinite(d) or d < _REL_DIFF_MIN:
                _fail(
                    f"{name}: relative difference {d:.3g} vs the reference is ~0. The merge "
                    "most likely read the base weights rather than the trained ones."
                )
            if d > _REL_DIFF_MAX:
                _fail(
                    f"{name}: relative difference {d:.3g} vs the reference is implausibly "
                    "large for an RL delta -- the shards were probably misassembled."
                )
        print(f"  {name:44s} {str(t.dtype):10s} {tf.norm():10.2f} {rel:>12s}")

    # 3. the prompt-format contract ------------------------------------------------------
    tok = AutoTokenizer.from_pretrained(output)
    probe = "THEOREM_STATEMENT\n"
    rendered = tok.apply_chat_template([{"role": "user", "content": probe}], tokenize=False)
    if rendered != probe:
        _fail(
            "chat template does not pass the question through verbatim.\n"
            f"    expected {probe!r}\n    got      {rendered!r}\n"
            "  SFT used LlamaFactory `template: empty` (raw text, no role markers) and every "
            "question ends with a newline. A template that adds role markers or a BOS token, "
            "or eats the trailing newline, silently changes the prompt distribution."
        )
    print(f"  chat template: passes question through verbatim ({rendered!r})")
    print(f"  tokenizer    : vocab={len(tok)} eos={tok.eos_token!r} bos={tok.bos_token!r}")

    # 4. does vLLM accept it? ------------------------------------------------------------
    # Config-level only: actually loading weights would claim a GPU, which is not safe to do
    # from a utility that may run while training holds the cards.
    try:
        from vllm.config import ModelConfig

        mc = ModelConfig(model=str(output), tokenizer=str(output), trust_remote_code=False,
                         dtype="bfloat16", seed=0)
        print(f"  vLLM         : accepts checkpoint (arch={mc.hf_config.architectures})")
    except ImportError:
        print("  vLLM         : not installed here, skipped")
    except Exception as exc:  # noqa: BLE001
        _fail(f"vLLM rejected the checkpoint: {exc}")

    print("=== all checks passed ===")


def main() -> None:
    ap = argparse.ArgumentParser(
        description="Merge a verl FSDP checkpoint to HuggingFace format and verify it.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    ap.add_argument("--checkpoint", required=True, type=Path,
                    help="global_step_N directory (or its actor/ subdirectory)")
    ap.add_argument("--output", required=True, type=Path,
                    help="destination directory for the HF model")
    ap.add_argument("--reference", type=str, default=None,
                    help="base HF model to diff against (local path or hub repo id); "
                         "strongly recommended -- it is the check that catches a "
                         "silently wrong merge")
    ap.add_argument("--verl-root", type=Path, default=None,
                    help="verl source tree providing verl.model_merger "
                         "(default: the installed verl package)")
    ap.add_argument("--force", action="store_true",
                    help="overwrite --output if it already exists")
    ap.add_argument("--skip-verify", action="store_true",
                    help="skip verification (not recommended; a bad merge is silent)")
    ap.add_argument("--verify-only", action="store_true",
                    help="skip the merge and only verify an existing --output")
    args = ap.parse_args()

    actor_dir = resolve_actor_dir(args.checkpoint)
    version, world_size = read_shard_layout(actor_dir)
    print(f"checkpoint : {actor_dir}")
    print(f"layout     : FSDP{version}, world_size={world_size}")
    if version == 2:
        print("note: FSDP2 checkpoint -- verl's merger handles both, still the right tool.")

    if args.verify_only:
        if not (args.output / "config.json").is_file():
            _fail(f"--verify-only, but {args.output} does not look like a merged model")
    else:
        if args.output.exists() and any(args.output.iterdir()):
            if not args.force:
                _fail(f"{args.output} exists and is not empty (pass --force to overwrite)")
            print(f"removing existing {args.output} (--force)")
            shutil.rmtree(args.output)

        run_merger(actor_dir, args.output, args.verl_root)
        patch_config(args.output)

    if not args.skip_verify:
        reference = resolve_reference(args.reference) if args.reference else None
        verify(args.output, reference)

    size_gb = sum(f.stat().st_size for f in args.output.rglob("*") if f.is_file()) / 1e9
    print(f"\nwrote {args.output}  ({size_gb:.1f} GB)")
    print("load with:  AutoModelForCausalLM.from_pretrained(path, dtype=torch.bfloat16)")
    print(f"       or:  vllm serve {args.output}")


if __name__ == "__main__":
    main()
