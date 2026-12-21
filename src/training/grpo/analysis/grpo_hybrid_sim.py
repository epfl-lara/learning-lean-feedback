#!/usr/bin/env python3
"""Simulate the hybrid reward protocol: race the learned evaluator against Lean.

The proposed GRPO step: after generation, the GPUs load the learned evaluator
and score all rollouts while real Lean verification keeps running on the CPU
pool. When the evaluator finishes (wall T_m), Lean is stopped; rollouts Lean
already finished keep their exact verdicts, and the evaluator's verdicts fill
in the rest (including would-be timeouts). The reward phase then costs T_m
instead of the full Lean wall.

The rollout dumps record every Lean request's start/finish timestamps, so this
is simulable exactly: at cutoff t after the reward phase starts, a rollout is
Lean-labelled iff its request finished by t with a definite outcome. Hybrid
label accuracy is evaluated against the eventual full-Lean ground truth on the
rollouts that have one; rollouts whose ground truth is censored (Lean timeout)
have no reference and are reported as model-filled coverage instead.

Reads per-row model verdicts from grpo_step_timing / grpo_cascade_timing
worker outputs (the sampled 512 rollouts per step).

The saved GRPO training rollouts these scripts read (one <step>.jsonl per step,
written to trainer.rollout_data_dir by the GRPO launchers) are not released;
--rollouts-dir must point at rollouts of your own run.
"""

from __future__ import annotations

import argparse
import glob
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
import sys
sys.path.insert(0, str(HERE))
from grpo_step_timing import load_step  # noqa: E402

CENSORED = {"lean_timeout", "lean_infra_failed", "no_lean_code"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--workers", nargs="+", required=True,
                        help="Worker output globs (per-row verdicts).")
    parser.add_argument("--rollouts-dir", type=Path, required=True,
                        help="Directory of saved GRPO rollouts, <step>.jsonl (not released).")
    parser.add_argument("--cutoffs", type=float, nargs="+",
                        default=[30, 60, 90, 120, 180, 300])
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    workers = []
    for pattern in args.workers:
        for path in sorted(glob.glob(pattern)):
            workers.append(json.load(open(path)))

    verdicts: dict[int, dict[int, bool]] = {}
    model_walls: dict[int, list[float]] = {}
    for w in workers:
        for s in w["steps"]:
            step = s["step"]
            model_walls.setdefault(step, []).append(s["wall_seconds"])
            for e in s.get("per_row", []):
                verdicts.setdefault(step, {})[e["index"]] = bool(e["verdict"])

    report = {"per_step": {}, "cutoff_curve": {}}
    curve: dict[float, list[float]] = {t: [] for t in args.cutoffs}
    curve_cov: dict[float, list[float]] = {t: [] for t in args.cutoffs}
    for step, vmap in sorted(verdicts.items()):
        rows = load_step(args, step)
        phase_start = min(r["reward_request_started_unix_ns"] for r in rows)
        sampled = sorted(vmap)
        finish = np.array([(rows[i]["reward_request_finished_unix_ns"] - phase_start) / 1e9
                           for i in sampled])
        status = [rows[i]["lean_status"] for i in sampled]
        truth = np.array([rows[i].get("lean_verified", 0.0) > 0.5 for i in sampled])
        labeled = np.array([st not in CENSORED for st in status])
        model = np.array([vmap[i] for i in sampled])

        t_model = max(model_walls[step])
        entry = {"model_wall_seconds": t_model, "sampled": len(sampled)}
        for name, t in [("at_model_wall", t_model)] + [(f"at_{c:.0f}s", c) for c in args.cutoffs]:
            lean_done = (finish <= t) & labeled       # definite Lean verdict in time
            hybrid = np.where(lean_done, truth, model) # Lean verdict wins where present
            scoreable = labeled                        # rows with eventual ground truth
            accuracy = float((hybrid[scoreable] == truth[scoreable]).mean())
            stats = {
                "lean_labelled_fraction": float(lean_done.mean()),
                "model_filled_fraction": float(1 - lean_done.mean()),
                "hybrid_accuracy_vs_full_lean": accuracy,
            }
            entry[name] = stats
            if name != "at_model_wall":
                curve[t].append(accuracy)
                curve_cov[t].append(float(lean_done.mean()))
        report["per_step"][step] = entry
        m = entry["at_model_wall"]
        print(f"step {step}: model wall {t_model:.0f}s -> Lean labels "
              f"{100*m['lean_labelled_fraction']:.1f}%, model fills "
              f"{100*m['model_filled_fraction']:.1f}%, hybrid accuracy "
              f"{m['hybrid_accuracy_vs_full_lean']:.4f}")

    for t in args.cutoffs:
        if curve[t]:
            report["cutoff_curve"][f"{t:.0f}s"] = {
                "hybrid_accuracy_mean": float(np.mean(curve[t])),
                "lean_labelled_mean": float(np.mean(curve_cov[t])),
            }
            print(f"cutoff {t:5.0f}s: Lean labels {100*np.mean(curve_cov[t]):5.1f}%  "
                  f"hybrid accuracy {np.mean(curve[t]):.4f}")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
