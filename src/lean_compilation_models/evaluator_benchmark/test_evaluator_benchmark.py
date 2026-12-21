"""CPU-only tests for the benchmark scripts on synthetic data (no models, no Lean).

    python3 -m pytest -q src/lean_compilation_models/evaluator_benchmark/test_evaluator_benchmark.py
"""

from __future__ import annotations

import hashlib
import itertools
import json
import re
import sys
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import bootstrap_ci  # noqa: E402
import budgeted_replay  # noqa: E402
import build_feedback_sample  # noqa: E402
import cascade_sample_audit  # noqa: E402
import fetch_benchmark  # noqa: E402
import merge_predictions  # noqa: E402
import per_prover_table  # noqa: E402
import score_feedback_quality  # noqa: E402
import version_agreement  # noqa: E402

PROVERS = ["A/prover-a", "B/prover-b", "C/prover-c"]


def build_schema_columns() -> list[str]:
    """Column names of build_benchmark.SCHEMA (the module itself needs lean_interact)."""
    text = (HERE / "build_benchmark.py").read_text(encoding="utf-8")
    block = text[text.index("SCHEMA = pa.schema("):]
    return re.findall(r'pa\.field\("(\w+)"', block[: block.index("\n)\n")])


def sha(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def write_benchmark(path: Path, rows_per_cell: int = 420) -> list[dict]:
    """Six prover-label cells; buckets cycle 0-11, so 10/12 of each cell is in buckets 0-9."""
    rows = []
    for index in range(rows_per_cell * 6):
        prover, label = PROVERS[index % 3], (index // 3) % 2
        source = f"theorem t{index} : True := by trivial -- {prover} {label}"
        rows.append({
            "run_id": f"{prover}_run", "benchmark": "minif2f" if index % 5 else "proofnet",
            "prover_model": prover, "lean_version": "v4.15.0", "problem": f"p{index % 40}",
            "sample_id": index, "candidate_index": index, "source": source, "label": label,
            "status": "passed" if label else "failed", "error_kind": None,
            "source_chars": len(source), "source_sha256": sha(source), "bucket": (index // 6) % 12,
        })
    pq.write_table(pa.Table.from_pylist(rows), path)
    return rows


def run_main(module, monkeypatch, *argv: str) -> None:
    monkeypatch.setattr(sys, "argv", [module.__name__, *argv])
    module.main()


def test_fetch_adds_the_columns_build_benchmark_derives():
    sources = ["theorem a : True := trivial", "import Mathlib\n\ntheorem b : 1 = 1 := rfl"]
    released = {name: [None, None] for name in fetch_benchmark.RELEASED_COLUMNS}
    released.update(source=sources, label=[1, 0])
    table = fetch_benchmark.add_derived_columns(pa.table(released))
    assert table.column_names == build_schema_columns()
    assert table.column("source_chars").to_pylist() == [len(s) for s in sources]
    assert table.column("source_sha256").to_pylist() == [sha(s) for s in sources]
    assert table.column("bucket").to_pylist() == [int(sha(s)[:4], 16) % 100 for s in sources]
    assert table.schema.field("bucket").type == pa.int16()


def test_merge_predictions_parses_pieces_and_stitches_bucket_ranges(tmp_path, monkeypatch):
    parse = merge_predictions.parse_piece
    assert parse("gate=runs/a.npy") == ("gate", Path("runs/a.npy"), 0, 99)
    assert parse("fb=b.npy:5-9") == ("fb", Path("b.npy"), 5, 9)
    assert parse("fb=b.npy:3") == ("fb", Path("b.npy"), 3, 3)
    with pytest.raises(Exception):
        parse("no-name.npy")

    buckets = np.array([0, 7, 3, 42, 5, 99])
    pq.write_table(pa.table({"bucket": buckets}), tmp_path / "bench.parquet")
    low = np.flatnonzero(buckets <= 4)
    np.save(tmp_path / "low.npy", low / 10.0)
    np.save(tmp_path / "high.npy", np.flatnonzero(buckets >= 5) / 10.0)
    run_main(merge_predictions, monkeypatch, "--data", str(tmp_path / "bench.parquet"),
             "--output", str(tmp_path / "out.npz"),
             "--piece", f"gate={tmp_path / 'low.npy'}:0-4",
             "--piece", f"gate={tmp_path / 'high.npy'}:5-99")
    np.testing.assert_allclose(np.load(tmp_path / "out.npz")["gate"], np.arange(6) / 10.0)


def test_metric_block_and_auroc_match_their_definitions():
    rng = np.random.default_rng(0)
    labels = rng.integers(0, 2, 400)
    accepts = rng.random(400) < 0.3 + 0.4 * labels
    block = per_prover_table.metric_block(labels, accepts)
    tp, fp = np.sum(accepts & (labels == 1)), np.sum(accepts & (labels == 0))
    fn, tn = np.sum(~accepts & (labels == 1)), np.sum(~accepts & (labels == 0))
    assert block["accuracy"] == pytest.approx((tp + tn) / 400)
    assert block["macro_f1"] == pytest.approx((2 * tp / (2 * tp + fp + fn) + 2 * tn / (2 * tn + fn + fp)) / 2)
    assert block["mcc"] == pytest.approx(np.corrcoef(labels, accepts)[0, 1])
    assert block["fpr"] == pytest.approx(fp / (fp + tn))

    scores = np.round(rng.random(400) * 0.5 + 0.3 * labels, 1)  # many ties
    pairs = [(1.0 if v > i else 0.5 if v == i else 0.0)
             for v in scores[labels == 1] for i in scores[labels == 0]]
    assert per_prover_table.auroc(labels, scores) == pytest.approx(np.mean(pairs))


def test_configurations_use_four_of_five_votes_and_both_cascade_stages():
    votes = np.array([[1, 1, 1, 0, 0], [1, 1, 1, 1, 0], [1, 1, 1, 1, 1]], dtype=float)
    preds = {"gate": np.array([0.9, 0.9, 0.4]), "feedback": np.array([1.0, 0.0, 1.0]),
             "feedback_sc": votes.mean(axis=1)}
    configs = per_prover_table.configurations(preds, extra_gate_thresholds=[0.95])
    assert configs["Feedback 4B, SC"].tolist() == [False, True, True]
    assert configs["Cascade"].tolist() == [True, False, False]
    assert configs["Cascade, SC feedback stage"].tolist() == [False, True, False]
    assert configs["Cascade, gate @0.95"].tolist() == [False, False, False]


def test_load_refuses_partial_predictions(tmp_path):
    pq.write_table(pa.table({"label": [1, 0], "prover_model": ["a", "a"],
                             "benchmark": ["m", "m"], "problem": ["x", "y"]}), tmp_path / "b.parquet")
    np.savez(tmp_path / "p.npz", gate=np.array([0.2, np.nan]), feedback=np.array([1.0, 0.0]))
    with pytest.raises(SystemExit):
        per_prover_table.load(tmp_path / "b.parquet", tmp_path / "p.npz")


def test_bootstrap_resamples_problem_groups_with_shared_draws():
    groups = bootstrap_ci.group_index(["minif2f", "minif2f", "proofnet", "proofnet"], ["p", "p", "p", "q"])
    assert groups.tolist()[0] == groups.tolist()[1] and len(set(groups.tolist())) == 3
    rng = np.random.default_rng(1)
    groups = rng.integers(0, 50, 1000)
    correct = rng.random(1000) < 0.8
    samples = bootstrap_ci.bootstrap(groups, {"a": correct, "b": correct.copy()}, 500, 42)
    assert samples["a"].shape == (500,)
    np.testing.assert_array_equal(samples["a"], samples["b"])  # paired: identical draws
    again = bootstrap_ci.bootstrap(groups, {"a": correct}, 500, 42)
    np.testing.assert_array_equal(samples["a"], again["a"])
    low, high = bootstrap_ci.interval(samples["a"])
    assert low <= correct.mean() <= high


@pytest.mark.parametrize("n,v,k", [(5, 1, 1), (6, 2, 2), (7, 3, 4), (4, 4, 1), (3, 1, 5), (5, 0, 2)])
def test_expected_random_coverage_matches_enumeration(n, v, k):
    picks = list(itertools.combinations(range(n), min(k, n)))
    exact = np.mean([any(i < v for i in pick) for pick in picks]) if v else 0.0
    assert budgeted_replay.expected_random(n, v, k) == pytest.approx(exact)


def test_budgeted_replay_ranks_cascade_accepts_first(tmp_path, monkeypatch):
    pq.write_table(pa.table({"label": [0, 0, 1, 0, 1], "benchmark": ["proofnet"] * 5,
                             "problem": ["p"] * 4 + ["q"], "run_id": ["r"] * 5}),
                   tmp_path / "b.parquet")
    np.savez(tmp_path / "p.npz", gate=np.array([0.9, 0.8, 0.7, 0.1, 0.6]),
             feedback=np.array([0.0, 0.0, 1.0, 1.0, 1.0]))
    run_main(budgeted_replay, monkeypatch, "--data", str(tmp_path / "b.parquet"),
             "--preds", str(tmp_path / "p.npz"), "--output", str(tmp_path / "r.json"))
    top1 = json.loads((tmp_path / "r.json").read_text())["replay"]["proofnet"]["budgets"]["top-1"]
    assert top1["cascade"] == 1.0 and top1["one-token"] == 0.5
    assert top1["random"] == pytest.approx((0.25 + 1.0) / 2)


def test_feedback_sample_builders_select_the_same_2004_programs(tmp_path, monkeypatch):
    rows = write_benchmark(tmp_path / "bench.parquet")
    generations = []
    for low, high in ((0, 4), (5, 9)):
        subset = [row for row in rows if low <= row["bucket"] <= high]
        path = tmp_path / f"gens_{low}-{high}.jsonl"
        path.write_text("".join(json.dumps({"position": i, "samples": [{"finish_reason": "stop"}],
                                            "generated": ""}) + "\n" for i in range(len(subset))))
        generations.append(str(path))
    run_main(build_feedback_sample, monkeypatch, "--data", str(tmp_path / "bench.parquet"),
             "--generations", *generations, "--output", str(tmp_path / "sample.jsonl"))
    sample = [json.loads(line) for line in (tmp_path / "sample.jsonl").read_text().splitlines()]
    assert len(sample) == 2004 and sum(row["label"] for row in sample) == 1002

    metadata = [{key: row[key] for key in ("bucket", "prover_model", "label")} for row in rows]
    assert cascade_sample_audit.select_feedback_sample(metadata) == [row["parquet_row"] for row in sample]
    cascade_sample_audit.build_sample(tmp_path / "bench.parquet", tmp_path / "cascade.parquet",
                                      tmp_path / "sample.jsonl")
    assert pq.read_table(tmp_path / "cascade.parquet").num_rows == 2004


def test_cascade_sample_score_requires_both_stages(tmp_path):
    sample = pa.table({"parquet_row": [0, 1, 2, 3], "source_sha256": list("abcd"),
                       "label": [1, 1, 0, 0], "benchmark": ["m"] * 4, "status": ["passed"] * 4})
    pq.write_table(sample, tmp_path / "s.parquet")
    np.save(tmp_path / "g.npy", np.array([0.9, 0.2, 0.7, 0.1]))
    np.save(tmp_path / "f.npy", np.array([1.0, 1.0, 1.0, 1.0]))
    cascade_sample_audit.score_stages(tmp_path / "s.parquet", tmp_path / "g.npy", tmp_path / "f.npy",
                                      None, tmp_path / "r.json", None)
    result = json.loads((tmp_path / "r.json").read_text())
    assert result["feedback_only"]["false_positive_rate"] == 1.0
    assert result["cascade"] == {"valid_accepted": 1, "valid_total": 2, "invalid_accepted": 1,
                                 "invalid_total": 2, "accuracy": 0.5, "recall": 0.5,
                                 "false_positive_rate": 0.5}


def test_version_transfer_counts_flips_on_shared_programs():
    py = version_agreement.PYTHAGORAS
    new = {"prover_model": np.array([py, py, py, "other"]), "source_sha256": np.array(["a", "b", "c", "d"]),
           "label": np.array([1, 0, 0, 1])}
    old = {"prover_model": np.array([py] * 3), "source_sha256": np.array(["a", "b", "e"]),
           "label": np.array([1, 1, 0])}
    report = version_agreement.version_transfer(new, old)
    assert report["programs_scored_under_both_toolchains"] == 2
    assert report["label_agreement"] == 0.5
    assert (report["flips_valid_to_invalid"], report["flips_invalid_to_valid"]) == (1, 0)


def test_feedback_quality_acceptance_breakdown(tmp_path, monkeypatch):
    clean = "theorem t : True := by\n  trivial\n"
    error = clean + "/- <feedback>\n-- type: error, msg: unsolved goals\n</feedback> -/\n"
    cases = [  # (label, generated text, finish reason)
        (0, error, "stop"), (0, clean, "length"), (0, clean, "stop"),
        (1, clean, "stop"), (1, "", "prompt_overflow"),
    ]
    gens = tmp_path / "gens.jsonl"
    gens.write_text("".join(json.dumps({"position": i, "generated": text,
                                        "samples": [{"finish_reason": reason}]}) + "\n"
                            for i, (_, text, reason) in enumerate(cases)))
    annotated = tmp_path / "annotated.jsonl"
    annotated.write_text("".join(json.dumps({"gen_file": str(gens), "gen_index": i, "label": label,
                                             "answer_feedback": clean, "valid": i == 2,
                                             "prover_model": "p", "benchmark": "m"}) + "\n"
                                 for i, (label, _, _) in enumerate(cases)))
    run_main(score_feedback_quality, monkeypatch, "--annotated", str(annotated),
             "--output", str(tmp_path / "q.json"))
    result = json.loads((tmp_path / "q.json").read_text())
    assert result["rows_scored"] == 5 and result["label_disagreement_with_lean"] == 3
    assert result["acceptance"]["invalid"] == {
        "n": 3, "predicted_error": 1, "predicted_error_accepted": 0,
        "no_error_output_limit": 1, "no_error_parser_rejected": 0, "accepted": 1}
    assert result["acceptance"]["valid"]["accepted"] == 1


def test_calibration_selects_on_validation_and_applies_to_benchmark(tmp_path, monkeypatch):
    pytest.importorskip("sklearn")
    import calibrate_thresholds

    def write(name, gate, feedback, labels):
        pq.write_table(pa.table({"label": labels}), tmp_path / f"{name}.parquet")
        np.savez(tmp_path / f"{name}.npz", gate=gate, feedback=feedback)

    labels = np.array([0] * 50 + [1] * 50)
    val_gate = np.concatenate([np.linspace(0.02, 0.855, 50), np.linspace(0.87, 0.99, 50)])
    write("val", val_gate, labels.astype(float), labels)
    write("bench", np.linspace(0.0, 1.0, 100), np.ones(100), labels)
    run_main(calibrate_thresholds, monkeypatch,
             "--select-data", str(tmp_path / "val.parquet"), "--select-preds", str(tmp_path / "val.npz"),
             "--apply-data", str(tmp_path / "bench.parquet"), "--apply-preds", str(tmp_path / "bench.npz"),
             "--output", str(tmp_path / "c.json"))
    result = json.loads((tmp_path / "c.json").read_text())
    assert result["validation"]["chosen"]["one_token_max_mcc"] == 0.86
    assert result["benchmark"]["one-token@0.86 (validation max-MCC)"]["accuracy"] == pytest.approx(
        np.mean((np.linspace(0.0, 1.0, 100) >= 0.86) == labels))


def test_feedback_merge_applies_the_accept_threshold_by_prover(tmp_path, monkeypatch):
    pytest.importorskip("torch")
    pytest.importorskip("sklearn")
    import evaluate_on_benchmark

    rows = write_benchmark(tmp_path / "bench.parquet", rows_per_cell=10)
    labels = np.array([row["label"] for row in rows])
    # Five-sample vote fractions: valid rows get four or five votes, invalid rows three or none.
    votes = np.where(labels == 1, np.resize([0.8, 1.0], len(rows)), np.resize([0.6, 0.0], len(rows)))
    output = tmp_path / "sc.json"
    for rank in range(2):
        positions = np.arange(rank, len(rows), 2)
        np.savez(output.with_suffix(f".rank{rank}.npz"), indices=positions, probabilities=votes[positions])
    run_main(evaluate_on_benchmark, monkeypatch, "--model", "m", "--family", "feedback",
             "--data", str(tmp_path / "bench.parquet"), "--merge", "2", "--accept-threshold", "0.8",
             "--output", str(output), "--save-predictions", str(tmp_path / "sc_preds.npy"))
    result = json.loads(output.read_text())
    assert result["accept_threshold"] == 0.8 and result["accuracy"] == 1.0
    assert sorted(result["per_prover"]) == PROVERS
    assert all(group["samples"] == 20 for group in result["per_prover"].values())
    np.testing.assert_array_equal(np.load(tmp_path / "sc_preds.npy"), votes)
