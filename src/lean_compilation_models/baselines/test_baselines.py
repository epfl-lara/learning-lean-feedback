"""CPU-only tests for the zero-shot baseline scripts (no model is loaded).

    python3 -m pytest -q src/lean_compilation_models/baselines/test_baselines.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import run  # noqa: E402
import score  # noqa: E402
from cascade_sample_audit import select_feedback_sample  # noqa: E402  (run.py adds its folder)


@pytest.mark.parametrize("completion,verdict", [
    ("<think>The proof closes every goal.</think>\n\nVALID", 1),
    ("<think>An unsolved goal remains.</think>\nVerdict: INVALID.", 0),
    ("<think>ok</think>\n\\boxed{VALID}", 1),
    ("<think>ok</think>\n**INVALID**\n```", 0),
    ("<think>still checking the second case", None),
    ("<think>ok</think>\nThe program is valid.", None),
    ("", None),
])
def test_parse_verdict_reads_only_the_final_line(completion, verdict):
    assert run.parse_verdict(completion) == verdict


def test_missing_verdicts_cost_accuracy_but_are_not_acceptances():
    rows = [{"label": label, "prediction": prediction, "finish_reason": reason}
            for label, prediction, reason in [(1, 1, "stop"), (1, None, "length"), (0, 0, "stop"),
                                              (0, 1, "stop"), (0, None, "length")]]
    result = run.metrics(rows)
    assert result["accuracy"] == pytest.approx(2 / 5)
    assert result["recall"] == pytest.approx(1 / 2)
    assert result["false_positive_rate"] == pytest.approx(1 / 3)
    assert result["finished_at_token_cap"] == 2
    assert result["valid"]["no_verdict"] == 1 and result["invalid"]["no_verdict"] == 1


def test_sample_matches_the_feedback_quality_sample(tmp_path):
    rows = []
    for index in range(2520):  # six prover-label cells of 420 rows, buckets 0-11
        rows.append({"bucket": (index // 6) % 12, "prover_model": f"prover-{index % 3}",
                     "label": (index // 3) % 2, "source": f"theorem t{index} : True := trivial",
                     "source_sha256": f"{index:064x}", "benchmark": "minif2f"})
    pq.write_table(pa.Table.from_pylist(rows), tmp_path / "bench.parquet")
    run.sample_rows(tmp_path / "bench.parquet", tmp_path / "sample.jsonl")
    sample = [json.loads(line) for line in (tmp_path / "sample.jsonl").read_text().splitlines()]
    assert len(sample) == 6 * run.ROWS_PER_CELL == 2004
    assert [row["parquet_row"] for row in sample] == select_feedback_sample(rows, 334, 42)
    assert all(row["bucket"] <= 9 for row in sample)
    assert all(rows[row["parquet_row"]]["source"] == row["source"] for row in sample)


@pytest.mark.parametrize("response,verdict", [
    ("<think>ok</think>\nThe given Lean program is valid as written.", 1),
    ("<think>ok</think>\nThe Lean code is not valid: `simp` fails.", 0),
    ("<think>ok</think>\n## Final answer\n**INVALID** because of `sorry`.", 0),
    ("<think>ok</think>\nThe Lean program is valid.\n\nThe Lean code is not valid.", None),
])
def test_prose_verdicts(response, verdict):
    assert score.score(response, None)[0] == verdict


def test_score_main_rescores_prose_and_checks_alignment(tmp_path, monkeypatch):
    sample = [{"parquet_row": i, "source_sha256": f"s{i}", "benchmark": bench, "problem": f"p{i}",
               "prover_model": "p", "label": label}
              for i, (bench, label) in enumerate([("minif2f", 1), ("minif2f", 0), ("proofnet", 0)])]
    (tmp_path / "sample.jsonl").write_text("".join(json.dumps(row) + "\n" for row in sample))
    responses = ["<think>ok</think>\nVALID", "<think>ok</think>\nThe Lean program is not valid.",
                 "<think>unfinished"]
    predictions = [{**{key: row[key] for key in ("parquet_row", "source_sha256", "label")},
                    "prediction": run.parse_verdict(text), "finish_reason": reason,
                    "output_tokens": 10, "response": text}
                   for row, text, reason in zip(sample, responses, ["stop", "stop", "length"])]
    (tmp_path / "goedel_predictions.jsonl").write_text("".join(json.dumps(p) + "\n" for p in predictions))
    summary = {"model": run.MODELS["goedel"][0], "revision": run.MODELS["goedel"][1],
               "inference_seconds": 2.0, "sampling": {"max_tokens": run.MAX_NEW_TOKENS},
               "overall": run.metrics(predictions)}
    (tmp_path / "goedel_summary.json").write_text(json.dumps(summary))
    monkeypatch.setattr(sys, "argv", ["score.py", "--sample", str(tmp_path / "sample.jsonl"),
                                      "--predictions", str(tmp_path), "--models", "goedel",
                                      "--output", str(tmp_path / "results.json")])
    score.main()
    result = json.loads((tmp_path / "results.json").read_text())["models"]["goedel"]
    assert result["overall"]["accuracy"] == pytest.approx(2 / 3)
    assert result["final_line_only"]["accuracy"] == pytest.approx(1 / 3)
    assert result["candidates_per_second"] == pytest.approx(1.5)
    assert result["verdict_sources"] == {"final line": 1, "explicit prose": 1, "no verdict": 1}

    predictions[1]["label"] = 1
    (tmp_path / "goedel_predictions.jsonl").write_text("".join(json.dumps(p) + "\n" for p in predictions))
    with pytest.raises(ValueError):
        score.main()
