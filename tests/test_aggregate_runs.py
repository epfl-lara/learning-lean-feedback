import importlib.util
import json
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "src/eval/aggregate_runs.py"
SPEC = importlib.util.spec_from_file_location("aggregate_runs", SCRIPT)
aggregate = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(aggregate)

# ProofNet repeats some names across splits, so rows are matched by index.
ROWS = [("p1", "valid"), ("p2", "valid"), ("p1", "test"), ("p4", "test")]


def write_benchmarks(tmp_path):
    bench = tmp_path / "toy.jsonl"
    bench.write_text("".join(json.dumps({"name": n, "split": s}) + "\n" for n, s in ROWS))
    other = tmp_path / "other.jsonl"
    other.write_text(json.dumps({"name": "x", "split": "test"}) + "\n")
    return [str(bench), str(other)]


def write_run(tmp_path, name, successes, tokens=100, model="org/model", lean="v4.15.0", error=None):
    results = [
        {"index": i, "name": ROWS[i][0], "success": ok, "num_answers": 2,
         "answers_with_token_count": 2, "total_answer_tokens": 2 * tokens,
         "error": error if i == 0 else None}
        for i, ok in enumerate(successes)
    ]
    path = tmp_path / f"{name}_lean_results.json"
    path.write_text(json.dumps({
        "model_id": model, "max_attempts": 32, "lean_version": lean,
        "raw_outputs_path": f"results/{name}_raw.json", "per_problem_results": results,
    }))
    return str(path)


def table(capsys, argv):
    aggregate.main(argv)
    lines = capsys.readouterr().out.splitlines()[2:]
    return {tuple(c.strip() for c in line.strip("|").split("|"))[:6]: line for line in lines}


def test_mean_and_sample_std_per_split(tmp_path, capsys):
    runs = [write_run(tmp_path, "r1", [True, False, True, False], tokens=100),
            write_run(tmp_path, "r2", [True, True, True, False], tokens=200),
            write_run(tmp_path, "r3", [False, False, True, False], tokens=300)]
    rows = table(capsys, runs + ["--benchmarks", *write_benchmarks(tmp_path)])
    key = ("org/model", "toy", "32", "v4.15.0")
    assert rows[key + ("all", "3")].endswith("| 50.00 ± 25.00 | 200 ± 100 |")
    assert rows[key + ("valid", "3")].endswith("| 50.00 ± 50.00 | 200 ± 100 |")
    assert rows[key + ("test", "3")].endswith("| 50.00 ± 0.00 | 200 ± 100 |")
    assert list(rows)[0][4] == "all"


def test_population_std_and_groups(tmp_path, capsys):
    runs = [write_run(tmp_path, "r1", [True, True, False, False]),
            write_run(tmp_path, "r2", [True, True, True, True]),
            write_run(tmp_path, "old", [True, False, False, False], lean="v4.9.0")]
    rows = table(capsys, runs + ["--population-std", "--benchmarks", *write_benchmarks(tmp_path)])
    assert rows[("org/model", "toy", "32", "v4.15.0", "all", "2")].endswith("| 75.00 ± 25.00 | 100 ± 0 |")
    assert rows[("org/model", "toy", "32", "v4.9.0", "all", "1")].endswith("| 25.00 ± 0.00 | 100 ± 0 |")


def test_unchecked_problem_stays_in_denominator(tmp_path, capsys):
    run = write_run(tmp_path, "r1", [False, True, False, False], error="timeout")
    aggregate.main([run, "--benchmarks", *write_benchmarks(tmp_path)])
    captured = capsys.readouterr()
    assert "| all | 1 | 25.00 | 100 |" in captured.out
    assert "1 problems without a completed check" in captured.err


def test_incomplete_or_unknown_run_is_rejected(tmp_path):
    benchmarks = write_benchmarks(tmp_path)
    partial = write_run(tmp_path, "partial", [True, True, False])
    with pytest.raises(SystemExit, match="no benchmark"):
        aggregate.main([partial, "--benchmarks", *benchmarks])
    renamed = json.loads(Path(write_run(tmp_path, "r1", [True] * 4)).read_text())
    renamed["per_problem_results"][3]["name"] = "unknown"
    path = tmp_path / "renamed_lean_results.json"
    path.write_text(json.dumps(renamed))
    with pytest.raises(SystemExit, match="no benchmark"):
        aggregate.main([str(path), "--benchmarks", *benchmarks])


def test_directory_input_and_duplicate_raw_outputs_warning(tmp_path, capsys):
    runs = tmp_path / "runs"
    runs.mkdir()
    write_run(runs, "r1", [True] * 4)
    (runs / "copy_lean_results.json").write_text((runs / "r1_lean_results.json").read_text())
    aggregate.main([str(runs), "--benchmarks", *write_benchmarks(tmp_path)])
    captured = capsys.readouterr()
    assert "| all | 2 | 100.00 ± 0.00 |" in captured.out
    assert "check the same raw outputs" in captured.err
