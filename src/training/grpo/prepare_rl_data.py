import argparse
import os
import random

import pandas as pd
from datasets import Dataset, load_dataset

def convert_row(row: dict, question_field: str, include_system_prompt: bool) -> dict:
    # Exactly one trailing newline, as in every SFT prompt (tests/test_prompt_format_contract.py).
    question = row[question_field].rstrip("\n") + "\n"
    prompt = [{"role": "user", "content": question}]
    if include_system_prompt:
        prompt.insert(
            0,
            {
                "role": "system",
                "content": (
                    "You are an expert Lean 4 theorem prover. "
                    "When given a Lean 4 theorem with sorry placeholders, "
                    "replace every sorry with a complete, valid proof."
                ),
            },
        )

    return {
        "data_source": row["data_source"],
        "prompt": prompt,
        "reward_model": {
            "style": "rule",
            "ground_truth": "",
        },
        "extra_info": {
            "uuid": row["uuid"],
            "index": row.get("index", 0),
            "question": question,
            "question_field": question_field,
            "include_system_prompt": include_system_prompt,
            "base_question": row.get("question", question),
            "feedback_question": row.get("question_feedback", ""),
            "data_source": row["data_source"],
        },
    }


def records_from_frame(
    df: pd.DataFrame,
    question_field: str,
    include_system_prompt: bool,
    source: str,
) -> list[dict]:
    missing_columns = {"uuid", "data_source", question_field} - set(df.columns)
    if missing_columns:
        raise ValueError(f"{source} is missing required columns: {sorted(missing_columns)}")

    df = df.reset_index(drop=True)
    df["index"] = df.index
    print(f"Loaded {len(df)} rows from {source} using question_field={question_field}")
    return [
        convert_row(row, question_field, include_system_prompt)
        for row in df.to_dict("records")
    ]


def load_records(path: str, question_field: str, include_system_prompt: bool) -> list[dict]:
    df = pd.read_parquet(path)
    return records_from_frame(df, question_field, include_system_prompt, path)


def load_hf_records(
    dataset_name: str,
    split: str,
    question_field: str,
    include_system_prompt: bool,
    revision: str | None = None,
) -> list[dict]:
    dataset = load_dataset(dataset_name, split=split, revision=revision)
    df = dataset.to_pandas()
    return records_from_frame(
        df,
        question_field,
        include_system_prompt,
        f"{dataset_name}:{split}",
    )


def _drop_validation_leakage(
    train_records: list[dict], val_records: list[dict]
) -> list[dict]:
    """Remove validation rows whose question also appears in training.

    Distinct uuids are not enough. The upstream splits partition cleanly by uuid, yet 36
    of 500 validation questions (7.2%) are byte-identical to a training question -- the
    same problem entered the corpus twice under two ids. Those rows are memorised rather
    than solved, so they inflate held-out reward by a constant that is invisible in the
    number itself.

    Held-out reward is the only signal that catches a silent capability regression, so it
    has to mean what it says. Filtering costs a handful of validation rows and nothing else.
    """
    seen = {record["extra_info"]["question"] for record in train_records}
    kept = [r for r in val_records if r["extra_info"]["question"] not in seen]
    dropped = len(val_records) - len(kept)
    if dropped:
        print(
            f"Dropped {dropped} of {len(val_records)} validation rows that duplicate a "
            f"training question ({100 * dropped / len(val_records):.1f}% leakage)"
        )
    return kept


def write_parquet(records: list[dict], path: str) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    Dataset.from_list(records).to_parquet(path)
    print(f"Saved {len(records)} rows -> {path}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", default=None)
    parser.add_argument("--train_input", default="data/rl_data/train.parquet")
    parser.add_argument("--val_input", default="data/rl_data/test.parquet")
    parser.add_argument("--hf_dataset", default=None)
    parser.add_argument("--hf_revision", default=None)
    parser.add_argument("--hf_train_split", default="train")
    parser.add_argument("--hf_val_split", default="test")
    parser.add_argument("--output_dir", default="data/rl_data")
    parser.add_argument("--train_output", default=None)
    parser.add_argument("--val_output", default=None)
    parser.add_argument("--question_field", default="question")
    parser.add_argument("--include_system_prompt", action="store_true")
    parser.add_argument("--val_size", type=float, default=0.02)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    train_output = args.train_output or f"{args.output_dir}/verl_train.parquet"
    val_output = args.val_output or f"{args.output_dir}/verl_val.parquet"

    if args.input:
        records = load_records(
            args.input, args.question_field, args.include_system_prompt
        )
        random.seed(args.seed)
        random.shuffle(records)
        n_val = max(1, int(len(records) * args.val_size))
        val_records = records[:n_val]
        train_records = records[n_val:]
    elif args.hf_dataset:
        train_records = load_hf_records(
            args.hf_dataset,
            args.hf_train_split,
            args.question_field,
            args.include_system_prompt,
            args.hf_revision,
        )
        val_records = load_hf_records(
            args.hf_dataset,
            args.hf_val_split,
            args.question_field,
            args.include_system_prompt,
            args.hf_revision,
        )
    else:
        train_records = load_records(
            args.train_input, args.question_field, args.include_system_prompt
        )
        val_records = load_records(
            args.val_input, args.question_field, args.include_system_prompt
        )

    val_records = _drop_validation_leakage(train_records, val_records)
    write_parquet(train_records, train_output)
    write_parquet(val_records, val_output)


if __name__ == "__main__":
    main()
