#!/usr/bin/env python3
"""Continued pretraining and binary Lean compilation classification.

Two subcommands train the ModernBERT-large encoder evaluator
(EPFL-LARA/lean-encoder-modernbert-large):

  cpt       masked-token continued pretraining (30% masking) on the `text`
            column of the Lean CPT corpus EPFL-LARA/lean-world-model-cpt
            (Lean source and documentation from Mathlib and Lean Pool),
            8,192-token context, learning rate 3e-5, effective batch 32
            (8 per device x 4 accumulation steps), one epoch.
  classify  binary validity fine-tuning on `source_code` and `isValid` of
            EPFL-LARA/lean-compiler-training-corpus, learning rate 2e-5,
            effective batch 64 (32 per device x 2 accumulation steps), one
            epoch. Variants of the same named declaration share one
            deterministic train/validation/test split.

Both stages use AdamW, cosine decay with 3% warmup, BF16 and gradient
clipping at 1.0. The effective batch sizes assume a single process on one
GPU, which is how run_cpt.sh and run_classifier.sh launch it. With several
visible GPUs and no torchrun, the Trainer falls back to DataParallel and
multiplies the per-device batch.

The 8,192-token window includes the tokenizer's two special tokens. Longer
programs keep the first 2,048 and the last 6,142 source tokens (25% and 75%
of the 8,190-token payload); see encode_head_tail.

The data stays as raw text and is tokenized by the collator. This avoids
materializing an enormous tokenized copy of the training corpus on disk.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Sequence

import numpy as np
import pyarrow.compute as pc
import torch
from datasets import Dataset, load_dataset
from transformers import (
    AutoModelForMaskedLM,
    AutoModelForSequenceClassification,
    AutoTokenizer,
    DataCollatorForLanguageModeling,
    Trainer,
    TrainingArguments,
    set_seed,
)
from transformers.trainer_utils import EvalPrediction, get_last_checkpoint


DEFAULT_MODEL = "answerdotai/ModernBERT-large"
DEFAULT_CACHE_DIR = None
DEFAULT_DATA_DIR = "data/lean_compilation_models"
DEFAULT_CPT_OUTPUT = "outputs/cpt-modernbert-large"
DEFAULT_CLASSIFIER_OUTPUT = "outputs/lean-encoder-modernbert-large"

_DECLARATION_RE = re.compile(
    r"(?m)^\s*(?:private\s+|protected\s+|noncomputable\s+|unsafe\s+)*"
    r"(theorem|lemma|def|instance|abbrev|opaque)\s+([^\s:({\[\]]+)"
)


def declaration_group_key(source_code: str) -> str:
    """Return a stable key shared by mutated variants of one declaration."""
    match = _DECLARATION_RE.search(source_code)
    if match:
        return f"{match.group(1)}:{match.group(2)}"
    # Anonymous examples and malformed declarations cannot be grouped by name.
    # Hashing the normalized source still prevents exact-duplicate leakage.
    normalized = " ".join(source_code.split())
    return (
        "source:"
        + hashlib.blake2b(normalized.encode("utf-8"), digest_size=16).hexdigest()
    )


def split_bucket(group_key: str, seed: int, buckets: int = 1_000_000) -> int:
    payload = f"{seed}\0{group_key}".encode("utf-8")
    digest = hashlib.blake2b(payload, digest_size=8).digest()
    return int.from_bytes(digest, "big") % buckets


def _split_cache_path(
    dataset: Dataset,
    data_dir: str,
    seed: int,
    validation_fraction: float,
    test_fraction: float,
) -> Path:
    fingerprint = getattr(dataset, "_fingerprint", "unknown")
    identity = json.dumps(
        {
            "fingerprint": fingerprint,
            "rows": len(dataset),
            "seed": seed,
            "validation_fraction": validation_fraction,
            "test_fraction": test_fraction,
            "split_version": 1,
        },
        sort_keys=True,
    )
    key = hashlib.sha256(identity.encode("utf-8")).hexdigest()[:20]
    return Path(data_dir) / "splits" / f"compiler_data_{key}.npz"


def build_grouped_split_indices(
    dataset: Dataset,
    *,
    data_dir: str,
    seed: int,
    validation_fraction: float,
    test_fraction: float,
    batch_size: int = 10_000,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build or load deterministic declaration-grouped train/validation/test indices."""
    if not 0.0 < validation_fraction < 1.0:
        raise ValueError("validation_fraction must be between 0 and 1")
    if not 0.0 < test_fraction < 1.0:
        raise ValueError("test_fraction must be between 0 and 1")
    if validation_fraction + test_fraction >= 1.0:
        raise ValueError("validation_fraction + test_fraction must be less than 1")

    cache_path = _split_cache_path(
        dataset, data_dir, seed, validation_fraction, test_fraction
    )
    if cache_path.exists():
        with np.load(cache_path) as saved:
            return saved["train"], saved["validation"], saved["test"]

    assignments = np.empty(len(dataset), dtype=np.uint8)
    test_limit = round(test_fraction * 1_000_000)
    validation_limit = test_limit + round(validation_fraction * 1_000_000)
    offset = 0
    print(
        f"Building declaration-grouped split for {len(dataset):,} rows ...", flush=True
    )
    for batch in dataset.select_columns(["source_code"]).iter(batch_size=batch_size):
        codes = batch["source_code"]
        for local_index, code in enumerate(codes):
            bucket = split_bucket(declaration_group_key(code or ""), seed)
            if bucket < test_limit:
                assignments[offset + local_index] = 2
            elif bucket < validation_limit:
                assignments[offset + local_index] = 1
            else:
                assignments[offset + local_index] = 0
        offset += len(codes)
        if offset % 500_000 < batch_size:
            print(f"  assigned {offset:,}/{len(dataset):,}", flush=True)

    train = np.flatnonzero(assignments == 0)
    validation = np.flatnonzero(assignments == 1)
    test = np.flatnonzero(assignments == 2)
    if min(len(train), len(validation), len(test)) == 0:
        raise RuntimeError(
            "A grouped split is empty; increase the dataset size or split fractions"
        )

    cache_path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        dir=cache_path.parent, suffix=".npz", delete=False
    ) as handle:
        temporary_path = Path(handle.name)
    try:
        np.savez_compressed(
            temporary_path, train=train, validation=validation, test=test
        )
        os.replace(temporary_path, cache_path)
    finally:
        temporary_path.unlink(missing_ok=True)

    print(
        f"Split rows: train={len(train):,}, validation={len(validation):,}, "
        f"test={len(test):,}; cached at {cache_path}",
        flush=True,
    )
    return train, validation, test


def _limit(dataset: Dataset, maximum: int | None) -> Dataset:
    if maximum is None or maximum < 0 or maximum >= len(dataset):
        return dataset
    return dataset.select(range(maximum))


def load_classifier_splits(
    args: argparse.Namespace,
) -> tuple[Dataset, Dataset, Dataset]:
    raw = load_dataset(
        args.dataset_name,
        split=args.dataset_split,
        cache_dir=args.cache_dir,
    )
    required = {args.text_column, args.label_column}
    missing = required.difference(raw.column_names)
    if missing:
        raise ValueError(
            f"Dataset {args.dataset_name!r} is missing columns {sorted(missing)}; "
            f"found {raw.column_names}"
        )
    if args.text_column != "source_code":
        raw = raw.rename_column(args.text_column, "source_code")
    if args.label_column != "isValid":
        raw = raw.rename_column(args.label_column, "isValid")
    raw = raw.select_columns(["source_code", "isValid"])
    raw = _limit(raw, args.max_samples)

    train_indices, validation_indices, test_indices = build_grouped_split_indices(
        raw,
        data_dir=args.data_dir,
        seed=args.seed,
        validation_fraction=args.validation_fraction,
        test_fraction=args.test_fraction,
    )

    # Character length is a cheap, useful proxy for token length. Adding the
    # Arrow array before selecting keeps all three splits zero-copy apart from
    # their small index mappings.
    character_lengths = pc.utf8_length(raw.data.column("source_code"))
    raw = raw.add_column("chars", character_lengths)
    train = _limit(raw.select(train_indices), args.max_train_samples)
    validation = _limit(raw.select(validation_indices), args.max_eval_samples)
    test = _limit(raw.select(test_indices), args.max_eval_samples)
    return train, validation, test


def encode_head_tail(
    tokenizer: Any,
    texts: Sequence[str],
    *,
    max_length: int,
    head_fraction: float = 0.25,
) -> dict[str, torch.Tensor]:
    """Tokenize, retaining the beginning and end when a source is too long.

    ``max_length`` counts the tokenizer's special tokens. For ModernBERT
    (two special tokens) and the default 8,192 window with head_fraction 0.25,
    a long source keeps its first 2,048 and last 6,142 tokens.
    """
    if not 0.0 < head_fraction < 1.0:
        raise ValueError("head_fraction must be between 0 and 1")
    payload_budget = max_length - tokenizer.num_special_tokens_to_add(pair=False)
    if payload_budget <= 0:
        raise ValueError("max_length is smaller than the tokenizer's special tokens")
    head_tokens = max(1, round(payload_budget * head_fraction))
    tail_tokens = payload_budget - head_tokens

    # A few training-corpus rows are over a million characters. Bound tokenizer
    # memory with a generous character pre-slice, then perform the exact slice
    # in token space below.
    prepared_texts: list[str] = []
    head_character_budget = max(2_048, head_tokens * 8)
    tail_character_budget = max(2_048, tail_tokens * 8)
    for text in texts:
        if len(text) > head_character_budget + tail_character_budget:
            text = (
                text[:head_character_budget]
                + "\n-- middle omitted for classifier context window --\n"
                + text[-tail_character_budget:]
            )
        prepared_texts.append(text)

    tokenized = tokenizer(
        prepared_texts,
        add_special_tokens=False,
        truncation=False,
        return_attention_mask=False,
        verbose=False,
    )["input_ids"]

    features: list[dict[str, list[int]]] = []
    for input_ids in tokenized:
        if len(input_ids) > payload_budget:
            input_ids = input_ids[:head_tokens] + input_ids[-tail_tokens:]
        with_special_tokens = tokenizer.build_inputs_with_special_tokens(input_ids)
        features.append(
            {
                "input_ids": with_special_tokens,
                "attention_mask": [1] * len(with_special_tokens),
            }
        )
    return tokenizer.pad(
        features,
        padding=True,
        pad_to_multiple_of=8,
        return_tensors="pt",
    )


@dataclass
class ClassificationCollator:
    tokenizer: Any
    max_length: int
    head_fraction: float = 0.25

    def __call__(self, features: Sequence[dict[str, Any]]) -> dict[str, torch.Tensor]:
        batch = encode_head_tail(
            self.tokenizer,
            [str(feature["source_code"]) for feature in features],
            max_length=self.max_length,
            head_fraction=self.head_fraction,
        )
        batch["labels"] = torch.tensor(
            [int(feature["isValid"]) for feature in features], dtype=torch.long
        )
        return batch


@dataclass
class MaskedLanguageModelingCollator:
    tokenizer: Any
    max_length: int
    text_column: str
    mlm_probability: float

    def __post_init__(self) -> None:
        self.masker = DataCollatorForLanguageModeling(
            tokenizer=self.tokenizer,
            mlm=True,
            mlm_probability=self.mlm_probability,
            pad_to_multiple_of=8,
        )

    def __call__(self, features: Sequence[dict[str, Any]]) -> dict[str, torch.Tensor]:
        encoded = self.tokenizer(
            [str(feature[self.text_column]) for feature in features],
            add_special_tokens=True,
            truncation=True,
            max_length=self.max_length,
            padding=False,
            return_attention_mask=True,
        )
        model_features = [
            {key: encoded[key][index] for key in encoded}
            for index in range(len(features))
        ]
        return self.masker(model_features)


def binary_metrics(prediction: EvalPrediction) -> dict[str, float]:
    logits = prediction.predictions
    if isinstance(logits, tuple):
        logits = logits[0]
    predicted = np.asarray(logits).argmax(axis=-1)
    labels = np.asarray(prediction.label_ids)

    def class_scores(positive_label: int) -> tuple[float, float, float]:
        true_positive = int(
            np.sum((predicted == positive_label) & (labels == positive_label))
        )
        false_positive = int(
            np.sum((predicted == positive_label) & (labels != positive_label))
        )
        false_negative = int(
            np.sum((predicted != positive_label) & (labels == positive_label))
        )
        precision = true_positive / max(1, true_positive + false_positive)
        recall = true_positive / max(1, true_positive + false_negative)
        f1 = 2 * precision * recall / max(1e-12, precision + recall)
        return precision, recall, f1

    invalid_precision, invalid_recall, invalid_f1 = class_scores(0)
    valid_precision, valid_recall, valid_f1 = class_scores(1)
    accuracy = float(np.mean(predicted == labels))

    tp = int(np.sum((predicted == 1) & (labels == 1)))
    tn = int(np.sum((predicted == 0) & (labels == 0)))
    fp = int(np.sum((predicted == 1) & (labels == 0)))
    fn = int(np.sum((predicted == 0) & (labels == 1)))
    denominator = math.sqrt((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
    mcc = (tp * tn - fp * fn) / denominator if denominator else 0.0
    return {
        "accuracy": accuracy,
        "balanced_accuracy": (valid_recall + invalid_recall) / 2,
        "macro_f1": (valid_f1 + invalid_f1) / 2,
        "mcc": mcc,
        "valid_precision": valid_precision,
        "valid_recall": valid_recall,
        "valid_f1": valid_f1,
        "invalid_precision": invalid_precision,
        "invalid_recall": invalid_recall,
        "invalid_f1": invalid_f1,
    }


def _resolve_report_to(value: str) -> list[str]:
    if value.strip().lower() in {"", "none", "no"}:
        return []
    return [part.strip() for part in value.split(",") if part.strip()]


def _training_arguments(
    args: argparse.Namespace,
    *,
    has_evaluation: bool,
    length_column_name: str,
    metric_for_best_model: str | None = None,
) -> TrainingArguments:
    evaluation_strategy = "steps" if has_evaluation else "no"
    load_best = bool(has_evaluation and args.load_best_model_at_end)
    return TrainingArguments(
        output_dir=args.output_dir,
        overwrite_output_dir=args.overwrite_output_dir,
        do_train=True,
        do_eval=has_evaluation,
        eval_strategy=evaluation_strategy,
        eval_steps=args.eval_steps if has_evaluation else None,
        save_strategy="steps",
        save_steps=args.save_steps,
        save_total_limit=args.save_total_limit,
        logging_strategy="steps",
        logging_steps=args.logging_steps,
        logging_first_step=True,
        per_device_train_batch_size=args.per_device_train_batch_size,
        per_device_eval_batch_size=args.per_device_eval_batch_size,
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        learning_rate=args.learning_rate,
        weight_decay=args.weight_decay,
        num_train_epochs=args.num_train_epochs,
        max_steps=args.max_steps,
        lr_scheduler_type="cosine",
        warmup_ratio=args.warmup_ratio,
        max_grad_norm=1.0,
        optim="adamw_torch_fused",
        bf16=True,
        bf16_full_eval=True,
        tf32=True,
        gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        dataloader_num_workers=args.dataloader_num_workers,
        dataloader_prefetch_factor=(2 if args.dataloader_num_workers > 0 else None),
        dataloader_persistent_workers=args.dataloader_num_workers > 0,
        remove_unused_columns=False,
        group_by_length=args.group_by_length,
        length_column_name=length_column_name,
        report_to=_resolve_report_to(args.report_to),
        run_name=args.run_name,
        seed=args.seed,
        data_seed=args.seed,
        save_safetensors=True,
        load_best_model_at_end=load_best,
        metric_for_best_model=metric_for_best_model if load_best else None,
        greater_is_better=True if load_best else None,
        include_num_input_tokens_seen=True,
    )


def _resume_value(args: argparse.Namespace) -> str | bool | None:
    if args.resume_from_checkpoint:
        return args.resume_from_checkpoint
    if args.resume:
        checkpoint = get_last_checkpoint(args.output_dir)
        if checkpoint is None:
            print(
                f"No checkpoint found in {args.output_dir}; starting fresh.", flush=True
            )
            return None
        print(f"Resuming from {checkpoint}", flush=True)
        return checkpoint
    return None


def _model_load_kwargs(args: argparse.Namespace) -> dict[str, Any]:
    kwargs: dict[str, Any] = {
        "cache_dir": args.cache_dir,
        "dtype": torch.bfloat16,
    }
    if args.attention_implementation != "auto":
        kwargs["attn_implementation"] = args.attention_implementation
    return kwargs


def run_cpt(args: argparse.Namespace) -> None:
    set_seed(args.seed)
    raw = load_dataset(
        args.dataset_name,
        split=args.dataset_split,
        cache_dir=args.cache_dir,
    )
    if args.text_column not in raw.column_names:
        raise ValueError(
            f"Missing CPT text column {args.text_column!r}; found {raw.column_names}"
        )
    raw = _limit(raw, args.max_samples)
    split = raw.train_test_split(test_size=args.validation_fraction, seed=args.seed)
    train = _limit(split["train"], args.max_train_samples)
    validation = _limit(split["test"], args.max_eval_samples)

    tokenizer = AutoTokenizer.from_pretrained(args.model_name, cache_dir=args.cache_dir)
    model = AutoModelForMaskedLM.from_pretrained(
        args.model_name, **_model_load_kwargs(args)
    )
    model.config.use_cache = False
    collator = MaskedLanguageModelingCollator(
        tokenizer=tokenizer,
        max_length=args.max_length,
        text_column=args.text_column,
        mlm_probability=args.mlm_probability,
    )
    training_args = _training_arguments(
        args,
        has_evaluation=True,
        length_column_name=args.length_column,
        metric_for_best_model=None,
    )
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train,
        eval_dataset=validation,
        data_collator=collator,
        processing_class=tokenizer,
    )
    train_result = trainer.train(resume_from_checkpoint=_resume_value(args))
    trainer.save_model()
    tokenizer.save_pretrained(args.output_dir)
    trainer.save_metrics("train", train_result.metrics)
    trainer.save_state()
    evaluation = trainer.evaluate()
    trainer.save_metrics("eval", evaluation)


def run_classification(args: argparse.Namespace) -> None:
    set_seed(args.seed)
    train, validation, test = load_classifier_splits(args)
    print(
        f"Classifier rows: train={len(train):,}, validation={len(validation):,}, "
        f"test={len(test):,}",
        flush=True,
    )

    tokenizer = AutoTokenizer.from_pretrained(args.model_name, cache_dir=args.cache_dir)
    model = AutoModelForSequenceClassification.from_pretrained(
        args.model_name,
        num_labels=2,
        id2label={0: "INVALID", 1: "VALID"},
        label2id={"INVALID": 0, "VALID": 1},
        **_model_load_kwargs(args),
    )
    model.config.use_cache = False
    collator = ClassificationCollator(
        tokenizer=tokenizer,
        max_length=args.max_length,
        head_fraction=args.head_fraction,
    )
    training_args = _training_arguments(
        args,
        has_evaluation=True,
        length_column_name="chars",
        metric_for_best_model="macro_f1",
    )
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train,
        eval_dataset=validation,
        data_collator=collator,
        processing_class=tokenizer,
        compute_metrics=binary_metrics,
        preprocess_logits_for_metrics=lambda logits, _: logits.argmax(dim=-1),
    )

    # preprocess_logits_for_metrics returns class IDs, so use a matching metrics
    # adapter rather than retaining all full-precision logits during evaluation.
    def metrics_from_class_ids(prediction: EvalPrediction) -> dict[str, float]:
        class_ids = np.asarray(prediction.predictions).reshape(-1)
        fake_logits = np.stack([1 - class_ids, class_ids], axis=-1)
        return binary_metrics(EvalPrediction(fake_logits, prediction.label_ids))

    trainer.compute_metrics = metrics_from_class_ids
    train_result = trainer.train(resume_from_checkpoint=_resume_value(args))
    trainer.save_model()
    tokenizer.save_pretrained(args.output_dir)
    trainer.save_metrics("train", train_result.metrics)
    trainer.save_state()

    validation_metrics = trainer.evaluate(validation, metric_key_prefix="validation")
    test_metrics = trainer.evaluate(test, metric_key_prefix="test")
    trainer.save_metrics("validation", validation_metrics)
    trainer.save_metrics("test", test_metrics)
    print(json.dumps(test_metrics, indent=2, sort_keys=True), flush=True)


def add_shared_training_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--model-name", default=DEFAULT_MODEL)
    parser.add_argument("--cache-dir", default=DEFAULT_CACHE_DIR)
    parser.add_argument("--data-dir", default=DEFAULT_DATA_DIR)
    parser.add_argument("--output-dir")
    parser.add_argument("--max-length", type=int, default=8192)
    parser.add_argument("--per-device-train-batch-size", type=int, default=2)
    parser.add_argument("--per-device-eval-batch-size", type=int, default=4)
    parser.add_argument("--gradient-accumulation-steps", type=int, default=16)
    parser.add_argument("--learning-rate", type=float, default=5e-5)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--warmup-ratio", type=float, default=0.03)
    parser.add_argument("--num-train-epochs", type=float, default=1.0)
    parser.add_argument("--max-steps", type=int, default=-1)
    parser.add_argument("--logging-steps", type=int, default=10)
    parser.add_argument("--eval-steps", type=int, default=1000)
    parser.add_argument("--save-steps", type=int, default=1000)
    parser.add_argument("--save-total-limit", type=int, default=2)
    parser.add_argument("--dataloader-num-workers", type=int, default=8)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--report-to", default="none")
    parser.add_argument("--run-name", default=None)
    parser.add_argument(
        "--attention-implementation",
        choices=("auto", "sdpa", "flash_attention_2"),
        default="flash_attention_2",
    )
    parser.add_argument("--max-samples", type=int, default=None)
    parser.add_argument("--max-train-samples", type=int, default=None)
    parser.add_argument("--max-eval-samples", type=int, default=10_000)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--resume-from-checkpoint", default=None)
    parser.add_argument("--overwrite-output-dir", action="store_true")
    parser.add_argument(
        "--group-by-length", action=argparse.BooleanOptionalAction, default=True
    )
    parser.add_argument(
        "--load-best-model-at-end",
        action=argparse.BooleanOptionalAction,
        default=False,
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)

    cpt = subparsers.add_parser("cpt", help="Continue masked-language pretraining")
    add_shared_training_arguments(cpt)
    cpt.set_defaults(
        output_dir=DEFAULT_CPT_OUTPUT,
        run_name="modernbert-large-lean-cpt",
        learning_rate=3e-5,
        per_device_train_batch_size=8,
        gradient_accumulation_steps=4,
    )
    cpt.add_argument("--dataset-name", default="EPFL-LARA/lean-world-model-cpt")
    cpt.add_argument("--dataset-split", default="train")
    cpt.add_argument("--text-column", default="text")
    cpt.add_argument("--length-column", default="chars")
    cpt.add_argument("--validation-fraction", type=float, default=0.002)
    cpt.add_argument("--mlm-probability", type=float, default=0.30)

    classifier = subparsers.add_parser(
        "classify", help="Fine-tune the Lean valid/invalid classifier"
    )
    add_shared_training_arguments(classifier)
    classifier.set_defaults(
        output_dir=DEFAULT_CLASSIFIER_OUTPUT,
        run_name="modernbert-large-lean-validity",
        learning_rate=2e-5,
        per_device_train_batch_size=32,
        gradient_accumulation_steps=2,
        eval_steps=5000,
        save_steps=5000,
    )
    classifier.add_argument("--dataset-name", default="EPFL-LARA/lean-compiler-training-corpus")
    classifier.add_argument("--dataset-split", default="train")
    classifier.add_argument("--text-column", default="source_code")
    classifier.add_argument("--label-column", default="isValid")
    classifier.add_argument("--validation-fraction", type=float, default=0.002)
    classifier.add_argument("--test-fraction", type=float, default=0.002)
    classifier.add_argument("--head-fraction", type=float, default=0.25)
    return parser


def main(argv: Iterable[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    Path(args.output_dir).parent.mkdir(parents=True, exist_ok=True)
    Path(args.data_dir).mkdir(parents=True, exist_ok=True)
    if args.command == "cpt":
        run_cpt(args)
    elif args.command == "classify":
        run_classification(args)
    else:  # pragma: no cover - argparse enforces the choices.
        raise AssertionError(args.command)


if __name__ == "__main__":
    main()
