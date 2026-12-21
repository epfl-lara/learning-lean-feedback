# Learning Lean Feedback

Code for *Learning Lean Feedback for Efficient Proof-Candidate Evaluation on GPUs* (ICLR 2027): learned evaluators that predict Lean 4 verdicts and compiler feedback (goal states and error messages) for candidate proofs, and hybrid GRPO rewards that combine their predictions with Lean.

## Models and datasets

Available in the Hugging Face collection [EPFL-LARA/learning-lean-feedback](https://huggingface.co/collections/EPFL-LARA/learning-lean-feedback):

- [`lean-encoder-modernbert-large`](https://huggingface.co/EPFL-LARA/lean-encoder-modernbert-large): ModernBERT-large validity classifier
- [`lean-one-token-qwen3-8b`](https://huggingface.co/EPFL-LARA/lean-one-token-qwen3-8b): Qwen3-8B one-token validity classifier
- [`lean-feedback-qwen3-4b`](https://huggingface.co/EPFL-LARA/lean-feedback-qwen3-4b): Qwen3-4B feedback model
- [`lean-compiler-training-corpus`](https://huggingface.co/datasets/EPFL-LARA/lean-compiler-training-corpus): 4.84M compiler-labelled Lean programs (Lean v4.15.0)
- [`lean-evaluation-benchmark`](https://huggingface.co/datasets/EPFL-LARA/lean-evaluation-benchmark): 68,932 candidate programs from three public provers on miniF2F and ProofNet

## Setup

Python 3.12, CUDA 12.

```bash
pip install -r requirements.txt
pip install flash-attn --no-build-isolation
pip install --no-deps "verl @ git+https://github.com/Lemmy00/verl.git@bcf35cf0583d2f372291fa8c59b3b4d07232ef61"  # veRL with the Lean and hybrid rewards (branch iclr2027)
bash scripts/setup_lean.sh                                                          # Lean v4.15.0 + Mathlib
```

Qwen CPT and evaluator SFT run with our [LLaMA-Factory fork](https://github.com/epfl-lara/LlamaFactory) in a separate environment: `pip install -r requirements-sft.txt`, then `pip install flash-attn --no-build-isolation`.

## Scripts

Run everything from the repository root.

| Step | Command |
|---|---|
| ModernBERT-large classifier | `bash src/lean_compilation_models/encoder_classifier/run_cpt.sh`, then `run_classifier.sh` |
| Qwen CPT | `bash src/training/train.sh src/training/cpt/cpt_qwen3_8b.yaml` (4B: `cpt_qwen3_4b.yaml`) |
| One-token Qwen3-8B classifier | Prepare `data/lean_validity_one_token_qwen3/train.parquet` with `python src/lean_compilation_models/qwen_one_token/prepare_lean_validity_one_token.py --input <answer_data.parquet> --output-dir data/lean_validity_one_token_qwen3`, then `bash src/training/train.sh src/lean_compilation_models/qwen_one_token/train_one_token_qwen3_8b.yaml` |
| Feedback Qwen3-4B model | `bash src/training/train.sh src/lean_compilation_models/feedback_generator/train_feedback_qwen3_4b.yaml` |
| Score programs with an evaluator | `python src/lean_compilation_models/encoder_classifier/predict.py <file>` (also `qwen_one_token/predict_lean_validity_qwen.py`, `feedback_generator/predict_feedback_validity.py`) |
| Benchmark results (accuracy, feedback quality, throughput) | [`src/lean_compilation_models/evaluator_benchmark/README.md`](src/lean_compilation_models/evaluator_benchmark/README.md) |
| GRPO, Lean reward | `MODEL_PATH=<8B prover> bash src/training/grpo/run_lean_grpo.sh` |
| GRPO, hybrid reward (cascade) | `MODEL_PATH=<8B prover> bash src/training/grpo/run_hybrid_grpo.sh` |
| GRPO, hybrid reward (one classifier) | `CLASSIFIER=one-token MODEL_PATH=<8B prover> bash src/training/grpo/run_hybrid_classifier_grpo.sh` (or `CLASSIFIER=modernbert`) |
| GRPO, cascade reward only | `MODEL_PATH=<8B prover> bash src/training/grpo/run_cascade_only_grpo.sh` |
| Export GRPO checkpoint | `python src/model/verl_checkpoint_to_hf.py --checkpoint runs/<experiment>/checkpoints/global_step_<N> --output models/<name> --reference <8B prover>` |
| miniF2F evaluation | `python src/evaluate_prover_model_run.py -m <checkpoint> -i benchmarks/minif2f.jsonl -ma 32 --raw_outputs`, then `python src/evaluate_prover_lean_verifier.py -i results/<run>_raw.json` |

The hybrid reward is in [`src/training/grpo/lean_reward_hybrid.py`](src/training/grpo/lean_reward_hybrid.py) and the Lean reward in [`lean_reward.py`](src/training/grpo/lean_reward.py). Each script's header lists its settings and inputs.

## Paper

Lazar Milikic, Etienne Bamas, Emmanuel Abbe, Viktor Kunčak. *Learning Lean Feedback for Efficient Proof-Candidate Evaluation on GPUs.* ICLR 2027.

## Citation

If you use this work, please cite:

```bibtex
@inproceedings{milikic2027learningleanfeedback,
  title={Learning {Lean} Feedback for Efficient Proof-Candidate Evaluation on {GPUs}},
  author={Lazar Milikic and Etienne Bamas and Emmanuel Abbe and Viktor Kun{\v{c}}ak},
  booktitle={International Conference on Learning Representations},
  year={2027},
  url={https://arxiv.org/abs/2610.21881},
}
```

## License

The code in this repository is released under the Apache License 2.0 (see [LICENSE](LICENSE)).
