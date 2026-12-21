"""Prompt templates must reproduce the SFT prompts byte for byte.

Phase 1: formalmathatepfl/sft_classic (`question`) and formalmathatepfl/feedback_data_training.
Phase 2: `question` / `question_feedback` of EPFL-LARA/lean-world-model-reasoning-sft; the literals
below are copied from the builder of that data so a drift on either side fails here.
"""

import sys
from pathlib import Path

SRC_DIR = Path(__file__).resolve().parents[1] / "src"
sys.path.insert(0, str(SRC_DIR))

from utils.prompt_utils import (  # noqa: E402
    FEEDBACK_CLAUSE,
    FEEDBACK_INSTRUCTION,
    PLAIN_INSTRUCTION,
    REASONING_FEEDBACK_INSTRUCTION,
    REASONING_INSTRUCTION,
    build_prover_prompt_for_example,
    deepseek_prompt_template,
    model_uses_model_card_chat_template,
    parse_generated_lean,
    prompt_template,
    prompt_template_feedback,
    prompt_template_reasoning,
    prompt_template_reasoning_feedback,
    prover_prompt_template,
    with_instruction,
)

STATEMENT = "import Mathlib\n\ntheorem t : True := by sorry"
INTRO = "Solve the following problem with Lean 4 code and explanatory comments:\n\n```lean4\n" + STATEMENT + "\n```\n\n"

PHASE1_PLAIN = "Replace every sorry statement with an appropriate proof. Provide a complete solution in the lean4 code block."
PHASE1_FEEDBACK = (
    "Replace every sorry statement with an appropriate proof. Provide a complete solution in the lean4 code "
    "block, annotated with Lean 4 compiler feedback blocks in the form `/- <feedback> ... </feedback> -/` "
    "at the appropriate locations."
)
PHASE2_PLAIN = (
    "Replace every sorry statement with an appropriate proof. Before writing any Lean code, give an informal "
    "solution with the sections [Problem Restatement], [Useful Observations], [Reasoning Path], [Key Derivation], "
    "[Proof Type], [Formal Anchors] and [Final Solution]. Then provide the complete solution in the lean4 code "
    "block. If a previous attempt failed, first give [Error Analysis], [Revised Reasoning] and [Updated Proof "
    "Plan], then provide the corrected solution."
)
PHASE2_FEEDBACK = (
    "Replace every sorry statement with an appropriate proof. Before writing any Lean code, give an informal "
    "solution with the sections [Problem Restatement], [Useful Observations], [Reasoning Path], [Key Derivation], "
    "[Proof Type], [Formal Anchors] and [Final Solution]. Then provide the complete solution in the lean4 code "
    "block, annotated with Lean 4 compiler feedback blocks in the form `/- <feedback> ... </feedback> -/` at the "
    "appropriate locations. If a previous attempt failed, first give [Error Analysis], [Revised Reasoning] and "
    "[Updated Proof Plan], then provide the corrected solution, annotated with Lean 4 compiler feedback blocks "
    "in the form `/- <feedback> ... </feedback> -/` at the appropriate locations."
)


def test_instructions_are_the_dataset_ones():
    assert PLAIN_INSTRUCTION == PHASE1_PLAIN
    assert FEEDBACK_INSTRUCTION == PHASE1_FEEDBACK
    assert REASONING_INSTRUCTION == PHASE2_PLAIN
    assert REASONING_FEEDBACK_INSTRUCTION == PHASE2_FEEDBACK


def test_feedback_variants_add_exactly_the_feedback_clause():
    assert FEEDBACK_INSTRUCTION == PLAIN_INSTRUCTION[:-1] + FEEDBACK_CLAUSE + "."
    expected = REASONING_INSTRUCTION.replace(
        "in the lean4 code block.", "in the lean4 code block" + FEEDBACK_CLAUSE + "."
    ).replace("the corrected solution.", "the corrected solution" + FEEDBACK_CLAUSE + ".")
    assert REASONING_FEEDBACK_INSTRUCTION == expected


def test_templates_are_intro_statement_instruction_and_one_newline():
    for template, instruction in (
        (prompt_template, PHASE1_PLAIN),
        (prompt_template_feedback, PHASE1_FEEDBACK),
        (prompt_template_reasoning, PHASE2_PLAIN),
        (prompt_template_reasoning_feedback, PHASE2_FEEDBACK),
    ):
        prompt = template(STATEMENT)
        assert prompt == INTRO + instruction + "\n"
        assert prompt.endswith("\n") and not prompt.endswith("\n\n")


def test_prover_prompt_template_dispatch():
    assert prover_prompt_template(STATEMENT) == prompt_template(STATEMENT)
    assert prover_prompt_template(STATEMENT, tgat_prompt=True) == prompt_template_feedback(STATEMENT)
    assert prover_prompt_template(STATEMENT, reasoning=True) == prompt_template_reasoning(STATEMENT)
    assert prover_prompt_template(STATEMENT, tgat_prompt=True, reasoning=True) == prompt_template_reasoning_feedback(STATEMENT)
    assert prover_prompt_template(STATEMENT, is_deepseek=True) == deepseek_prompt_template(STATEMENT)
    # the SFT instructions win over the DeepSeek layout
    assert prover_prompt_template(STATEMENT, is_deepseek=True, reasoning=True) == prompt_template_reasoning(STATEMENT)
    assert prover_prompt_template(STATEMENT, is_deepseek=True, tgat_prompt=True) == prompt_template_feedback(STATEMENT)


def test_official_v2_provers_use_their_model_card_chat_templates():
    assert model_uses_model_card_chat_template("deepseek-ai/DeepSeek-Prover-V2-7B")
    assert model_uses_model_card_chat_template("Goedel-LM/Goedel-Prover-V2-8B")
    assert model_uses_model_card_chat_template(
        "/cache/models--Goedel-LM--Goedel-Prover-V2-8B/snapshots/revision"
    )
    assert not model_uses_model_card_chat_template("Goedel-LM/Goedel-Prover-SFT")
    assert not model_uses_model_card_chat_template("formalmathatepfl/qwen3-8B-finetuned")


def test_deepseek_parser_does_not_duplicate_generated_imports():
    example = {"header": "import Mathlib\nimport Aesop"}
    full_file = "```lean4\nimport Mathlib\n\ntheorem t : True := by trivial\n```"
    bare_declaration = "```lean4\ntheorem t : True := by trivial\n```"

    assert parse_generated_lean(full_file, example, is_deepseek=True) == (
        "import Mathlib\n\ntheorem t : True := by trivial"
    )
    assert parse_generated_lean(bare_declaration, example, is_deepseek=True) == (
        "import Mathlib\nimport Aesop\n\ntheorem t : True := by trivial"
    )


def test_build_prover_prompt_for_example_threads_reasoning():
    example = {"formal_statement": "theorem t : True := by sorry", "header": "import Mathlib\n"}
    _, plain = build_prover_prompt_for_example(example, use_informal_statement=False, is_deepseek=False)
    _, reasoning = build_prover_prompt_for_example(example, use_informal_statement=False, is_deepseek=False, reasoning=True)
    assert plain.endswith(PHASE1_PLAIN + "\n")
    assert reasoning.endswith(PHASE2_PLAIN + "\n")
    assert reasoning.split(PHASE2_PLAIN)[0] == plain.split(PHASE1_PLAIN)[0]


def test_with_instruction_retargets_prebuilt_prompts():
    plain = prompt_template(STATEMENT)
    assert with_instruction(plain, reasoning=True) == prompt_template_reasoning(STATEMENT)
    assert with_instruction(plain, tgat_prompt=True) == prompt_template_feedback(STATEMENT)
    assert with_instruction(prompt_template_feedback(STATEMENT), tgat_prompt=True, reasoning=True) == prompt_template_reasoning_feedback(STATEMENT)
    assert with_instruction(prompt_template_reasoning_feedback(STATEMENT)) == plain
    assert with_instruction(plain) == plain
    assert with_instruction("no instruction here", reasoning=True) == "no instruction here"
