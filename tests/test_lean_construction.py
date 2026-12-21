"""Construction diagnostics use compiler outcomes and conservative lexical evidence."""
import json
import sys
from pathlib import Path

import pytest

pytest.importorskip('lean_interact')

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from training.grpo.lean_construction import analyze_construction, check_duplicates  # noqa: E402


PROBLEM = 'theorem target : True := by sorry'
ATTEMPT = 'theorem target : True := by\n  exact False.elim ?_'


def fence(body):
    return '```lean4\n' + body + '\n```'


def check(text, problem=PROBLEM, status='invalid_proof', **kwargs):
    return analyze_construction(text, problem, status, **kwargs)


@pytest.mark.parametrize('proof', ['exact nonexistent', 'omega', 'exact (', 'all_goals',
                                   'have h := ?_\n  exact h'])
def test_ordinary_tactic_failure_is_not_construction(proof):
    result = check(fence('theorem target : True := by\n  ' + proof))
    assert not result['bad'], result


@pytest.mark.parametrize('body,reason', [
    ('', 'no_usable_code'), ('-- ordinary comment', 'no_usable_code'),
    ('/- <feedback>\nerror\n</feedback> -/', 'no_usable_code'),
    ('def x := 3', 'missing_declaration'),
    ('theorem other : True := by trivial', 'wrong_declaration_name'),
    ('theorem target :', 'missing_proof_scaffold'),
    ('theorem target : True :=', 'empty_proof'),
    ('theorem target : True := by\n/- <feedback>\nerror\n</feedback> -/', 'empty_proof'),
    ('theorem target : := by trivial', 'missing_statement'),
    ('theorem target : True := by sorry', 'contains_sorry'),
    ('theorem target : True := by admit', 'contains_admit'),
    ('axiom cheat : False\ntheorem target : True := by trivial', 'escape_hatch'),
])
def test_confirmed_construction(body, reason):
    result = check(fence(body))
    assert result['bad']
    assert reason in result['reasons']


def test_no_closed_candidate_and_partial_retry_are_distinct():
    partial = '```lean4\ntheorem target : True := by\n  exact'
    assert 'no_closed_candidate' in check(partial)['reasons']
    result = check(fence(ATTEMPT) + partial)
    assert not result['bad']
    assert 'trailing_partial_attempt' in result['uncertain_reasons']


@pytest.mark.parametrize('partial', [
    '```lean4', '```lean4\ntheorem targe',
    '```lean4\ntheorem target :', '```lean4\ntheorem target : True := by',
])
def test_incomplete_retry_alone_is_not_construction(partial):
    assert not check(fence(ATTEMPT) + partial)['bad']


@pytest.mark.parametrize('partial,reason', [
    ('theorem other : True := by\n exact', 'wrong_declaration_name'),
    ('theorem target : False := by\n exact', 'wrong_declaration'),
    ('theorem target : := by\n exact', 'missing_statement'),
])
def test_independent_partial_violation_is_detected(partial, reason):
    result = check(fence(ATTEMPT) + '```lean4\n' + partial)
    assert reason in result['reasons']


def test_semantically_ambiguous_statement_needs_elaboration():
    result = check(fence('theorem target : Nat.succ 0 = 1 := by rfl'),
                   problem='theorem target : 1 = 1 := by sorry')
    assert not result['bad']
    assert 'statement_requires_elaboration' in result['uncertain_reasons']
    authoritative = check(fence('theorem target : Nat.succ 0 = 1 := by rfl'),
                          problem='theorem target : 1 = 1 := by sorry',
                          status='wrong_declaration')
    assert 'wrong_declaration' in authoritative['reasons']


def test_context_uses_verifier_prefix_contract_and_heartbeat_cap():
    problem = 'import Mathlib\nset_option maxHeartbeats 0\ndef n : Nat := 3\n' + PROBLEM
    copied = 'import Mathlib\nset_option maxHeartbeats 1000\ndef n : Nat := 3\n' + ATTEMPT
    assert not check(fence(copied), problem, max_heartbeats=1000)['bad']
    altered = copied.replace('n : Nat := 3', 'n : Nat := 4')
    assert 'wrong_context' in check(fence(altered), problem, max_heartbeats=1000)['reasons']
    # Omitting suffix context is allowed by the existing verifier (reuses its env).
    shortened = 'import Mathlib\nset_option maxHeartbeats 1000\n' + ATTEMPT
    assert not check(fence(shortened), problem, max_heartbeats=1000)['bad']


@pytest.mark.parametrize('literal', [
    '"sorry admit unsafe theorem other : False"',
    'r#"/- <feedback> -- sorry -/"#',
    '"\\\"sorry\\\""',
])
def test_literal_payload_is_not_executable_construction(literal):
    body = 'theorem target : True := by\n  let s := ' + literal + '\n  exact missing'
    assert not check(fence(body))['bad']
    assert not check(fence(body), status='contains_sorry')['bad']


def test_comments_are_not_declarations_or_admissions():
    body = '/- nested /- sorry -/ admit theorem other : False -/\n' + ATTEMPT
    assert not check(fence(body))['bad']


def test_fence_inside_comment_does_not_create_missing_declaration_penalty():
    body = ATTEMPT + '\n/- comment contains ```lean4 nonsense -/'
    result = check(fence(body))
    assert not result['bad']
    assert result['uncertain_reasons']


def test_quoted_or_namespace_qualified_name_is_uncertain():
    result = check(fence('theorem «target» : True := by trivial'))
    assert not result['bad']
    assert 'declaration_name_requires_resolution' in result['uncertain_reasons']


@pytest.mark.parametrize('status', ['wrong_declaration', 'wrong_context', 'renamed_declaration'])
def test_final_compiler_structural_status_authoritative(status):
    assert status in check(fence(ATTEMPT), status=status)['reasons']


def test_kernel_axiom_probe_is_authoritative_without_lexical_marker():
    uncertain = check(fence(ATTEMPT), status='escape_hatch')
    assert not uncertain['bad']
    assert 'final_escape_hatch_not_lexically_confirmed' in uncertain['uncertain_reasons']
    forbidden = check(fence(ATTEMPT), status='escape_hatch', final_axiom_probe='forbidden')
    assert 'escape_hatch' in forbidden['reasons']
    assert 'escape_hatch' in forbidden['attempts'][-1]['reasons']


def test_verified_intermediates_remain_diagnosable():
    result = check(fence('theorem target :') + fence(ATTEMPT), status='verified')
    assert result['bad']
    assert result['malformed_intermediate_count'] == 1
    json.dumps(result)  # Diagnostics fit the reward loop's serialization contract.


def test_any_prior_duplicate_including_nonadjacent_and_term_proof():
    other = ATTEMPT.replace('False.elim ?_', 'missing')
    result = check(fence(ATTEMPT) + fence(other) + fence(ATTEMPT))
    assert result['duplicate']
    assert result['duplicate_pairs'][0]['first_block_index'] == 0
    assert result['duplicate_pairs'][0]['duplicate_block_index'] == 2
    term = 'theorem target : True := True.intro'
    assert check_duplicates(fence(term) + fence(term))['flag']


def test_duplicate_removes_only_complete_standalone_generated_feedback():
    feedback = '\n  /- <feedback>\n  error one\n  </feedback> -/'
    annotated = ATTEMPT + feedback
    changed_feedback = annotated.replace('error one', 'error two')
    assert check_duplicates(fence(annotated) + fence(changed_feedback))['flag']
    assert check_duplicates(fence(annotated) + fence(ATTEMPT))['flag']
    ordinary = ATTEMPT + '\n  -- ordinary one'
    assert not check_duplicates(fence(ordinary) + fence(ordinary.replace('one', 'two')))['flag']


def test_duplicate_preserves_indentation_literals_and_small_repairs():
    for different in [ATTEMPT.replace('  exact', '    exact'),
                      ATTEMPT.replace('False.elim ?_', 'True.intro'),
                      ATTEMPT.replace('  exact', '\n  exact')]:
        assert not check_duplicates(fence(ATTEMPT) + fence(different))['flag']
    literal = ATTEMPT + '\n  let s := "/- <feedback>\n error one\n </feedback> -/"'
    assert not check_duplicates(fence(literal) + fence(literal.replace('one', 'two')))['flag']


def test_duplicate_rejects_ambiguous_lexing_and_empty_proofs():
    for body in ['theorem target : True := by', ATTEMPT + '\n/- unfinished',
                 ATTEMPT + '\nlet s := s!"interpolated {x}"']:
        assert not check_duplicates(fence(body) + fence(body))['flag']


def test_binder_default_does_not_become_outer_proof_assignment():
    body = 'theorem target (n : Nat := 3) : n = n := by'
    result = check(fence(body), problem=body + ' sorry')
    assert 'empty_proof' in result['reasons']


def test_known_duplicate_is_not_erased_by_later_truncated_comment():
    output = fence(ATTEMPT) + fence(ATTEMPT) + '```lean4\n' + ATTEMPT + '\n/- unfinished'
    result = check(output)
    assert result['duplicate']
    assert result['duplicate_pairs'][0]['duplicate_block_index'] == 1
    assert 'unterminated_block_comment' in result['uncertain_reasons']


def test_large_blank_annotation_prefix_retains_declaration():
    output = fence('/- <feedback>\n' + ('\n' * 20000) + '</feedback> -/\n' + ATTEMPT)
    assert not check(output)['bad']
