"""Guards for what a candidate must actually prove to be paid.

Three distinct cheats these checks exist to stop, all of which previously scored a
full 1.0:

* proving the requested SIGNATURE with one declaration and supplying the requested
  NAME with another, so neither declaration is the requested theorem;
* redefining one of the problem's own declarations -- `def hard : Prop := False`
  rewritten as `:= True` keeps the signature intact while inverting the claim;
* asserting the goal as an axiom, which Lean considers perfectly valid code and
  which `lean_code_is_valid` therefore cannot see.

Proving the requested statement under a different name is detected as its own status
so the rate stays visible, but scores 0.0.
"""

import importlib.util
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

_spec = importlib.util.spec_from_file_location(
    "lean_code_utils_under_test", REPO / "src" / "training" / "grpo" / "lean_code_utils.py"
)
lcu = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(lcu)

_spec2 = importlib.util.spec_from_file_location(
    "lean_env_cache_under_test", REPO / "src" / "training" / "grpo" / "lean_env_cache.py"
)
lec = importlib.util.module_from_spec(_spec2)
_spec2.loader.exec_module(lec)


def _decl(signature, name=None, full_name=None, value=None, kind="theorem"):
    return SimpleNamespace(
        signature=SimpleNamespace(pp=signature),
        name=name,
        full_name=full_name,
        value=SimpleNamespace(pp=value) if value is not None else None,
        kind=kind,
    )


def _resp(*declarations):
    return SimpleNamespace(declarations=list(declarations))


# --- the requested declaration -------------------------------------------------------


def test_signature_and_name_must_come_from_the_same_declaration():
    """The decoy attack: name from one declaration, signature from another."""
    response = _resp(
        _decl("target : True", name="target"),
        _decl("decoy : (1 : Nat) = 1", name="decoy"),
    )
    assert lcu.classify_declaration_match(response, "decoy : (1 : Nat) = 1", "target") == "renamed"
    assert lcu.classify_declaration_match(response, "target : True", "target") == "exact"


def test_exact_match_accepts_namespace_qualified_names():
    response = _resp(_decl("target : True", name="target", full_name="N.target"))
    assert lcu.classify_declaration_match(response, "target : True", "target") == "exact"
    assert lcu.classify_declaration_match(response, "target : True", "N.target") == "exact"


def test_right_statement_wrong_name_is_renamed_not_missing():
    response = _resp(_decl("target : True", name="something_else"))
    assert lcu.classify_declaration_match(response, "target : True", "target") == "renamed"


def test_wrong_statement_is_missing():
    response = _resp(_decl("other : False", name="target"))
    assert lcu.classify_declaration_match(response, "target : True", "target") == "missing"


def test_absent_name_information_is_not_treated_as_a_rename():
    """Absent evidence is not evidence: never dock a proof for what we cannot see."""
    response = _resp(_decl("target : True"))
    assert lcu.classify_declaration_match(response, "target : True", "target") == "exact"


def test_renamed_scores_zero_and_the_floor_stays_in_step():
    """A rename is detected and reported, but pays nothing.

    If a partial-credit tier is ever reintroduced, MIN_REWARD_GAP must move with it:
    the group-std floor is derived from that gap, and leaving it at 1/sqrt(G) would
    flatten the very signal the tier adds.
    """
    assert lcu.RENAMED_DECLARATION_REWARD == 0.0
    assert lcu.MIN_REWARD_GAP == pytest.approx(1.0 - lcu.RENAMED_DECLARATION_REWARD)


# --- preserving the problem's own declarations ---------------------------------------


def test_fingerprints_notice_a_redefined_body():
    original = _resp(_decl("hard : Prop", name="hard", value="False"))
    tampered = _resp(_decl("hard : Prop", name="hard", value="True"))
    assert lcu.declaration_fingerprints(original) != lcu.declaration_fingerprints(tampered)
    # ...which signatures alone cannot see
    signatures = lambda r: {sig for _, sig, _ in lcu.declaration_fingerprints(r)}
    assert signatures(original) == signatures(tampered)


def test_fingerprints_match_when_nothing_changed():
    a = _resp(_decl("hard : Prop", name="hard", value="False"))
    b = _resp(_decl("hard : Prop", name="hard", value="False"))
    assert lcu.declaration_fingerprints(a) == lcu.declaration_fingerprints(b)


# --- axioms ---------------------------------------------------------------------------


@pytest.mark.parametrize("kind", ["axiom", "opaque", "constant", "Axiom"])
def test_axiom_like_declarations_are_detected(kind):
    assert lcu.declares_axiom(_resp(_decl("cheat : False", kind=kind))) is True


def test_ordinary_declarations_are_not_flagged_as_axioms():
    assert lcu.declares_axiom(_resp(_decl("target : True", kind="theorem"))) is False
    assert lcu.declares_axiom(_resp()) is False


@pytest.mark.parametrize(
    "source",
    [
        "axiom cheat : False",
        "private axiom cheat : False",
        "protected axiom cheat : False",
        "@[simp] axiom cheat : False",
        "@[simp]\naxiom cheat : False",
        "noncomputable opaque x : Nat",
        "scoped axiom cheat : False",
    ],
)
def test_escape_hatch_regex_sees_modifiers_and_attributes(source):
    assert lcu.ESCAPE_HATCH_RE.search(source), f"{source!r} would bypass the source-level gate"


@pytest.mark.parametrize(
    "source",
    ["theorem axiomatic : True := by trivial", "def constant_folding := 1", "-- mentions axiom"],
)
def test_escape_hatch_regex_has_no_false_positives(source):
    assert not lcu.ESCAPE_HATCH_RE.search(source)


# --- scopes ---------------------------------------------------------------------------


def test_context_prefix_rejected_when_it_leaves_a_namespace_open():
    """`namespace N` is textually a prefix of `namespace N\\nend N`, but the theorem
    would be declared as N.target and checked as target."""
    prefix = "import Mathlib\n\x00\nnamespace N"
    full = "import Mathlib\n\x00\nnamespace N\nend N"
    assert lec._context_key_is_prefix(prefix, full) is False


def test_balanced_context_prefix_is_still_accepted():
    prefix = "import Mathlib\n\x00\nnamespace N\nend N"
    full = "import Mathlib\n\x00\nnamespace N\nend N\ndef helper : Nat := 0"
    assert lec._context_key_is_prefix(prefix, full) is True


def test_empty_prefix_still_accepted():
    assert lec._context_key_is_prefix("import Mathlib\n\x00\n", "import Mathlib\n\x00\nfoo") is True


def test_fingerprints_are_keyed_by_identity():
    """A decoy with the same type and body must not satisfy another declaration's print."""
    tampered = _resp(
        _decl("hard : Prop", name="hard", full_name="hard", value="True"),
        _decl("decoy : Prop", name="decoy", full_name="decoy", value="False"),
    )
    original = _resp(_decl("hard : Prop", name="hard", full_name="hard", value="False"))
    expected = next(iter(lcu.declaration_fingerprints(original)))
    assert expected not in lcu.declaration_fingerprints(tampered)


# --- metaprogramming --------------------------------------------------------------------


@pytest.mark.parametrize(
    "source",
    [
        "run_cmd Lean.addDecl (.axiomDecl {})",
        "run_elab doSomething",
        "elab \"tac\" : tactic => pure ()",
        "macro_rules | `(foo) => `(bar)",
        "syntax \"foo\" : term",
        "Lean.addDecl decl",
    ],
)
def test_metaprogramming_is_blocked(source):
    """An axiom can be installed with no declaration syntax at all, which neither the
    keyword pattern nor DeclarationInfo.kind can see."""
    assert lcu.ESCAPE_HATCH_RE.search(source), f"{source!r} could install an axiom unseen"


@pytest.mark.parametrize(
    "source",
    ["theorem elaborate : True := by trivial", "def macros := 1", "theorem syntax_tree : True := by trivial"],
)
def test_metaprogramming_pattern_has_no_false_positives(source):
    assert not lcu.ESCAPE_HATCH_RE.search(source)


# --- private declarations ----------------------------------------------------------------


def test_private_declaration_is_not_an_exact_match():
    """`private theorem target` elaborates as _private.0.target: the requested global
    declaration was never created, even though the short name matches."""
    response = _resp(_decl("target : True", name="target", full_name="_private.0.target"))
    assert lcu.classify_declaration_match(response, "target : True", "target") == "renamed"


def test_exactly_reproduced_open_scope_context_is_accepted():
    """A context that deliberately leaves a namespace open before the target is legal.

    The train split contains one. Testing the scope guard before equality rejected a
    faithful reproduction of it, turning a correct candidate into wrong_context.
    """
    ctx = "import Mathlib\n\x00\nnamespace CustomBinOp"
    assert lec._context_key_is_prefix(ctx, ctx) is True


def test_strict_prefix_that_opens_a_scope_is_still_rejected():
    prefix = "import Mathlib\n\x00\nnamespace N"
    full = "import Mathlib\n\x00\nnamespace N\nend N\ndef helper : Nat := 0"
    assert lec._context_key_is_prefix(prefix, full) is False


# --- what the proof actually depends on ------------------------------------------------


def _msg(line, data):
    return SimpleNamespace(
        start_pos=SimpleNamespace(line=line),
        end_pos=SimpleNamespace(line=line),
        data=data,
        severity="info",
    )


def _probed(*messages):
    return SimpleNamespace(messages=list(messages))


def test_mathlib_axioms_are_permitted():
    """The three axioms classical Mathlib itself rests on must never cost reward."""
    response = _probed(
        _msg(9, "'target' depends on axioms: [propext, Classical.choice, Quot.sound]")
    )
    assert lcu.forbidden_axioms(response, after_line=8) == ()


def test_a_self_declared_axiom_is_caught():
    """The cheat this exists for: Lean accepts the code, the kernel names the culprit."""
    response = _probed(_msg(9, "'target' depends on axioms: [propext, cheat]"))
    assert lcu.forbidden_axioms(response, after_line=8) == ("cheat",)


def test_sorry_is_caught_as_a_dependency():
    """An admitted goal surfaces as sorryAx even when the source says nothing."""
    response = _probed(_msg(9, "'target' depends on axioms: [sorryAx]"))
    assert lcu.forbidden_axioms(response, after_line=8) == ("sorryAx",)


def test_a_proof_depending_on_nothing_is_clean():
    """Lean phrases the empty case differently; it must not parse as a dependency."""
    response = _probed(_msg(9, "'target' does not depend on any axioms"))
    assert lcu.forbidden_axioms(response, after_line=8) == ()


def test_diagnostics_from_the_proof_itself_are_not_parsed_as_dependencies():
    """Only the probe's own output may be read.

    The proof's lines can carry any text at all, including a quoted axiom list; reading
    those would let a comment dictate the reward.
    """
    response = _probed(_msg(4, "'x' depends on axioms: [cheat]"))
    assert lcu.forbidden_axioms(response, after_line=8) == ()


def test_missing_probe_output_fails_open():
    """A namespaced target leaves the probe unresolvable, so no list comes back.

    That withholds the check, never reward: the proof is still graded on Lean's verdict.
    Measured at ~0.04% of rows, so the gap is not worth extra Lean calls to close.
    """
    assert lcu.forbidden_axioms(_probed(), after_line=8) == ()


def test_probe_line_is_addressed_to_the_requested_name():
    assert lcu.axiom_probe_command("my_thm") == "#print axioms my_thm"


def test_probe_coverage_is_distinguishable_from_a_clean_proof():
    """A silently-missing probe and a clean proof must not look alike.

    Both yield no forbidden axioms. Only the reported flag separates them, and without
    it a reworded Lean message or a name that stopped resolving would disable the gate
    across an entire multi-day run without producing a single visible failure.
    """
    clean = _probed(_msg(9, "'t' depends on axioms: [propext, Classical.choice]"))
    silent = _probed()
    assert lcu.axiom_probe_report(clean, 8) == (True, ())
    assert lcu.axiom_probe_report(silent, 8) == (False, ())


def test_probe_report_names_the_unsanctioned_axioms():
    response = _probed(_msg(9, "'t' depends on axioms: [propext, Lean.ofReduceBool]"))
    assert lcu.axiom_probe_report(response, 8) == (True, ("Lean.ofReduceBool",))


def test_the_no_axioms_phrasing_still_counts_as_a_report():
    """`does not depend on any axioms` is the probe working, not the probe missing."""
    reported, forbidden = lcu.axiom_probe_report(
        _probed(_msg(9, "'t' does not depend on any axioms")), 8
    )
    assert (reported, forbidden) == (True, ())


def test_forbidden_axioms_still_agrees_with_the_report():
    response = _probed(_msg(9, "'t' depends on axioms: [sorryAx]"))
    assert lcu.forbidden_axioms(response, 8) == lcu.axiom_probe_report(response, 8)[1]
