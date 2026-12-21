"""Conservative construction diagnostics, with no extra Lean calls.

Only the final candidate has an authoritative compiler verdict. Earlier candidates
are checked for lexical declaration/scaffold violations and the verifier's context
contract; arbitrary differences in their proposition need elaboration and are logged
as uncertain. In particular, this is not a second theorem-equivalence checker.
Ordinary tactic errors and incomplete trailing retries do not establish construction
failure. All flags are independent of reward: the caller MUST exempt verified and
infrastructure-invalid rows from the construction charge.

Duplicate comparison preserves indentation, literals, ordinary comments and internal
blank lines. Only lexically recognized, complete generated-feedback annotations on
whole lines are removed. Ambiguous lexical regions are never normalized by guessing.
"""
from __future__ import annotations

import hashlib
import re

from training.grpo.lean_code_utils import (
    ADMIT_RE,
    DECLARATION_NAME_RE,
    DECLARATION_START_RE,
    ESCAPE_HATCH_RE,
    SORRY_RE,
    _closed_lean_block_spans,
    _replace_max_heartbeats,
    _target_declaration_name,
)
from training.grpo.lean_env_cache import _context_key_is_prefix, _context_match_key

_OPEN = re.compile(r"```lean4?(?![A-Za-z0-9_])", re.IGNORECASE)
_ANNOTATION = re.compile(r"\A\s*<feedback>\s[\s\S]*?</feedback>\s*\Z")
_RAW_STRING = re.compile(r'r(#+)?"')
# The shared patterns start a declaration with ``^\s*``. Applied to source whose
# long feedback comments have been blanked, that revisits every subsequent empty
# line quadratically. Line-local indentation has identical declaration matches:
# the search visits the next line itself instead of consuming intervening newlines.
_DECL_START_LINE_RE = re.compile(
    DECLARATION_START_RE.pattern.replace(r'^\s*', r'^[ \t]*'),
    DECLARATION_START_RE.flags,
)
_DECL_NAME_LINE_RE = re.compile(
    DECLARATION_NAME_RE.pattern.replace(r'^\s*', r'^[ \t]*'),
    DECLARATION_NAME_RE.flags,
)


def _source_declaration_names(source: str) -> list[str]:
    return [match.group(2) for match in _DECL_NAME_LINE_RE.finditer(source)]

# These are authoritative structural outcomes of the existing verifier. Admission
# statuses are deliberately not in this set: the legacy lexical check also searches
# string payloads; below we require an executable occurrence before adding a charge.
_FINAL_CONSTRUCTION_STATUSES = frozenset({
    'no_lean_code', 'missing_declaration', 'wrong_declaration_name',
    'renamed_declaration', 'wrong_declaration', 'wrong_context',
})


def _masked_source(body: str, regions: list, *, literals: bool) -> str:
    code = list(body)
    for start, end, kind in regions:
        if not literals and kind not in ('block_comment', 'line_comment'):
            continue
        code[start:end] = ['\n' if char == '\n' else ' ' for char in body[start:end]]
    return ''.join(code)


def _proof_assignment(syntax: str, declaration_end: int) -> int | None:
    """Find an outer assignment, ignoring binder defaults and nested terms.

    ``None`` is an uncertain parse if delimiters are unbalanced; callers must not
    promote malformed proof-body syntax into a construction violation.
    """
    depth = []
    pairs = {')': '(', ']': '[', '}': '{', '⦄': '⦃', '⟩': '⟨'}
    index = declaration_end
    while index < len(syntax):
        char = syntax[index]
        if not depth and syntax.startswith(':=', index):
            return index
        if char in ('(', '[', '{', '⦃', '⟨'):
            depth.append(char)
        elif char in pairs:
            if not depth or depth.pop() != pairs[char]:
                return None
        index += 1
    return None


def _proof_has_body(plain: str, syntax: str, assignment: int) -> bool:
    tail = syntax[assignment + 2:]
    by = re.match(r'\s*by\b', tail)
    start = assignment + 2 + (by.end() if by else 0)
    return bool(plain[start:].strip())


def _closed_blocks(text: str) -> list[tuple[int, int, int]]:
    """Use the exact candidate boundaries used by verification and termination."""
    return _closed_lean_block_spans(text or '')


def _whole_lines(text: str, start: int, end: int) -> tuple[int, int] | None:
    """Expand a standalone comment to its whole lines; never join live code."""
    line_start = text.rfind('\n', 0, start) + 1
    line_end = text.find('\n', end)
    if line_end < 0:
        line_end = len(text)
    if text[line_start:start].strip() or text[end:line_end].strip():
        return None
    return line_start, line_end + int(line_end < len(text))


def _scan_lexical(text: str) -> tuple[list[tuple[int, int, str]], str | None]:
    """Locate comments/strings without interpreting anything inside their payload."""
    regions = []
    index = 0
    while index < len(text):
        start = index
        if text.startswith('/-', index):
            depth = 1
            index += 2
            while index < len(text) and depth:
                if text.startswith('/-', index):
                    depth += 1
                    index += 2
                elif text.startswith('-/', index):
                    depth -= 1
                    index += 2
                else:
                    index += 1
            if depth:
                return regions, 'unterminated_block_comment'
            regions.append((start, index, 'block_comment'))
            continue
        if text.startswith('--', index):
            end = text.find('\n', index)
            index = len(text) if end < 0 else end
            regions.append((start, index, 'line_comment'))
            continue
        if text[index] == '«':
            end = text.find('»', index + 1)
            if end < 0:
                return regions, 'unterminated_quoted_identifier'
            index = end + 1
            regions.append((start, index, 'quoted_identifier'))
            continue
        # Raw strings are skipped as a unit, preserving comment-like literal text.
        raw = _RAW_STRING.match(text, index)
        if raw and (index == 0 or not (text[index - 1].isalnum() or text[index - 1] in "_'")):
            terminator = '"' + (raw.group(1) or '')
            end = text.find(terminator, raw.end())
            if end < 0:
                return regions, 'unterminated_raw_string'
            index = end + len(terminator)
            regions.append((start, index, 'raw_string'))
            continue
        if text[index] == '"':
            # Interpolation may contain nested Lean strings/terms. Do not guess.
            if index and text[index - 1] == '!':
                return regions, 'unsupported_interpolated_string'
            index += 1
            while index < len(text):
                if text[index] == '\\':
                    index += 2
                elif text[index] == '"':
                    index += 1
                    break
                else:
                    index += 1
            else:
                return regions, 'unterminated_string'
            if index > len(text):
                return regions, 'unterminated_string'
            regions.append((start, index, 'string'))
            continue
        if text[index] == "'":
            # Plain and escaped one-character literals; primes in names remain code.
            end = index + 2
            if index + 1 < len(text) and text[index + 1] == '\\':
                end += 1
            if end < len(text) and text[end] == "'":
                index = end + 1
                regions.append((start, index, 'character'))
                continue
        index += 1
    return regions, None


def _candidate(body: str) -> dict:
    regions, problem = _scan_lexical(body)
    if problem:
        return {'eligible': False, 'reason': problem}
    removals = []
    for start, end, kind in regions:
        if kind == 'block_comment' and _ANNOTATION.fullmatch(body[start + 2:end - 2]):
            span = _whole_lines(body, start, end)
            if span is not None:
                removals.append(span)
    # -- <feedback> form is removable only when every covered line is a comment.
    line_regions = {(start, end) for start, end, kind in regions if kind == 'line_comment'}
    lines = body.splitlines(keepends=True)
    positions = []
    offset = 0
    for line in lines:
        positions.append(offset)
        offset += len(line)
    index = 0
    while index < len(lines):
        line = lines[index]
        comment_start = positions[index] + len(line) - len(line.lstrip(' \t'))
        comment_end = positions[index] + len(line.rstrip('\n'))
        if line.strip() == '-- <feedback>' and (comment_start, comment_end) in line_regions:
            end_index = index + 1
            while end_index < len(lines):
                candidate_line = lines[end_index]
                a = positions[end_index] + len(candidate_line) - len(candidate_line.lstrip(' \t'))
                b = positions[end_index] + len(candidate_line.rstrip('\n'))
                if candidate_line.strip() and (a, b) not in line_regions:
                    break
                if candidate_line.strip() == '-- </feedback>':
                    removals.append((positions[index], positions[end_index] + len(candidate_line)))
                    index = end_index
                    break
                end_index += 1
        index += 1
    # Exclude lexical payload from the eligibility check without changing offsets.
    code = list(body)
    for start, end, _ in regions:
        code[start:end] = ['\n' if char == '\n' else ' ' for char in body[start:end]]
    code = ''.join(code)
    declaration = _DECL_START_LINE_RE.search(code)
    assignment = _proof_assignment(code, declaration.end()) if declaration else None
    if declaration is None:
        return {'eligible': False, 'reason': 'no_theorem_lemma_or_example'}
    if assignment is None:
        return {'eligible': False, 'reason': 'no_outer_proof_assignment'}
    plain = _masked_source(body, regions, literals=False)
    if not _proof_has_body(plain, code, assignment):
        return {'eligible': False, 'reason': 'empty_proof'}
    filtered = []
    cursor = 0
    for start, end in sorted(removals):
        if start < cursor:
            continue
        filtered.append(body[cursor:start])
        cursor = end
    filtered.append(body[cursor:])
    normalized = ''.join(filtered).strip('\r\n')
    return {
        'eligible': True,
        'normalized': normalized,
        'removed_feedback_annotations': len(removals),
        'sha256': hashlib.sha256(normalized.encode('utf-8')).hexdigest(),
    }


def check_duplicates(output: str) -> dict:
    """Return conservative exact duplicate evidence; does not apply reward exemptions.

    All block indices are zero based. ``flag`` counts any duplicate, including
    duplicates in verified rows; callers decide whether verification exempts reward.
    """
    blocks = _closed_blocks(output or '')
    result = {'flag': False, 'closed_block_count': len(blocks), 'eligible_blocks': [],
              'excluded_blocks': [], 'duplicate_pairs': [], 'removed_feedback_annotations': 0}
    seen = {}
    for index, (start, end, _) in enumerate(blocks):
        candidate = _candidate(output[start:end])
        if not candidate['eligible']:
            result['excluded_blocks'].append({'index': index, 'reason': candidate['reason']})
            continue
        result['eligible_blocks'].append(index)
        result['removed_feedback_annotations'] += candidate['removed_feedback_annotations']
        normalized = candidate['normalized']
        if normalized in seen:
            first = seen[normalized]
            result['duplicate_pairs'].append({
                'first_block_index': first, 'duplicate_block_index': index,
                'sha256': candidate['sha256'], 'normalized_characters': len(normalized),
                'preview': normalized[:500], 'duplicate_body_start_char': start,
                'duplicate_body_end_char': end,
            })
        else:
            seen[normalized] = index
    result['flag'] = bool(result['duplicate_pairs'])
    return result


def _attempt_bodies(text: str) -> list[dict]:
    """Include abandoned and trailing partial attempts using the existing fence walk.

    This scanner intentionally shares the verifier's Markdown boundary convention.
    A boundary cutting through a Lean string/comment is marked uncertain by the
    lexical check below; it must not create an invented missing-declaration charge.
    """
    result = []
    cursor = 0
    closed_index = 0
    while opening := _OPEN.search(text, cursor):
        start = opening.end()
        end = text.find('```', start)
        closed = end >= 0 and not _OPEN.match(text, end)
        result.append({
            'index': len(result), 'closed_index': closed_index if closed else None,
            'start': start, 'end': end if end >= 0 else len(text),
            'closed': closed, 'trailing_partial': end < 0,
            'abandoned': end >= 0 and not closed,
        })
        closed_index += int(closed)
        if end < 0:
            break
        cursor = end + 3 if closed else end
    return result


def _check_attempt(body: str, expected: dict, *, closed: bool,
                   max_heartbeats: int) -> tuple[list[str], list[str]]:
    regions, lexical_problem = _scan_lexical(body)
    if lexical_problem:
        return [], [lexical_problem]
    plain = _masked_source(body, regions, literals=False)
    syntax = _masked_source(body, regions, literals=True)
    reasons, uncertain = [], []
    for pattern, reason in ((SORRY_RE, 'contains_sorry'), (ADMIT_RE, 'contains_admit'),
                            (ESCAPE_HATCH_RE, 'escape_hatch')):
        if pattern.search(syntax):
            reasons.append(reason)
    declaration = _DECL_START_LINE_RE.search(syntax)
    if declaration is None:
        if closed:
            reasons.append('missing_declaration' if plain.strip() else 'no_usable_code')
        return reasons, uncertain

    # Quoted names, namespace qualification and binders require Lean's name resolver.
    # They cannot be declared wrong merely because their spelling differs.
    names = _source_declaration_names(syntax)
    target = expected['target']
    if target and target not in names:
        observed = next(iter(names), None)
        raw_names = _source_declaration_names(plain)
        ambiguous_name = bool(
            any('«' in name or '.' in name for name in raw_names)
            or '«' in target or '.' in target
        )
        name_match = _DECL_NAME_LINE_RE.search(syntax)
        # The final token of a partial name might still extend to the target name.
        complete_name = bool(name_match and name_match.end() < len(syntax.rstrip()))
        if ambiguous_name:
            uncertain.append('declaration_name_requires_resolution')
        elif closed or complete_name:
            reasons.append('wrong_declaration_name' if observed else 'missing_declaration')
        else:
            uncertain.append('partial_declaration_name')

    # Only context identity needs the verifier's heartbeat normalization. Applying
    # its anchored regex to a 200k-character masked feedback tail is unnecessary
    # and can revisit the tail's blank lines quadratically.
    context = _replace_max_heartbeats(plain[:declaration.start()].strip(), max_heartbeats)
    if expected['context_authoritative']:
        candidate_key = _context_match_key(context)
        expected_key = expected['context_key']
        if not (_context_key_is_prefix(candidate_key, expected_key)
                or _context_key_is_prefix(expected_key, candidate_key)):
            # This is the exact pre-elaboration context rule used by the verifier.
            reasons.append('wrong_context')

    # Locate the requested declaration if a response introduces another theorem first.
    named = next((match for match in _DECL_NAME_LINE_RE.finditer(syntax)
                  if match.group(2) == target), None)
    command_start = named.start() if named is not None else declaration.start()
    command_end = named.end() if named is not None else declaration.end()
    assignment = _proof_assignment(syntax, command_end)
    if assignment is None:
        if closed:
            # Equation-style declaration syntax is valid Lean without :=. Leave it
            # to the compiler; a bare header/feedback shell still has no such clauses.
            if re.search(r'(?m)^\s*\|', syntax[command_end:]):
                uncertain.append('equation_style_proof')
            else:
                reasons.append('missing_proof_scaffold')
        return reasons, uncertain
    if closed and not _proof_has_body(plain, syntax, assignment):
        reasons.append('empty_proof')
    if syntax[command_end:assignment].strip() == ':':
        reasons.append('missing_statement')
    header = plain[command_start:assignment].strip()
    expected_header = expected['header']
    if expected_header is not None and header != expected_header:
        # Equality is useful evidence of copying, but inequality is not evidence of
        # distinct elaborated statements. Never whitespace-fold Lean source to make
        # that decision. Even harmless notation/binder changes can alter spelling.
        literal_type = re.compile(r'\s*(?:theorem|lemma)\s+[^\s:]+\s*:\s*(True|False)\s*')
        original_literal = literal_type.fullmatch(expected_header)
        candidate_literal = literal_type.fullmatch(header)
        if (original_literal and candidate_literal
                and original_literal.group(1) != candidate_literal.group(1)
                and not context and not expected['context_has_commands']):
            # The empty-context True/False pair needs no name resolution or binder
            # reasoning. Do not generalize this to arbitrary proposition spellings.
            reasons.append('wrong_declaration')
        else:
            uncertain.append('statement_requires_elaboration')
    return reasons, uncertain


def analyze_construction(response_text: str, original_code: str, final_status: str,
                         *, max_heartbeats: int = 0,
                         final_axiom_probe: str = 'not_run') -> dict:
    """Diagnose construction once per response, without applying reward exemptions.

    ``original_code`` is the same extracted problem source supplied to verification;
    pass its configured ``max_heartbeats`` cap so context comparison agrees. The
    compiler's final status is authoritative for declaration/context failures.
    ``final_axiom_probe='forbidden'`` also trusts a kernel-reported forbidden axiom,
    even when no lexical escape marker appears in the emitted source.
    Arbitrary changes to earlier statement types are reported as uncertainty, since
    checking those requires additional elaboration. Incomplete trailing source alone
    adds no failure; the reward manager prices termination independently.

    Attempt indices include abandoned openers; duplicate pair indices count closed
    candidates, matching the existing verifier's block convention. Results contain
    JSON-serializable diagnostics only, with no full candidate text.
    """
    text = response_text or ''
    original = original_code or ''
    original_regions, original_problem = _scan_lexical(original)
    original_plain = _masked_source(original, original_regions, literals=False)
    original_syntax = _masked_source(original, original_regions, literals=True)
    declaration = _DECL_START_LINE_RE.search(original_syntax)
    context = _replace_max_heartbeats(
        original_plain[:declaration.start()].strip() if declaration else '', max_heartbeats
    )
    assignment = _proof_assignment(original_syntax, declaration.end()) if declaration else None
    expected = {
        'target': _target_declaration_name(original_syntax),
        'context_key': _context_match_key(context),
        'context_has_commands': bool(context),
        'context_authoritative': bool(declaration and not original_problem and not any(
            pattern.search(original_syntax[:declaration.start()])
            for pattern in (SORRY_RE, ADMIT_RE, ESCAPE_HATCH_RE)
        )),
        'header': (original_plain[declaration.start():assignment].strip()
                   if declaration and assignment is not None else None),
    }
    spans = _attempt_bodies(text)
    attempts, reasons, uncertain = [], [], []
    if original_problem:
        uncertain.append('problem_' + original_problem)
    if not declaration:
        uncertain.append('problem_declaration_unavailable')
    closed_count = sum(int(span['closed']) for span in spans)
    if not closed_count:
        reasons.append('no_closed_candidate')
    boundary_ambiguous = False
    first_ambiguous_closed_index = closed_count
    seen_closed = 0
    for span in spans:
        body = text[span['start']:span['end']]
        local_reasons, local_uncertain = _check_attempt(
            body, expected, closed=span['closed'], max_heartbeats=max_heartbeats
        )
        if boundary_ambiguous:
            # A fence in a comment/string can make the legacy scanner invent later
            # blocks. Do not then infer violations from those fragments.
            local_reasons = []
            local_uncertain.append('prior_fence_boundary_ambiguous')
        if any(item.startswith('unterminated_') for item in local_uncertain):
            boundary_ambiguous = True
            first_ambiguous_closed_index = min(first_ambiguous_closed_index, seen_closed)
        if span['abandoned']:
            local_uncertain.append('abandoned_unclosed_attempt')
        if span['trailing_partial']:
            local_uncertain.append('trailing_partial_attempt')
        attempts.append({
            'index': span['index'], 'closed_index': span['closed_index'],
            'closed': span['closed'], 'trailing_partial': span['trailing_partial'],
            'abandoned': span['abandoned'], 'reasons': sorted(set(local_reasons)),
            'uncertain_reasons': sorted(set(local_uncertain)),
        })
        reasons.extend(local_reasons)
        uncertain.extend(local_uncertain)
        seen_closed += int(span['closed'])
    final_status = str(final_status or '')
    trusted_final_failure = bool(
        final_status in _FINAL_CONSTRUCTION_STATUSES
        or (final_status == 'escape_hatch' and final_axiom_probe == 'forbidden')
    )
    if trusted_final_failure:
        reasons.append(final_status)
        final_attempt = next((item for item in reversed(attempts) if item['closed']), None)
        if final_attempt is not None:
            final_attempt['reasons'] = sorted(set(final_attempt['reasons'] + [final_status]))
    elif final_status in ('contains_sorry', 'contains_admit', 'escape_hatch') and final_status not in reasons:
        uncertain.append('final_' + final_status + '_not_lexically_confirmed')
    duplicate_info = check_duplicates(text)
    if boundary_ambiguous and duplicate_info['flag']:
        original_pair_count = len(duplicate_info['duplicate_pairs'])
        duplicate_info['duplicate_pairs'] = [
            pair for pair in duplicate_info['duplicate_pairs']
            if pair['duplicate_block_index'] < first_ambiguous_closed_index
        ]
        if len(duplicate_info['duplicate_pairs']) < original_pair_count:
            uncertain.append('duplicate_fence_boundary_ambiguous')
        duplicate_info['flag'] = bool(duplicate_info['duplicate_pairs'])
    if duplicate_info['flag']:
        reasons.append('duplicate_candidate')
        duplicate_indices = {pair['duplicate_block_index'] for pair in duplicate_info['duplicate_pairs']}
        for attempt in attempts:
            if attempt['closed_index'] in duplicate_indices:
                attempt['reasons'] = sorted(set(attempt['reasons'] + ['duplicate_candidate']))
    final_index = next((item['index'] for item in reversed(attempts) if item['closed']), None)
    return {
        'bad': bool(reasons), 'reasons': sorted(set(reasons)),
        'uncertain_reasons': sorted(set(uncertain)),
        'duplicate': bool(duplicate_info['flag']),
        'duplicate_pairs': [{key: value for key, value in pair.items() if key != 'preview'}
                            for pair in duplicate_info['duplicate_pairs']],
        'closed_blocks': closed_count, 'attempts': attempts,
        'malformed_intermediate_count': sum(
            bool(item['reasons']) and item['index'] != final_index for item in attempts
        ),
        'partial_attempt_count': sum(not item['closed'] for item in attempts),
    }
