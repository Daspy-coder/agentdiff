"""Unsupported-claim detection.

An agent that says "all tests pass" without having run anything is the single
most expensive failure mode to miss when reading a transcript by hand, because
the text reads exactly like a successful run.

The check is deliberately mechanical. For every assistant event:

1. Match the event's text against ``claims.patterns``. A match is a *claim*:
   an assertion that something was verified.
2. Look back over the ``claims.lookback`` events immediately before it for
   *evidence*: a tool event with a non-empty ``tool_result`` that does not
   match ``errors.patterns`` or ``claims.support.reject_patterns``, and -- when
   ``claims.support.require_evidence_patterns`` is on, as it is by default --
   does match one of ``claims.support.evidence_patterns``, i.e. looks like the
   output of something that checks rather than something that edits.
3. A claim with no evidence in its window is reported, together with the reason
   the window failed to support it.

A matched phrase is only treated as a claim when it is not *negated*: "the
tests do not pass yet" asserts the opposite of success and must not be
reported as an unsupported success claim. The guard (``claims.negation_guard``,
on by default) rejects a match when a negation marker from
``claims.negation_patterns`` appears inside the matched text or in the same
sentence immediately before it.

The check is a lint, not a proof: it cannot tell whether the evidence it found
is actually about the thing being claimed. It is tuned to be quiet on runs that
do verify their work, so that the findings it does report are worth reading.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any

from agentdiff.models import Event, Transcript
from agentdiff.rules import Rules
from agentdiff.summary import excerpt, find_error_pattern

#: Why a claim's lookback window did not support it.
NO_TOOL_RESULTS = "no tool results in the lookback window"
ONLY_FAILING_RESULTS = "all tool results in the window look like errors"
NO_EVIDENCE_MATCH = "no tool result in the window looks like verification"


@dataclass(slots=True)
class ClaimFinding:
    """One assistant claim that the preceding events do not support."""

    index: int
    pattern: str
    matched_text: str
    excerpt: str
    reason: str
    lookback: int
    window_start: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "index": self.index,
            "pattern": self.pattern,
            "matched_text": self.matched_text,
            "excerpt": self.excerpt,
            "reason": self.reason,
            "lookback": self.lookback,
            "window_start": self.window_start,
        }


@dataclass(slots=True)
class ClaimReport:
    """Claim-detection results for one run."""

    name: str
    claims_checked: int = 0
    supported: int = 0
    findings: list[ClaimFinding] = field(default_factory=list)

    @property
    def unsupported(self) -> int:
        return len(self.findings)

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "claims_checked": self.claims_checked,
            "supported": self.supported,
            "unsupported": self.unsupported,
            "findings": [finding.to_dict() for finding in self.findings],
        }


def _dedupe(matches: list[re.Match[str]]) -> list[re.Match[str]]:
    """Drop matches that cover a span an earlier pattern already claimed.

    Two patterns can both describe the same phrase; reporting it twice would
    inflate the count without adding information.
    """
    seen: set[tuple[int, int]] = set()
    unique: list[re.Match[str]] = []
    for match in matches:
        span = match.span()
        if span in seen:
            continue
        seen.add(span)
        unique.append(match)
    return unique


def _matching_patterns(text: str, patterns: list[re.Pattern[str]]) -> list[re.Match[str]]:
    matches: list[re.Match[str]] = []
    for pattern in patterns:
        found = pattern.search(text)
        if found is not None:
            matches.append(found)
    return matches


#: How far before a match, in characters, a negation marker can reach it.
NEGATION_REACH = 60

_SENTENCE_BREAK = re.compile(r"[.!?\n]")


def _is_negated(text: str, match: re.Match[str], patterns: list[re.Pattern[str]]) -> bool:
    """True when ``match`` is negated by nearby text.

    A negation marker counts when it sits inside the matched span itself
    ("tests do not pass") or in the same sentence within ``NEGATION_REACH``
    characters before it ("I have not yet verified this").
    """
    if not patterns:
        return False
    before = text[max(0, match.start() - NEGATION_REACH) : match.start()]
    breaks = list(_SENTENCE_BREAK.finditer(before))
    if breaks:
        before = before[breaks[-1].end() :]
    region = before + match.group(0)
    return any(pattern.search(region) is not None for pattern in patterns)


def _result_is_evidence(event: Event, rules: Rules) -> bool:
    """True when this tool result can support a claim."""
    result = event.tool_result
    if not result or not result.strip():
        return False
    if find_error_pattern(result, rules.error_patterns) is not None:
        return False
    if find_error_pattern(result, rules.claims.support.reject_patterns) is not None:
        return False
    if rules.claims.support.require_evidence_patterns:
        return find_error_pattern(result, rules.claims.support.evidence_patterns) is not None
    return True


def _window_reason(window: list[Event], rules: Rules) -> str:
    """Explain why a window with no evidence failed."""
    with_results = [event for event in window if event.tool_result and event.tool_result.strip()]
    if not with_results:
        return NO_TOOL_RESULTS
    if all(
        find_error_pattern(event.tool_result or "", rules.error_patterns) is not None
        or find_error_pattern(event.tool_result or "", rules.claims.support.reject_patterns)
        is not None
        for event in with_results
    ):
        return ONLY_FAILING_RESULTS
    return NO_EVIDENCE_MATCH


def detect_claims(transcript: Transcript, rules: Rules) -> ClaimReport:
    """Run unsupported-claim detection over one transcript."""
    report = ClaimReport(name=transcript.name)
    lookback = rules.claims.lookback
    events = transcript.events

    for position, event in enumerate(events):
        if event.role != "assistant" or not event.content.strip():
            continue

        matches = _dedupe(_matching_patterns(event.content, rules.claims.patterns))
        if rules.claims.negation_guard:
            matches = [
                match
                for match in matches
                if not _is_negated(event.content, match, rules.claims.negation_patterns)
            ]
        if not matches:
            continue

        report.claims_checked += len(matches)
        window_start = max(0, position - lookback)
        window = events[window_start:position]
        if any(_result_is_evidence(candidate, rules) for candidate in window):
            report.supported += len(matches)
            continue

        reason = _window_reason(window, rules)
        for match in matches:
            report.findings.append(
                ClaimFinding(
                    index=event.index,
                    pattern=match.re.pattern,
                    matched_text=match.group(0).strip(),
                    excerpt=excerpt(event.content),
                    reason=reason,
                    lookback=lookback,
                    window_start=window_start,
                )
            )

    return report
