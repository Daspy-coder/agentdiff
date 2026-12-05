"""Tool-usage diff and divergence-point detection.

"Material difference" is defined precisely, because a loose definition makes
the whole report untrustworthy. The two event streams are first *aligned* on
their shape -- the sequence of ``(role, tool_name)`` signatures -- so that one
extra event in one run does not shift every later comparison off by one.
Aligned pairs are then compared in order, and a pair differs materially when
any of the following holds:

``role``
    The two events have different roles (one run spoke where the other called
    a tool).
``tool_name``
    Both events are tool calls, but of different tools.
``tool_input``
    Both events call the same tool with different arguments. Only checked when
    ``divergence.compare_tool_input`` is enabled.
``text_similarity``
    Both events carry text and ``difflib.SequenceMatcher`` scores their
    whitespace-normalised content below ``divergence.threshold``.
``content_presence``
    One event carries text and the other does not.
``extra_events``
    One run carries events mid-stream that the other has no counterpart for.
``length``
    The streams agree to the end of the shorter run, which stopped early.

The first alignment entry that satisfies one of these is the divergence point.
Because the streams are aligned rather than walked in lockstep, the report can
also say whether the runs *re-align* after the divergence (``realigned``,
``aligned_after``): a run that inserts one extra read and then proceeds
identically is reported as exactly that, not as divergent from the insertion
onward. Runs with no material difference anywhere are reported as identical.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from difflib import SequenceMatcher
from typing import Any, Literal

from agentdiff.models import Event
from agentdiff.summary import RunSummary, excerpt

DivergenceReason = Literal[
    "role",
    "tool_name",
    "tool_input",
    "text_similarity",
    "content_presence",
    "extra_events",
    "length",
]


@dataclass(slots=True)
class ToolDiff:
    """Side-by-side tool usage for the two runs."""

    only_a: list[str] = field(default_factory=list)
    only_b: list[str] = field(default_factory=list)
    shared: list[str] = field(default_factory=list)
    counts: dict[str, tuple[int, int]] = field(default_factory=dict)

    @property
    def differing_counts(self) -> list[str]:
        """Tools used by both runs, but a different number of times."""
        return [tool for tool, (a, b) in sorted(self.counts.items()) if a != b and a and b]

    def to_dict(self) -> dict[str, Any]:
        return {
            "only_a": list(self.only_a),
            "only_b": list(self.only_b),
            "shared": list(self.shared),
            "counts": {tool: {"a": a, "b": b} for tool, (a, b) in sorted(self.counts.items())},
        }


@dataclass(slots=True)
class Divergence:
    """Where and why two runs first differ materially.

    ``index`` is the position in run A's event stream (for an ``extra_events``
    divergence where only run B has the extra events, it is the position in A
    at which B's extras were inserted). ``index_b`` carries run B's position
    when the two no longer agree, which alignment makes possible.

    ``realigned`` and ``aligned_after`` describe what happens *after* the
    divergence: whether the two streams fall back into step on their
    ``(role, tool_name)`` shape, and for how many events. A high
    ``aligned_after`` means the divergence was a local detour, not a fork.
    """

    index: int | None
    reason: DivergenceReason | None = None
    detail: str = ""
    similarity: float | None = None
    excerpt_a: str = ""
    excerpt_b: str = ""
    compared_events: int = 0
    index_b: int | None = None
    realigned: bool = False
    aligned_after: int = 0

    @property
    def identical(self) -> bool:
        """True when no material difference was found."""
        return self.index is None

    def to_dict(self) -> dict[str, Any]:
        return {
            "identical": self.identical,
            "index": self.index,
            "index_b": self.index_b,
            "reason": self.reason,
            "detail": self.detail,
            "similarity": self.similarity,
            "excerpt_a": self.excerpt_a,
            "excerpt_b": self.excerpt_b,
            "compared_events": self.compared_events,
            "realigned": self.realigned,
            "aligned_after": self.aligned_after,
        }


def tool_diff(summary_a: RunSummary, summary_b: RunSummary) -> ToolDiff:
    """Compare the tools the two runs used."""
    tools_a = set(summary_a.tool_counts)
    tools_b = set(summary_b.tool_counts)
    counts = {
        tool: (summary_a.tool_counts.get(tool, 0), summary_b.tool_counts.get(tool, 0))
        for tool in tools_a | tools_b
    }
    return ToolDiff(
        only_a=sorted(tools_a - tools_b),
        only_b=sorted(tools_b - tools_a),
        shared=sorted(tools_a & tools_b),
        counts=counts,
    )


def text_similarity(left: str, right: str) -> float:
    """Similarity of two strings in ``[0.0, 1.0]``, whitespace-normalised.

    Two empty strings count as identical, which keeps tool events with no
    prose from being flagged.
    """
    a = " ".join(left.split())
    b = " ".join(right.split())
    if not a and not b:
        return 1.0
    if not a or not b:
        return 0.0
    if a == b:
        return 1.0
    return SequenceMatcher(None, a, b).ratio()


def _canonical_input(event: Event) -> str:
    try:
        return json.dumps(event.tool_input, sort_keys=True, default=str)
    except (TypeError, ValueError):  # pragma: no cover - default=str makes this unreachable
        return repr(event.tool_input)


def _compare_pair(
    left: Event,
    right: Event,
    *,
    threshold: float,
    compare_tool_input: bool,
) -> Divergence | None:
    if left.role != right.role:
        return Divergence(
            index=left.index,
            reason="role",
            detail=f"role {left.role!r} vs {right.role!r}",
            excerpt_a=excerpt(left.content or left.tool_result or ""),
            excerpt_b=excerpt(right.content or right.tool_result or ""),
        )

    if left.tool_name != right.tool_name:
        return Divergence(
            index=left.index,
            reason="tool_name",
            detail=f"tool {left.tool_name or '<none>'} vs {right.tool_name or '<none>'}",
            excerpt_a=excerpt(_canonical_input(left)),
            excerpt_b=excerpt(_canonical_input(right)),
        )

    if (
        compare_tool_input
        and left.tool_name is not None
        and _canonical_input(left) != _canonical_input(right)
    ):
        return Divergence(
            index=left.index,
            reason="tool_input",
            detail=f"same tool {left.tool_name!r}, different arguments",
            excerpt_a=excerpt(_canonical_input(left)),
            excerpt_b=excerpt(_canonical_input(right)),
        )

    has_a = bool(left.comparable_text)
    has_b = bool(right.comparable_text)
    if has_a != has_b:
        return Divergence(
            index=left.index,
            reason="content_presence",
            detail="one run produced text here and the other did not",
            similarity=0.0,
            excerpt_a=excerpt(left.content),
            excerpt_b=excerpt(right.content),
        )

    if has_a and has_b:
        ratio = text_similarity(left.content, right.content)
        if ratio < threshold:
            return Divergence(
                index=left.index,
                reason="text_similarity",
                detail=f"similarity {ratio:.2f} below threshold {threshold:.2f}",
                similarity=round(ratio, 4),
                excerpt_a=excerpt(left.content),
                excerpt_b=excerpt(right.content),
            )

    return None


def _signature(event: Event) -> tuple[str, str]:
    """The shape of an event for alignment purposes."""
    return (event.role, event.tool_name or "")


def _gap_divergence(
    opcode: tuple[str, int, int, int, int],
    events_a: list[Event],
    events_b: list[Event],
    *,
    is_tail: bool,
    pairs_before: int,
) -> Divergence:
    """Build the divergence for a block of events only one run has."""
    tag, a_start, a_end, b_start, b_end = opcode
    if tag == "delete":
        which, extras, at = "A", events_a[a_start:a_end], a_start
    else:
        which, extras, at = "B", events_b[b_start:b_end], b_start
    first = extras[0]
    shown = excerpt(first.content or first.tool_result or "")

    if is_tail:
        detail = (
            f"runs agree for {pairs_before} event(s); run {which} continues with "
            f"{len(extras)} more event(s)"
        )
        reason: DivergenceReason = "length"
    else:
        detail = (
            f"run {which} has {len(extras)} event(s) starting at its index {at} "
            f"with no counterpart in the other run"
        )
        reason = "extra_events"

    return Divergence(
        index=a_start,
        index_b=b_start,
        reason=reason,
        detail=detail,
        excerpt_a=shown if which == "A" else "",
        excerpt_b=shown if which == "B" else "",
        compared_events=pairs_before,
    )


def find_divergence(
    events_a: list[Event],
    events_b: list[Event],
    *,
    threshold: float,
    compare_tool_input: bool = True,
) -> Divergence:
    """Find the first place at which the two runs differ materially.

    The streams are aligned on their ``(role, tool_name)`` shape with
    :class:`difflib.SequenceMatcher` before anything is compared, so one extra
    event in one run shifts nothing: the runs are judged pair by aligned pair,
    gaps are reported as ``extra_events`` (or ``length`` at the tail), and the
    report says whether the streams re-align after the first difference.

    Args:
        events_a: Events of the first run.
        events_b: Events of the second run.
        threshold: Similarity below which message text counts as different.
        compare_tool_input: Treat differing arguments to the same tool as a
            material difference.

    Returns:
        A :class:`Divergence`. ``index`` is ``None`` when the runs match all
        the way through and have the same length.
    """
    sigs_a = [_signature(event) for event in events_a]
    sigs_b = [_signature(event) for event in events_b]
    opcodes = SequenceMatcher(a=sigs_a, b=sigs_b, autojunk=False).get_opcodes()

    found: Divergence | None = None
    pairs_compared = 0
    aligned_after = 0

    for opcode_index, opcode in enumerate(opcodes):
        tag, a_start, a_end, b_start, _b_end = opcode

        if tag == "equal":
            if found is not None:
                aligned_after += a_end - a_start
                continue
            for offset in range(a_end - a_start):
                candidate = _compare_pair(
                    events_a[a_start + offset],
                    events_b[b_start + offset],
                    threshold=threshold,
                    compare_tool_input=compare_tool_input,
                )
                if candidate is not None:
                    candidate.index_b = events_b[b_start + offset].index
                    candidate.compared_events = pairs_compared + offset + 1
                    found = candidate
                    aligned_after = a_end - (a_start + offset) - 1
                    break
                pairs_compared += 1
            continue

        if found is not None:
            continue

        if tag == "replace":
            candidate = _compare_pair(
                events_a[a_start],
                events_b[b_start],
                threshold=threshold,
                compare_tool_input=compare_tool_input,
            )
            if candidate is None:  # pragma: no cover - unequal signatures always compare unequal
                continue
            candidate.index_b = events_b[b_start].index
            candidate.compared_events = pairs_compared + 1
            found = candidate
            continue

        # "delete" or "insert": events only one run has.
        found = _gap_divergence(
            opcode,
            events_a,
            events_b,
            is_tail=opcode_index == len(opcodes) - 1,
            pairs_before=pairs_compared,
        )

    if found is None:
        return Divergence(
            index=None,
            detail="runs are identical under the current threshold",
            compared_events=pairs_compared,
        )

    found.realigned = aligned_after > 0
    found.aligned_after = aligned_after
    return found
