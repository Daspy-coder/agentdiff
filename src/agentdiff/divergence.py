"""Tool-usage diff and divergence-point detection.

"Material difference" is defined precisely, because a loose definition makes
the whole report untrustworthy. Walking the two event streams in lockstep, the
events at index *i* differ materially when any of the following holds:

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
``length``
    The streams agree up to the end of the shorter run, which stopped early.

The first index that satisfies one of these is the divergence point. Runs that
satisfy none of them, and are the same length, are reported as identical.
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
    """Where and why two runs first differ materially."""

    index: int | None
    reason: DivergenceReason | None = None
    detail: str = ""
    similarity: float | None = None
    excerpt_a: str = ""
    excerpt_b: str = ""
    compared_events: int = 0

    @property
    def identical(self) -> bool:
        """True when no material difference was found."""
        return self.index is None

    def to_dict(self) -> dict[str, Any]:
        return {
            "identical": self.identical,
            "index": self.index,
            "reason": self.reason,
            "detail": self.detail,
            "similarity": self.similarity,
            "excerpt_a": self.excerpt_a,
            "excerpt_b": self.excerpt_b,
            "compared_events": self.compared_events,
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


def find_divergence(
    events_a: list[Event],
    events_b: list[Event],
    *,
    threshold: float,
    compare_tool_input: bool = True,
) -> Divergence:
    """Find the first index at which the two runs differ materially.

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
    overlap = min(len(events_a), len(events_b))

    for position in range(overlap):
        found = _compare_pair(
            events_a[position],
            events_b[position],
            threshold=threshold,
            compare_tool_input=compare_tool_input,
        )
        if found is not None:
            found.compared_events = position + 1
            return found

    if len(events_a) != len(events_b):
        longer, which = (events_a, "A") if len(events_a) > len(events_b) else (events_b, "B")
        extra = longer[overlap]
        detail = (
            f"runs agree for {overlap} event(s); run {which} continues with "
            f"{len(longer) - overlap} more event(s)"
        )
        return Divergence(
            index=overlap,
            reason="length",
            detail=detail,
            excerpt_a=excerpt(extra.content or extra.tool_result or "") if which == "A" else "",
            excerpt_b=excerpt(extra.content or extra.tool_result or "") if which == "B" else "",
            compared_events=overlap,
        )

    return Divergence(
        index=None, detail="runs are identical under the current threshold", compared_events=overlap
    )
