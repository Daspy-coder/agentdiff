"""Per-run statistics: the "what happened in this run" half of a comparison."""

from __future__ import annotations

import re
from collections import Counter
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Any

from agentdiff.models import Event, Transcript
from agentdiff.rules import Rules

EXCERPT_LENGTH = 160


def excerpt(text: str, limit: int = EXCERPT_LENGTH) -> str:
    """Collapse whitespace and clip ``text`` to ``limit`` characters."""
    collapsed = " ".join(text.split())
    if len(collapsed) <= limit:
        return collapsed
    return collapsed[: limit - 1].rstrip() + "…"


def naive_utc(moment: datetime) -> datetime:
    """Drop timezone information, converting to UTC first when present.

    Transcripts routinely mix aware and naive timestamps; normalising lets the
    whole run be ordered without a ``TypeError``.
    """
    if moment.tzinfo is None:
        return moment
    return moment.astimezone(UTC).replace(tzinfo=None)


@dataclass(slots=True)
class ToolErrorFinding:
    """A tool result that matched one of the configured error patterns."""

    index: int
    tool_name: str | None
    pattern: str
    excerpt: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "index": self.index,
            "tool_name": self.tool_name,
            "pattern": self.pattern,
            "excerpt": self.excerpt,
        }


@dataclass(slots=True)
class RunSummary:
    """Aggregate statistics for a single run.

    ``turns`` counts every event in the run's stream (one JSONL line is one
    turn step), which is the only turn definition that holds for a permissive
    schema where a record may be a message or a tool call.
    """

    name: str
    adapter: str
    turns: int = 0
    assistant_messages: int = 0
    user_messages: int = 0
    tool_calls: int = 0
    tool_counts: dict[str, int] = field(default_factory=dict)
    total_tokens: int | None = None
    duration_seconds: float | None = None
    started_at: datetime | None = None
    ended_at: datetime | None = None
    errors: list[ToolErrorFinding] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)

    @property
    def distinct_tools(self) -> list[str]:
        """Tool names used in the run, sorted."""
        return sorted(self.tool_counts)

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "adapter": self.adapter,
            "turns": self.turns,
            "assistant_messages": self.assistant_messages,
            "user_messages": self.user_messages,
            "tool_calls": self.tool_calls,
            "distinct_tools": self.distinct_tools,
            "tool_counts": dict(sorted(self.tool_counts.items())),
            "total_tokens": self.total_tokens,
            "duration_seconds": self.duration_seconds,
            "started_at": self.started_at.isoformat() if self.started_at else None,
            "ended_at": self.ended_at.isoformat() if self.ended_at else None,
            "errors": [error.to_dict() for error in self.errors],
            "warnings": list(self.warnings),
        }


def find_error_pattern(text: str, patterns: list[re.Pattern[str]]) -> re.Pattern[str] | None:
    """Return the first error pattern matching ``text``, if any."""
    for pattern in patterns:
        if pattern.search(text):
            return pattern
    return None


def is_error_result(event: Event, rules: Rules) -> bool:
    """True when the event's tool result looks like a failure."""
    if not event.tool_result:
        return False
    return find_error_pattern(event.tool_result, rules.error_patterns) is not None


def summarise(transcript: Transcript, rules: Rules) -> RunSummary:
    """Compute the per-run summary table for one transcript."""
    summary = RunSummary(
        name=transcript.name,
        adapter=transcript.adapter,
        turns=len(transcript.events),
        warnings=list(transcript.warnings),
    )

    tool_counter: Counter[str] = Counter()
    token_values: list[int] = []
    moments: list[datetime] = []

    for event in transcript.events:
        if event.role == "assistant":
            summary.assistant_messages += 1
        elif event.role == "user":
            summary.user_messages += 1

        if event.tool_name is not None:
            summary.tool_calls += 1
            tool_counter[event.tool_name] += 1
        elif event.role == "tool":
            summary.tool_calls += 1
            tool_counter["<unnamed>"] += 1

        if event.tokens is not None:
            token_values.append(event.tokens)

        if event.timestamp is not None:
            moments.append(naive_utc(event.timestamp))

        if event.tool_result:
            pattern = find_error_pattern(event.tool_result, rules.error_patterns)
            if pattern is not None:
                summary.errors.append(
                    ToolErrorFinding(
                        index=event.index,
                        tool_name=event.tool_name,
                        pattern=pattern.pattern,
                        excerpt=excerpt(event.tool_result),
                    )
                )

    summary.tool_counts = dict(tool_counter)
    summary.total_tokens = sum(token_values) if token_values else None

    if moments:
        summary.started_at = min(moments)
        summary.ended_at = max(moments)
        if len(moments) > 1:
            summary.duration_seconds = (summary.ended_at - summary.started_at).total_seconds()

    return summary
