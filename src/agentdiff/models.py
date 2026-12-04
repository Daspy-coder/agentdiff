"""Core data model shared by the adapters, the analysers and the renderers.

Everything downstream of :mod:`agentdiff.adapters` works on :class:`Event`
objects, so adding support for a new transcript shape never touches the
analysis code.
"""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Literal

Role = Literal["user", "assistant", "tool", "system", "unknown"]

KNOWN_ROLES: frozenset[str] = frozenset({"user", "assistant", "tool", "system"})


def normalise_role(value: object) -> Role:
    """Map an arbitrary ``role`` value onto a known role.

    Unrecognised and missing roles become ``"unknown"`` rather than raising:
    a transcript with odd roles should still be summarisable.
    """
    if not isinstance(value, str):
        return "unknown"
    lowered = value.strip().lower()
    if lowered in KNOWN_ROLES:
        # The membership test above narrows the value for callers, but not for
        # the type checker, hence the explicit branches.
        if lowered == "user":
            return "user"
        if lowered == "assistant":
            return "assistant"
        if lowered == "tool":
            return "tool"
        return "system"
    if lowered in {"human", "prompt"}:
        return "user"
    if lowered in {"ai", "model", "agent"}:
        return "assistant"
    if lowered in {"function", "tool_result", "observation"}:
        return "tool"
    return "unknown"


@dataclass(slots=True)
class Event:
    """One normalised event from a transcript.

    Attributes:
        index: Zero-based position in the run's event stream.
        role: Who produced the event.
        content: Free text attached to the event (may be empty).
        tool_name: Name of the tool invoked, when the event is a tool call.
        tool_input: Arguments the tool was called with.
        tool_result: Text the tool returned, when known.
        timestamp: Parsed event time, when the source provided a usable one.
        tokens: Token count reported by the source, when present.
        raw: The original record, kept so adapters stay lossless.
    """

    index: int
    role: Role = "unknown"
    content: str = ""
    tool_name: str | None = None
    tool_input: dict[str, Any] = field(default_factory=dict)
    tool_result: str | None = None
    timestamp: datetime | None = None
    tokens: int | None = None
    raw: dict[str, Any] = field(default_factory=dict)

    @property
    def is_tool_call(self) -> bool:
        """True when the event represents a tool invocation."""
        return self.tool_name is not None or self.role == "tool"

    @property
    def comparable_text(self) -> str:
        """Text used when measuring how similar two events are."""
        return " ".join(self.content.split())


@dataclass(slots=True)
class Transcript:
    """A parsed run: a label, its events and any non-fatal parse problems."""

    name: str
    events: list[Event] = field(default_factory=list)
    adapter: str = "unknown"
    warnings: list[str] = field(default_factory=list)

    def __len__(self) -> int:
        return len(self.events)

    def __iter__(self) -> Iterator[Event]:
        return iter(self.events)
