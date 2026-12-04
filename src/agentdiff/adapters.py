"""Transcript adapters: turn whatever shape a run was logged in into events.

Reading a transcript happens in two stages.

1. *Framing* (:func:`frame_records`) decides how the bytes on disk carry
   records: JSON Lines, a top-level JSON array, or a JSON object with a
   ``messages`` array. Malformed JSONL lines are collected as warnings rather
   than aborting the read.
2. *Adaptation* (an :class:`Adapter`) maps those records onto
   :class:`~agentdiff.models.Event`. Adapters are tried in registration order
   and the first whose :meth:`Adapter.detect` returns ``True`` wins;
   :class:`NativeEventAdapter` is last and accepts everything.

To support a new log shape, write an adapter and add it to :data:`ADAPTERS`.
Nothing else in the package needs to change.
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Protocol, runtime_checkable

from agentdiff.models import Event, Transcript, normalise_role

Record = dict[str, Any]


class TranscriptError(Exception):
    """Raised when a transcript cannot be read at all."""


@dataclass(slots=True)
class FramedDocument:
    """Records pulled out of a file, plus the problems found on the way."""

    records: list[Record]
    framing: str
    warnings: list[str]


@runtime_checkable
class Adapter(Protocol):
    """Maps a list of raw records onto normalised events."""

    name: str

    def detect(self, records: Sequence[Record]) -> bool:
        """Return True when this adapter recognises the record shape."""

    def convert(self, records: Sequence[Record]) -> list[Event]:
        """Convert recognised records into events, in run order."""


# --------------------------------------------------------------------------- #
# Field coercion helpers
# --------------------------------------------------------------------------- #

_TIMESTAMP_FORMATS = (
    "%Y-%m-%dT%H:%M:%S.%f%z",
    "%Y-%m-%dT%H:%M:%S%z",
    "%Y-%m-%dT%H:%M:%S.%f",
    "%Y-%m-%dT%H:%M:%S",
    "%Y-%m-%d %H:%M:%S.%f",
    "%Y-%m-%d %H:%M:%S",
)


def coerce_text(value: object) -> str:
    """Flatten a content field into text.

    Handles plain strings, ``None``, and the block lists used by several
    providers (``[{"type": "text", "text": "..."}]``).
    """
    if value is None:
        return ""
    if isinstance(value, str):
        return value
    if isinstance(value, list):
        parts: list[str] = []
        for item in value:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, dict):
                text = item.get("text") or item.get("content")
                if isinstance(text, str):
                    parts.append(text)
        return "\n".join(parts)
    if isinstance(value, dict):
        text = value.get("text") or value.get("content")
        if isinstance(text, str):
            return text
    return str(value)


def coerce_timestamp(value: object) -> datetime | None:
    """Parse a timestamp field, returning ``None`` when it is unusable.

    Accepts ISO-8601 strings (``Z`` suffix included) and numeric Unix epochs.
    """
    if isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        try:
            return datetime.fromtimestamp(float(value))
        except (OverflowError, OSError, ValueError):
            return None
    if not isinstance(value, str) or not value.strip():
        return None
    text = value.strip().replace("Z", "+00:00")
    try:
        return datetime.fromisoformat(text)
    except ValueError:
        pass
    for fmt in _TIMESTAMP_FORMATS:
        try:
            return datetime.strptime(text, fmt)
        except ValueError:
            continue
    return None


def coerce_tokens(value: object) -> int | None:
    """Parse a token count, tolerating strings and nested usage dicts."""
    if isinstance(value, bool):
        return None
    if isinstance(value, int):
        return value
    if isinstance(value, float):
        return int(value)
    if isinstance(value, str):
        try:
            return int(value.strip())
        except ValueError:
            return None
    if isinstance(value, dict):
        for key in ("total_tokens", "total", "tokens"):
            nested = value.get(key)
            if isinstance(nested, (int, float)) and not isinstance(nested, bool):
                return int(nested)
        parts = [
            value.get("input_tokens"),
            value.get("output_tokens"),
            value.get("prompt_tokens"),
            value.get("completion_tokens"),
        ]
        numbers = [int(p) for p in parts if isinstance(p, (int, float)) and not isinstance(p, bool)]
        if numbers:
            return sum(numbers)
    return None


def coerce_mapping(value: object) -> dict[str, Any]:
    """Return a dict for a tool-input field, parsing a JSON string if needed."""
    if isinstance(value, dict):
        return {str(k): v for k, v in value.items()}
    if isinstance(value, str) and value.strip():
        try:
            parsed = json.loads(value)
        except json.JSONDecodeError:
            return {"_raw": value}
        if isinstance(parsed, dict):
            return {str(k): v for k, v in parsed.items()}
        return {"_raw": value}
    return {}


def _first_present(record: Record, keys: Sequence[str]) -> object:
    for key in keys:
        if key in record:
            return record[key]
    return None


# --------------------------------------------------------------------------- #
# Adapters
# --------------------------------------------------------------------------- #


class NativeEventAdapter:
    """The documented ``agentdiff`` schema: one record per event.

    ``{"role", "content", "tool_name", "tool_input", "tool_result",
    "timestamp", "tokens"}``, every field optional. A handful of common
    aliases are accepted so near-miss logs load without preprocessing.
    """

    name = "native"

    _ROLE_KEYS = ("role", "type", "speaker")
    _CONTENT_KEYS = ("content", "text", "message")
    _TOOL_NAME_KEYS = ("tool_name", "tool", "name", "function")
    _TOOL_INPUT_KEYS = ("tool_input", "tool_args", "arguments", "input")
    _TOOL_RESULT_KEYS = ("tool_result", "result", "output", "observation")
    _TIMESTAMP_KEYS = ("timestamp", "time", "ts", "created_at")
    _TOKEN_KEYS = ("tokens", "total_tokens", "usage")

    def detect(self, records: Sequence[Record]) -> bool:  # noqa: ARG002 - fallback adapter
        """Accept anything: this adapter is the fallback."""
        return True

    def convert(self, records: Sequence[Record]) -> list[Event]:
        events: list[Event] = []
        for index, record in enumerate(records):
            tool_name = _first_present(record, self._TOOL_NAME_KEYS)
            events.append(
                Event(
                    index=index,
                    role=normalise_role(_first_present(record, self._ROLE_KEYS)),
                    content=coerce_text(_first_present(record, self._CONTENT_KEYS)),
                    tool_name=(
                        tool_name.strip() if isinstance(tool_name, str) and tool_name else None
                    ),
                    tool_input=coerce_mapping(_first_present(record, self._TOOL_INPUT_KEYS)),
                    tool_result=self._result(record),
                    timestamp=coerce_timestamp(_first_present(record, self._TIMESTAMP_KEYS)),
                    tokens=coerce_tokens(_first_present(record, self._TOKEN_KEYS)),
                    raw=dict(record),
                )
            )
        return events

    def _result(self, record: Record) -> str | None:
        value = _first_present(record, self._TOOL_RESULT_KEYS)
        if value is None:
            return None
        return coerce_text(value)


class ChatMessagesAdapter:
    """OpenAI-style chat logs: messages carrying ``tool_calls``.

    An assistant message with ``tool_calls`` becomes one assistant event
    followed by one tool event per call, and a later ``role: "tool"`` message
    fills in that call's result (matched on ``tool_call_id`` when present).
    This flattening is what lets the rest of the package treat a chat log and
    a native event log identically.
    """

    name = "chat-messages"

    def detect(self, records: Sequence[Record]) -> bool:
        return any(
            isinstance(record.get("tool_calls"), list) or "tool_call_id" in record
            for record in records
        )

    def convert(self, records: Sequence[Record]) -> list[Event]:
        events: list[Event] = []
        pending: dict[str, int] = {}

        for record in records:
            role = normalise_role(record.get("role"))
            timestamp = coerce_timestamp(
                record.get("timestamp") or record.get("created_at") or record.get("time")
            )
            tokens = coerce_tokens(record.get("usage") or record.get("tokens"))
            content = coerce_text(record.get("content"))

            if role == "tool":
                self._attach_result(events, pending, record, content, timestamp)
                continue

            events.append(
                Event(
                    index=len(events),
                    role=role,
                    content=content,
                    timestamp=timestamp,
                    tokens=tokens,
                    raw=dict(record),
                )
            )

            tool_calls = record.get("tool_calls")
            if not isinstance(tool_calls, list):
                continue
            for call in tool_calls:
                if not isinstance(call, dict):
                    continue
                function = call.get("function") if isinstance(call.get("function"), dict) else call
                name = function.get("name") if isinstance(function, dict) else None
                arguments = function.get("arguments") if isinstance(function, dict) else None
                events.append(
                    Event(
                        index=len(events),
                        role="tool",
                        content="",
                        tool_name=str(name) if isinstance(name, str) and name else None,
                        tool_input=coerce_mapping(arguments),
                        tool_result=None,
                        timestamp=timestamp,
                        raw=dict(call),
                    )
                )
                call_id = call.get("id")
                if isinstance(call_id, str) and call_id:
                    pending[call_id] = len(events) - 1

        return events

    def _attach_result(
        self,
        events: list[Event],
        pending: dict[str, int],
        record: Record,
        content: str,
        timestamp: datetime | None,
    ) -> None:
        """Route a ``role: "tool"`` message onto the call it answers."""
        call_id = record.get("tool_call_id")
        target: int | None = None
        if isinstance(call_id, str) and call_id in pending:
            target = pending.pop(call_id)
        else:
            for candidate in reversed(events):
                if candidate.role == "tool" and candidate.tool_result is None:
                    target = candidate.index
                    break
        if target is None:
            events.append(
                Event(
                    index=len(events),
                    role="tool",
                    content="",
                    tool_name=self._name_of(record),
                    tool_result=content,
                    timestamp=timestamp,
                    raw=dict(record),
                )
            )
            return
        events[target].tool_result = content
        if events[target].tool_name is None:
            events[target].tool_name = self._name_of(record)

    @staticmethod
    def _name_of(record: Record) -> str | None:
        name = record.get("name") or record.get("tool_name")
        return str(name) if isinstance(name, str) and name else None


#: Adapters in priority order. The fallback must stay last.
ADAPTERS: tuple[Adapter, ...] = (ChatMessagesAdapter(), NativeEventAdapter())


def adapter_by_name(name: str) -> Adapter:
    """Look up an adapter by its ``name``."""
    for adapter in ADAPTERS:
        if adapter.name == name:
            return adapter
    known = ", ".join(adapter.name for adapter in ADAPTERS)
    raise TranscriptError(f"unknown adapter {name!r}; available adapters: {known}")


def select_adapter(records: Sequence[Record]) -> Adapter:
    """Pick the first adapter that recognises ``records``."""
    for adapter in ADAPTERS:
        if adapter.detect(records):
            return adapter
    return ADAPTERS[-1]


# --------------------------------------------------------------------------- #
# Framing
# --------------------------------------------------------------------------- #


def frame_records(text: str) -> FramedDocument:
    """Pull records out of raw transcript text.

    A document that parses as JSON is read as an array of records, or as an
    object with a ``messages`` / ``events`` / ``transcript`` array. Otherwise
    the text is read as JSON Lines: each non-blank line is one record, and a
    line that does not parse, or that is not a JSON object, is skipped with a
    warning so one bad line cannot lose the rest of the run.
    """
    stripped = text.strip()
    if not stripped:
        return FramedDocument(records=[], framing="empty", warnings=[])

    document: object | None = None
    try:
        document = json.loads(stripped)
    except json.JSONDecodeError:
        document = None

    if isinstance(document, list):
        records, warnings = _records_from_list(document, "array")
        return FramedDocument(records=records, framing="json-array", warnings=warnings)

    if isinstance(document, dict):
        for key in ("messages", "events", "transcript"):
            nested = document.get(key)
            if isinstance(nested, list):
                records, warnings = _records_from_list(nested, f"object.{key}")
                return FramedDocument(
                    records=records, framing=f"json-object:{key}", warnings=warnings
                )
        return FramedDocument(records=[dict(document)], framing="json-object", warnings=[])

    return _frame_jsonl(text)


def _records_from_list(items: Sequence[object], where: str) -> tuple[list[Record], list[str]]:
    records: list[Record] = []
    warnings: list[str] = []
    for position, item in enumerate(items):
        if isinstance(item, dict):
            records.append({str(k): v for k, v in item.items()})
        else:
            warnings.append(
                f"skipped {where}[{position}]: expected a JSON object, got {type(item).__name__}"
            )
    return records, warnings


def _frame_jsonl(text: str) -> FramedDocument:
    records: list[Record] = []
    warnings: list[str] = []
    for line_number, line in enumerate(text.splitlines(), start=1):
        candidate = line.strip()
        if not candidate:
            continue
        try:
            parsed = json.loads(candidate)
        except json.JSONDecodeError as exc:
            warnings.append(f"skipped line {line_number}: invalid JSON ({exc.msg})")
            continue
        if not isinstance(parsed, dict):
            warnings.append(
                f"skipped line {line_number}: expected a JSON object, got {type(parsed).__name__}"
            )
            continue
        records.append({str(k): v for k, v in parsed.items()})
    return FramedDocument(records=records, framing="jsonl", warnings=warnings)


def load_transcript(
    path: str | Path,
    *,
    name: str | None = None,
    adapter: str | None = None,
) -> Transcript:
    """Read a transcript from disk.

    Args:
        path: File to read.
        name: Label used in reports; defaults to the file name.
        adapter: Force a specific adapter instead of auto-detecting.

    Raises:
        TranscriptError: The file is missing, unreadable, the named adapter
            does not exist, or nothing in the file could be parsed.

    A file with some malformed records still loads: the bad ones are skipped
    and reported as warnings. A file where *nothing* parsed is treated as bad
    input instead, so a caller never receives an all-zero report that is
    indistinguishable from an empty run.
    """
    file_path = Path(path)
    try:
        text = file_path.read_text(encoding="utf-8")
    except FileNotFoundError as exc:
        raise TranscriptError(f"no such transcript: {file_path}") from exc
    except OSError as exc:
        raise TranscriptError(f"cannot read {file_path}: {exc}") from exc
    except UnicodeDecodeError as exc:
        raise TranscriptError(f"{file_path} is not valid UTF-8 text: {exc}") from exc

    transcript = parse_transcript(text, name=name or file_path.name, adapter=adapter)
    if not transcript.events and transcript.warnings:
        detail = "; ".join(transcript.warnings[:3])
        raise TranscriptError(f"no usable records in {file_path}: {detail}")
    return transcript


def parse_transcript(
    text: str,
    *,
    name: str = "<transcript>",
    adapter: str | None = None,
) -> Transcript:
    """Parse transcript text that has already been read into memory."""
    framed = frame_records(text)
    chosen = adapter_by_name(adapter) if adapter else select_adapter(framed.records)
    events = chosen.convert(framed.records)
    return Transcript(
        name=name,
        events=events,
        adapter=chosen.name,
        warnings=list(framed.warnings),
    )
