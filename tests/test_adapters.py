"""Tests for the framing and adapter layer."""

from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path

import pytest

from agentdiff.adapters import (
    TranscriptError,
    coerce_mapping,
    coerce_text,
    coerce_timestamp,
    coerce_tokens,
    frame_records,
    load_transcript,
    parse_transcript,
)
from agentdiff.models import normalise_role


def test_native_jsonl_is_parsed_field_by_field(fixtures: Path) -> None:
    transcript = load_transcript(fixtures / "identical_a.jsonl")

    assert transcript.adapter == "native"
    assert [event.role for event in transcript.events] == [
        "user",
        "assistant",
        "tool",
        "assistant",
    ]
    tool_event = transcript.events[2]
    assert tool_event.tool_name == "shell"
    assert tool_event.tool_input == {"command": "pytest -q tests/test_discount.py"}
    assert tool_event.tool_result == "8 passed in 0.41s"
    assert tool_event.timestamp == datetime(2026, 2, 11, 9, 0, 9, tzinfo=UTC)
    assert transcript.events[0].tokens == 24
    assert transcript.warnings == []


def test_json_array_framing_matches_jsonl(fixtures: Path) -> None:
    """The same run stored as a JSON array yields identical events."""
    from_jsonl = load_transcript(fixtures / "identical_a.jsonl")
    from_array = load_transcript(fixtures / "identical_array.json")

    assert [(e.role, e.content, e.tool_name) for e in from_array.events] == [
        (e.role, e.content, e.tool_name) for e in from_jsonl.events
    ]


def test_malformed_lines_are_skipped_with_warnings(fixtures: Path) -> None:
    """One unparseable line must not cost us the rest of the run."""
    transcript = load_transcript(fixtures / "malformed.jsonl")

    assert len(transcript.events) == 3
    assert [event.role for event in transcript.events] == ["user", "tool", "assistant"]
    assert len(transcript.warnings) == 3
    assert any("line 2" in warning and "invalid JSON" in warning for warning in transcript.warnings)
    assert any("line 3" in warning and "JSON object" in warning for warning in transcript.warnings)
    assert any("line 6" in warning for warning in transcript.warnings)


def test_empty_transcript_parses_to_nothing(fixtures: Path) -> None:
    transcript = load_transcript(fixtures / "empty.jsonl")

    assert transcript.events == []
    assert transcript.warnings == []
    assert len(transcript) == 0


def test_chat_messages_adapter_flattens_tool_calls(fixtures: Path) -> None:
    """The alternate adapter proves the seam: tool_calls become tool events."""
    transcript = load_transcript(fixtures / "chat_messages.json")

    assert transcript.adapter == "chat-messages"
    assert [event.role for event in transcript.events] == [
        "user",
        "assistant",
        "tool",
        "assistant",
        "tool",
        "assistant",
    ]
    read_file = transcript.events[2]
    assert read_file.tool_name == "read_file"
    assert read_file.tool_input == {"path": "src/shop/discount.py"}
    assert read_file.tool_result is not None
    assert "apply_coupons" in read_file.tool_result

    shell = transcript.events[4]
    assert shell.tool_name == "shell"
    assert shell.tool_result == "8 passed in 0.39s"


def test_forced_adapter_overrides_detection(fixtures: Path) -> None:
    """--adapter native reads a chat log literally, without flattening."""
    forced = load_transcript(fixtures / "chat_messages.json", adapter="native")

    assert forced.adapter == "native"
    assert len(forced.events) == 6
    # The tool results arrive as message content, so no event carries one.
    assert all(event.tool_result is None for event in forced.events)


def test_unknown_adapter_is_rejected(fixtures: Path) -> None:
    with pytest.raises(TranscriptError, match="unknown adapter"):
        load_transcript(fixtures / "identical_a.jsonl", adapter="nope")


def test_missing_transcript_is_rejected(tmp_path: Path) -> None:
    with pytest.raises(TranscriptError, match="no such transcript"):
        load_transcript(tmp_path / "absent.jsonl")


def test_messages_object_framing_is_detected() -> None:
    framed = frame_records('{"messages": [{"role": "user", "content": "hi"}]}')

    assert framed.framing == "json-object:messages"
    assert framed.records == [{"role": "user", "content": "hi"}]


def test_non_object_array_entries_are_warned_about() -> None:
    framed = frame_records('[{"role": "user"}, "stray", 7]')

    assert len(framed.records) == 1
    assert len(framed.warnings) == 2


def test_tool_message_without_call_id_attaches_to_the_open_call() -> None:
    """Chat logs in the wild omit tool_call_id; fall back to the open call."""
    transcript = parse_transcript(
        '{"messages": ['
        '{"role": "assistant", "content": "", "tool_calls": '
        '[{"function": {"name": "shell", "arguments": "{\\"command\\": \\"ls\\"}"}}]},'
        '{"role": "tool", "content": "src/"}'
        "]}"
    )

    assert transcript.adapter == "chat-messages"
    assert transcript.events[1].tool_name == "shell"
    assert transcript.events[1].tool_result == "src/"


def test_orphan_tool_message_becomes_its_own_event() -> None:
    transcript = parse_transcript(
        '{"messages": [{"role": "tool", "tool_call_id": "x", "name": "shell", '
        '"content": "8 passed"}]}'
    )

    assert transcript.adapter == "chat-messages"
    assert len(transcript.events) == 1
    assert transcript.events[0].tool_name == "shell"
    assert transcript.events[0].tool_result == "8 passed"


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        ("plain", "plain"),
        (None, ""),
        ([{"type": "text", "text": "a"}, {"type": "text", "text": "b"}], "a\nb"),
        (["a", "b"], "a\nb"),
        ({"text": "nested"}, "nested"),
    ],
)
def test_coerce_text_handles_provider_shapes(value: object, expected: str) -> None:
    assert coerce_text(value) == expected


def test_coerce_timestamp_accepts_iso_epoch_and_rejects_junk() -> None:
    assert coerce_timestamp("2026-02-11T09:00:00Z") == datetime(2026, 2, 11, 9, 0, tzinfo=UTC)
    assert coerce_timestamp("2026-02-11 09:00:00") == datetime(2026, 2, 11, 9, 0)
    assert coerce_timestamp(1770800000) is not None
    assert coerce_timestamp("not a time") is None
    assert coerce_timestamp(None) is None
    assert coerce_timestamp(True) is None


def test_coerce_tokens_sums_usage_dicts() -> None:
    assert coerce_tokens(120) == 120
    assert coerce_tokens("120") == 120
    assert coerce_tokens({"input_tokens": 100, "output_tokens": 20}) == 120
    assert coerce_tokens({"total_tokens": 7}) == 7
    assert coerce_tokens("many") is None
    assert coerce_tokens(None) is None


def test_coerce_mapping_parses_json_strings() -> None:
    assert coerce_mapping('{"path": "a.py"}') == {"path": "a.py"}
    assert coerce_mapping("not json") == {"_raw": "not json"}
    assert coerce_mapping({"path": "a.py"}) == {"path": "a.py"}
    assert coerce_mapping(None) == {}


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        ("assistant", "assistant"),
        ("Human", "user"),
        ("model", "assistant"),
        ("function", "tool"),
        ("system", "system"),
        ("wat", "unknown"),
        (None, "unknown"),
    ],
)
def test_role_aliases_are_normalised(value: object, expected: str) -> None:
    assert normalise_role(value) == expected
