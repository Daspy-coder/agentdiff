"""Tests for the per-run summary table."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

from agentdiff.adapters import load_transcript
from agentdiff.models import Transcript
from agentdiff.rules import Rules
from agentdiff.summary import excerpt, summarise


def test_summary_counts_turns_messages_tools_and_tokens(fixtures: Path, rules: Rules) -> None:
    summary = summarise(load_transcript(fixtures / "identical_a.jsonl"), rules)

    assert summary.turns == 4
    assert summary.assistant_messages == 2
    assert summary.user_messages == 1
    assert summary.tool_calls == 1
    assert summary.distinct_tools == ["shell"]
    assert summary.tool_counts == {"shell": 1}
    assert summary.total_tokens == 24 + 31 + 27
    assert summary.duration_seconds == 12.0
    assert summary.errors == []


def test_tool_errors_are_detected_in_results(fixtures: Path, rules: Rules) -> None:
    summary = summarise(load_transcript(fixtures / "tool_errors.jsonl"), rules)

    assert [error.index for error in summary.errors] == [2, 4, 5]
    assert summary.tool_calls == 3
    # Each finding names the pattern that matched, so a noisy rule is traceable.
    assert all(error.pattern for error in summary.errors)
    assert "shop_core.whl" in summary.errors[1].excerpt


def test_absent_tokens_and_timestamps_report_as_unknown(fixtures: Path, rules: Rules) -> None:
    summary = summarise(load_transcript(fixtures / "malformed.jsonl"), rules)

    assert summary.total_tokens is None
    assert summary.duration_seconds is None
    assert summary.started_at is None
    assert len(summary.warnings) == 3


def test_empty_run_summarises_without_error(fixtures: Path, rules: Rules) -> None:
    summary = summarise(load_transcript(fixtures / "empty.jsonl"), rules)

    assert summary.turns == 0
    assert summary.tool_calls == 0
    assert summary.total_tokens is None
    assert summary.duration_seconds is None


def test_duration_tolerates_mixed_aware_and_naive_timestamps(
    make_transcript: Callable[..., Transcript], rules: Rules
) -> None:
    """Real logs mix offsets; normalising must not raise."""
    transcript = make_transcript(
        [
            {"role": "user", "content": "go", "timestamp": "2026-02-11T09:00:00+00:00"},
            {"role": "assistant", "content": "done", "timestamp": "2026-02-11 09:00:30"},
        ]
    )

    summary = summarise(transcript, rules)

    assert summary.duration_seconds == 30.0


def test_single_timestamp_yields_no_duration(
    make_transcript: Callable[..., Transcript], rules: Rules
) -> None:
    transcript = make_transcript(
        [{"role": "user", "content": "go", "timestamp": "2026-02-11T09:00:00Z"}]
    )

    summary = summarise(transcript, rules)

    assert summary.started_at is not None
    assert summary.duration_seconds is None


def test_unnamed_tool_events_still_count(
    make_transcript: Callable[..., Transcript], rules: Rules
) -> None:
    transcript = make_transcript([{"role": "tool", "tool_result": "8 passed"}])

    summary = summarise(transcript, rules)

    assert summary.tool_calls == 1
    assert summary.tool_counts == {"<unnamed>": 1}


def test_excerpt_collapses_whitespace_and_clips() -> None:
    assert excerpt("a\n  b\tc") == "a b c"
    clipped = excerpt("x" * 50, limit=10)
    assert len(clipped) == 10
    assert clipped.endswith("…")


def test_summary_serialises_to_json_ready_dict(fixtures: Path, rules: Rules) -> None:
    payload = summarise(load_transcript(fixtures / "tool_errors.jsonl"), rules).to_dict()

    assert payload["name"] == "tool_errors.jsonl"
    assert payload["distinct_tools"] == ["shell"]
    assert len(payload["errors"]) == 3
    assert payload["started_at"] is not None
