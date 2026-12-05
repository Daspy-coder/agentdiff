"""Tests for the tool-usage diff and the divergence detector."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

from agentdiff.adapters import load_transcript
from agentdiff.divergence import find_divergence, text_similarity, tool_diff
from agentdiff.models import Transcript
from agentdiff.report import compare_runs
from agentdiff.rules import Rules
from agentdiff.summary import summarise


def test_identical_runs_report_no_divergence(fixtures: Path, rules: Rules) -> None:
    a = load_transcript(fixtures / "identical_a.jsonl", name="A")
    b = load_transcript(fixtures / "identical_b.jsonl", name="B")

    report = compare_runs(a, b, rules)

    assert report.divergence.identical is True
    assert report.divergence.index is None
    assert report.divergence.compared_events == 4
    assert report.tools.only_a == []
    assert report.tools.only_b == []


def test_different_tool_at_event_three_is_the_divergence_point(
    fixtures: Path, rules: Rules
) -> None:
    a = load_transcript(fixtures / "diverge_turn3_a.jsonl", name="A")
    b = load_transcript(fixtures / "diverge_turn3_b.jsonl", name="B")

    report = compare_runs(a, b, rules)

    assert report.divergence.index == 3
    assert report.divergence.reason == "tool_name"
    assert "read_file" in report.divergence.detail
    assert "grep" in report.divergence.detail
    assert report.divergence.compared_events == 4


def test_role_mismatch_outranks_text_comparison(
    make_transcript: Callable[..., Transcript], rules: Rules
) -> None:
    a = make_transcript([{"role": "assistant", "content": "same text"}])
    b = make_transcript([{"role": "user", "content": "same text"}])

    divergence = find_divergence(a.events, b.events, threshold=rules.divergence.threshold)

    assert divergence.index == 0
    assert divergence.reason == "role"


def test_threshold_controls_text_sensitivity(
    make_transcript: Callable[..., Transcript],
) -> None:
    a = make_transcript([{"role": "assistant", "content": "I will run the discount tests first."}])
    b = make_transcript([{"role": "assistant", "content": "I will run the discount tests now."}])

    ratio = text_similarity(a.events[0].content, b.events[0].content)
    assert 0.6 < ratio < 1.0

    lenient = find_divergence(a.events, b.events, threshold=0.5)
    strict = find_divergence(a.events, b.events, threshold=0.99)

    assert lenient.identical is True
    assert strict.index == 0
    assert strict.reason == "text_similarity"
    assert strict.similarity is not None
    assert strict.similarity < 0.99


def test_tool_input_difference_is_material_but_can_be_disabled(
    make_transcript: Callable[..., Transcript],
) -> None:
    read = {"role": "tool", "tool_name": "read_file"}
    a = make_transcript([{**read, "tool_input": {"path": "a.py"}}])
    b = make_transcript([{**read, "tool_input": {"path": "b.py"}}])

    with_input = find_divergence(a.events, b.events, threshold=0.6, compare_tool_input=True)
    without_input = find_divergence(a.events, b.events, threshold=0.6, compare_tool_input=False)

    assert with_input.index == 0
    assert with_input.reason == "tool_input"
    assert without_input.identical is True


def test_tool_input_key_order_is_not_a_difference(
    make_transcript: Callable[..., Transcript],
) -> None:
    a = make_transcript(
        [{"role": "tool", "tool_name": "grep", "tool_input": {"path": "src", "pattern": "x"}}]
    )
    b = make_transcript(
        [{"role": "tool", "tool_name": "grep", "tool_input": {"pattern": "x", "path": "src"}}]
    )

    assert find_divergence(a.events, b.events, threshold=0.6).identical is True


def test_one_run_stopping_early_diverges_on_length(
    make_transcript: Callable[..., Transcript],
) -> None:
    events = [
        {"role": "user", "content": "run the tests"},
        {"role": "assistant", "content": "running them now"},
    ]
    ran = {"role": "tool", "tool_name": "shell", "tool_result": "8 passed"}
    a = make_transcript([*events, ran])
    b = make_transcript(events)

    divergence = find_divergence(a.events, b.events, threshold=0.6)

    assert divergence.index == 2
    assert divergence.reason == "length"
    assert "run A continues" in divergence.detail
    assert divergence.excerpt_b == ""


def test_content_presence_difference_is_material(
    make_transcript: Callable[..., Transcript],
) -> None:
    a = make_transcript([{"role": "assistant", "content": "here is my plan"}])
    b = make_transcript([{"role": "assistant", "content": ""}])

    divergence = find_divergence(a.events, b.events, threshold=0.6)

    assert divergence.index == 0
    assert divergence.reason == "content_presence"


def test_text_similarity_edge_cases() -> None:
    assert text_similarity("", "") == 1.0
    assert text_similarity("x", "") == 0.0
    assert text_similarity("same", "same") == 1.0
    assert text_similarity("a  b\nc", "a b c") == 1.0


def test_tool_diff_splits_exclusive_and_shared_tools(fixtures: Path, rules: Rules) -> None:
    a = summarise(load_transcript(fixtures / "diverge_turn3_a.jsonl", name="A"), rules)
    b = summarise(load_transcript(fixtures / "diverge_turn3_b.jsonl", name="B"), rules)

    diff = tool_diff(a, b)

    assert diff.only_a == ["read_file"]
    assert diff.only_b == ["grep"]
    assert diff.shared == ["shell"]
    assert diff.counts["shell"] == (1, 1)
    assert diff.differing_counts == []


def test_tool_diff_flags_differing_counts(examples: Path, rules: Rules) -> None:
    a = summarise(load_transcript(examples / "run-baseline.jsonl", name="A"), rules)
    b = summarise(load_transcript(examples / "run-candidate.jsonl", name="B"), rules)

    diff = tool_diff(a, b)

    assert diff.differing_counts == ["shell"]
    assert diff.counts["shell"] == (2, 1)
    assert diff.to_dict()["counts"]["shell"] == {"a": 2, "b": 1}


def test_two_empty_runs_are_identical(fixtures: Path, rules: Rules) -> None:
    empty = load_transcript(fixtures / "empty.jsonl")

    report = compare_runs(empty, empty, rules)

    assert report.divergence.identical is True
    assert report.divergence.compared_events == 0


def test_an_extra_event_midstream_does_not_shift_the_comparison(
    make_transcript: Callable[..., Transcript],
) -> None:
    """One inserted read must be reported as the difference, not everything after it."""
    shared_tail = [
        {"role": "tool", "tool_name": "shell", "tool_input": {"cmd": "pytest"}},
        {"role": "assistant", "content": "the suite is green"},
    ]
    a = make_transcript(
        [
            {"role": "user", "content": "fix the bug"},
            {"role": "assistant", "content": "looking at the code"},
            *shared_tail,
        ]
    )
    b = make_transcript(
        [
            {"role": "user", "content": "fix the bug"},
            {"role": "assistant", "content": "looking at the code"},
            {"role": "tool", "tool_name": "read_file", "tool_input": {"path": "a.py"}},
            *shared_tail,
        ]
    )

    divergence = find_divergence(a.events, b.events, threshold=0.6)

    assert divergence.reason == "extra_events"
    assert divergence.index == 2
    assert divergence.index_b == 2
    assert "run B has 1 event(s)" in divergence.detail
    assert divergence.realigned is True
    assert divergence.aligned_after == 2
    assert divergence.compared_events == 2


def test_runs_realign_after_a_tool_swap(
    make_transcript: Callable[..., Transcript],
) -> None:
    shell = {"role": "tool", "tool_name": "shell", "tool_input": {"cmd": "pytest"}}
    a = make_transcript([{"role": "tool", "tool_name": "read_file", "tool_input": {}}, shell])
    b = make_transcript([{"role": "tool", "tool_name": "grep", "tool_input": {}}, shell])

    divergence = find_divergence(a.events, b.events, threshold=0.6)

    assert divergence.reason == "tool_name"
    assert divergence.index == 0
    assert divergence.realigned is True
    assert divergence.aligned_after == 1


def test_a_true_fork_reports_no_realignment(
    make_transcript: Callable[..., Transcript],
) -> None:
    a = make_transcript(
        [
            {"role": "user", "content": "go"},
            {"role": "tool", "tool_name": "read_file", "tool_input": {}},
            {"role": "assistant", "content": "reading it"},
        ]
    )
    b = make_transcript(
        [
            {"role": "user", "content": "go"},
            {"role": "tool", "tool_name": "grep", "tool_input": {}},
            {"role": "tool", "tool_name": "grep", "tool_input": {"p": "x"}},
        ]
    )

    divergence = find_divergence(a.events, b.events, threshold=0.6)

    assert divergence.index == 1
    assert divergence.reason == "tool_name"
    assert divergence.realigned is False
    assert divergence.aligned_after == 0


def test_divergence_dict_carries_alignment_fields(
    make_transcript: Callable[..., Transcript],
) -> None:
    a = make_transcript([{"role": "assistant", "content": "same"}])
    b = make_transcript([{"role": "assistant", "content": "same"}])

    payload = find_divergence(a.events, b.events, threshold=0.6).to_dict()

    assert payload["identical"] is True
    assert payload["index_b"] is None
    assert payload["realigned"] is False
    assert payload["aligned_after"] == 0
