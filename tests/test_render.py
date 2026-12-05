"""Tests for the three output formats."""

from __future__ import annotations

import io
import json
from pathlib import Path

import pytest
from rich.console import Console

from agentdiff.adapters import load_transcript
from agentdiff.render import (
    OUTPUT_FORMATS,
    comparison_markdown,
    render_comparison_text,
    render_run_text,
    run_markdown,
    to_json,
)
from agentdiff.report import ComparisonReport, analyse_run, compare_runs
from agentdiff.rules import Rules


@pytest.fixture
def comparison(examples: Path, rules: Rules) -> ComparisonReport:
    return compare_runs(
        load_transcript(examples / "run-baseline.jsonl", name="baseline"),
        load_transcript(examples / "run-candidate.jsonl", name="candidate"),
        rules,
    )


def _render(report: ComparisonReport) -> str:
    buffer = io.StringIO()
    render_comparison_text(report, Console(file=buffer, width=120, no_color=True))
    return buffer.getvalue()


def test_output_formats_are_the_documented_three() -> None:
    assert OUTPUT_FORMATS == ("text", "json", "markdown")


def test_json_output_is_machine_readable(comparison: ComparisonReport) -> None:
    payload = json.loads(to_json(comparison))

    assert payload["schema_version"] == "1"
    assert payload["threshold"] == 0.6
    assert payload["runs"]["a"]["summary"]["name"] == "baseline"
    assert payload["runs"]["b"]["claims"]["unsupported"] == 1
    assert payload["tool_diff"]["only_a"] == ["read_file"]
    assert payload["tool_diff"]["only_b"] == ["grep"]
    assert payload["divergence"] == {
        "identical": False,
        "index": 3,
        "reason": "tool_name",
        "detail": "tool read_file vs grep",
        "similarity": None,
        "excerpt_a": '{"path": "src/shop/discount.py"}',
        "excerpt_b": '{"path": "src/shop", "pattern": "rate"}',
        "compared_events": 4,
        "index_b": 3,
        "realigned": True,
        "aligned_after": 3,
    }
    assert payload["unsupported_claim_count"] == 1


def test_markdown_has_every_section(comparison: ComparisonReport) -> None:
    text = comparison_markdown(comparison)

    assert text.startswith("# agentdiff: baseline vs candidate")
    assert "## Run summary" in text
    assert "## Tool usage" in text
    assert "## Divergence" in text
    assert "### Unsupported claims - candidate" in text
    assert "| metric | baseline | candidate |" in text
    assert "First material difference at event **3**" in text
    assert "only baseline: read_file" in text
    assert text.endswith("\n")


def test_markdown_reports_a_clean_pair_as_identical(fixtures: Path, rules: Rules) -> None:
    report = compare_runs(
        load_transcript(fixtures / "identical_a.jsonl", name="a"),
        load_transcript(fixtures / "identical_b.jsonl", name="b"),
        rules,
    )

    text = comparison_markdown(report)

    assert "No material difference across 4 event(s)" in text
    assert "None found" in text


def test_markdown_surfaces_parse_warnings(fixtures: Path, rules: Rules) -> None:
    report = compare_runs(
        load_transcript(fixtures / "malformed.jsonl", name="a"),
        load_transcript(fixtures / "identical_a.jsonl", name="b"),
        rules,
    )

    text = comparison_markdown(report)

    assert "> warning (a):" in text


def test_markdown_handles_a_toolless_pair(fixtures: Path, rules: Rules) -> None:
    empty = load_transcript(fixtures / "empty.jsonl", name="empty")

    text = comparison_markdown(compare_runs(empty, empty, rules))

    assert "Neither run called a tool." in text


def test_terminal_output_shows_tables_and_divergence(comparison: ComparisonReport) -> None:
    text = _render(comparison)

    assert "Run summary" in text
    assert "Tool usage" in text
    assert "first material difference at event" in text
    assert "only A" in text
    assert "count differs" in text
    assert "Unsupported claims - candidate" in text
    assert "Tool errors - baseline" in text


def test_terminal_output_states_when_nothing_was_found(fixtures: Path, rules: Rules) -> None:
    report = compare_runs(
        load_transcript(fixtures / "identical_a.jsonl", name="a"),
        load_transcript(fixtures / "identical_b.jsonl", name="b"),
        rules,
    )

    text = _render(report)

    assert "No material difference found across 4 event(s)." in text
    assert "No unsupported claims detected in either run." in text


def test_single_run_renderers(fixtures: Path, rules: Rules) -> None:
    report = analyse_run(load_transcript(fixtures / "unsupported_claim.jsonl", name="run"), rules)

    buffer = io.StringIO()
    render_run_text(report, Console(file=buffer, width=120, no_color=True))
    terminal = buffer.getvalue()
    markdown = run_markdown(report)
    payload = json.loads(to_json(report))

    assert "Unsupported claims - run" in terminal
    assert "# agentdiff summary: run" in markdown
    assert "| metric | value |" in markdown
    assert payload["claims"]["unsupported"] >= 2
    assert payload["summary"]["turns"] == 6


def test_single_run_terminal_output_is_quiet_when_clean(fixtures: Path, rules: Rules) -> None:
    report = analyse_run(load_transcript(fixtures / "identical_a.jsonl", name="run"), rules)

    buffer = io.StringIO()
    render_run_text(report, Console(file=buffer, width=120, no_color=True))

    assert "No unsupported claims detected." in buffer.getvalue()
