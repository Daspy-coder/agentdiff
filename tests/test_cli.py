"""Tests for the command line interface, including its exit codes."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from typer.testing import CliRunner

from agentdiff.cli import EXIT_BAD_INPUT, EXIT_CLAIMS_FOUND, EXIT_OK, app


@pytest.fixture
def runner() -> CliRunner:
    return CliRunner()


def _output(result: object) -> str:
    """Combine stdout and stderr, whichever the click version exposes."""
    parts: list[str] = []
    for attribute in ("stdout", "stderr"):
        try:
            value = getattr(result, attribute)
        except (AttributeError, ValueError):
            continue
        if isinstance(value, str):
            parts.append(value)
    return "\n".join(parts)


def test_compare_renders_terminal_output(runner: CliRunner, examples: Path) -> None:
    result = runner.invoke(
        app,
        ["compare", str(examples / "run-baseline.jsonl"), str(examples / "run-candidate.jsonl")],
    )

    assert result.exit_code == EXIT_OK
    assert "Run summary" in result.stdout
    assert "first material difference at event" in result.stdout


def test_compare_json_is_parseable(runner: CliRunner, examples: Path) -> None:
    result = runner.invoke(
        app,
        [
            "compare",
            str(examples / "run-baseline.jsonl"),
            str(examples / "run-candidate.jsonl"),
            "--format",
            "json",
        ],
    )

    assert result.exit_code == EXIT_OK
    payload = json.loads(result.stdout)
    assert payload["divergence"]["index"] == 3
    assert payload["unsupported_claim_count"] == 1


def test_compare_markdown_is_emitted_verbatim(runner: CliRunner, examples: Path) -> None:
    result = runner.invoke(
        app,
        [
            "compare",
            str(examples / "run-baseline.jsonl"),
            str(examples / "run-candidate.jsonl"),
            "-f",
            "markdown",
        ],
    )

    assert result.exit_code == EXIT_OK
    assert result.stdout.startswith("# agentdiff:")
    assert "## Divergence" in result.stdout


def test_fail_flag_exits_one_when_a_claim_is_unsupported(runner: CliRunner, examples: Path) -> None:
    """This is the CI gate."""
    result = runner.invoke(
        app,
        [
            "compare",
            str(examples / "run-baseline.jsonl"),
            str(examples / "run-candidate.jsonl"),
            "--format",
            "json",
            "--fail-on-unsupported-claims",
        ],
    )

    assert result.exit_code == EXIT_CLAIMS_FOUND
    assert json.loads(result.stdout)["unsupported_claim_count"] == 1


def test_fail_flag_exits_zero_on_a_clean_pair(runner: CliRunner, fixtures: Path) -> None:
    result = runner.invoke(
        app,
        [
            "compare",
            str(fixtures / "identical_a.jsonl"),
            str(fixtures / "identical_b.jsonl"),
            "--fail-on-unsupported-claims",
        ],
    )

    assert result.exit_code == EXIT_OK


def test_threshold_option_tightens_divergence(runner: CliRunner, fixtures: Path) -> None:
    args = ["compare", str(fixtures / "identical_a.jsonl"), str(fixtures / "identical_b.jsonl")]

    loose = runner.invoke(app, [*args, "--format", "json"])
    assert json.loads(loose.stdout)["divergence"]["identical"] is True

    # Identical text stays identical at any threshold; a one-word change does not.
    tweaked = fixtures / "identical_a.jsonl"
    edited = runner.invoke(
        app,
        [
            "compare",
            str(tweaked),
            str(fixtures / "diverge_turn3_a.jsonl"),
            "-f",
            "json",
            "-t",
            "0.9",
        ],
    )
    assert json.loads(edited.stdout)["divergence"]["identical"] is False


def test_lookback_option_changes_claim_results(runner: CliRunner, fixtures: Path) -> None:
    clean = runner.invoke(app, ["summarize", str(fixtures / "identical_a.jsonl"), "-f", "json"])
    assert json.loads(clean.stdout)["claims"]["unsupported"] == 0

    blinkered = runner.invoke(
        app, ["summarize", str(fixtures / "identical_a.jsonl"), "-f", "json", "--lookback", "0"]
    )
    assert json.loads(blinkered.stdout)["claims"]["unsupported"] >= 1


def test_summarize_reports_a_single_run(runner: CliRunner, fixtures: Path) -> None:
    result = runner.invoke(app, ["summarize", str(fixtures / "tool_errors.jsonl")])

    assert result.exit_code == EXIT_OK
    assert "Run summary" in result.stdout
    assert "Tool errors" in result.stdout


def test_summarize_honours_the_fail_flag(runner: CliRunner, fixtures: Path) -> None:
    result = runner.invoke(
        app,
        [
            "summarize",
            str(fixtures / "unsupported_claim.jsonl"),
            "--fail-on-unsupported-claims",
        ],
    )

    assert result.exit_code == EXIT_CLAIMS_FOUND


def test_summarize_handles_a_malformed_transcript(runner: CliRunner, fixtures: Path) -> None:
    result = runner.invoke(app, ["summarize", str(fixtures / "malformed.jsonl")])

    assert result.exit_code == EXIT_OK
    assert "warning" in result.stdout


def test_summarize_handles_an_empty_transcript(runner: CliRunner, fixtures: Path) -> None:
    result = runner.invoke(app, ["summarize", str(fixtures / "empty.jsonl"), "-f", "json"])

    assert result.exit_code == EXIT_OK
    assert json.loads(result.stdout)["summary"]["turns"] == 0


def test_adapter_option_is_passed_through(runner: CliRunner, fixtures: Path) -> None:
    auto = runner.invoke(app, ["summarize", str(fixtures / "chat_messages.json"), "-f", "json"])
    forced = runner.invoke(
        app,
        ["summarize", str(fixtures / "chat_messages.json"), "-f", "json", "--adapter", "native"],
    )

    assert json.loads(auto.stdout)["summary"]["adapter"] == "chat-messages"
    assert json.loads(forced.stdout)["summary"]["adapter"] == "native"


def test_missing_transcript_exits_two(runner: CliRunner, tmp_path: Path) -> None:
    result = runner.invoke(app, ["summarize", str(tmp_path / "absent.jsonl")])

    assert result.exit_code == EXIT_BAD_INPUT
    assert "no such transcript" in _output(result)


def test_wholly_unparseable_transcript_exits_two(runner: CliRunner, tmp_path: Path) -> None:
    """A file where nothing parsed is bad input, not an empty run.

    Without this, a CI gate reading a corrupt transcript sees an all-zero
    report and passes.
    """
    bad = tmp_path / "corrupt.jsonl"
    bad.write_text("not json at all\nstill not json\n", encoding="utf-8")

    result = runner.invoke(app, ["summarize", str(bad)])

    assert result.exit_code == EXIT_BAD_INPUT
    assert "no usable records" in _output(result)


def test_partly_unparseable_transcript_still_loads(runner: CliRunner, tmp_path: Path) -> None:
    """One bad line among good ones is skipped and reported, not fatal."""
    mixed = tmp_path / "mixed.jsonl"
    mixed.write_text(
        '{"role": "user", "content": "fix the bug"}\n'
        "not json at all\n"
        '{"role": "assistant", "content": "done"}\n',
        encoding="utf-8",
    )

    result = runner.invoke(app, ["summarize", str(mixed)])

    assert result.exit_code == EXIT_OK


def test_empty_transcript_is_not_bad_input(runner: CliRunner, tmp_path: Path) -> None:
    """An empty file parsed cleanly to nothing; that is a real empty run."""
    empty = tmp_path / "empty.jsonl"
    empty.write_text("", encoding="utf-8")

    result = runner.invoke(app, ["summarize", str(empty)])

    assert result.exit_code == EXIT_OK


def test_unknown_format_exits_two(runner: CliRunner, fixtures: Path) -> None:
    result = runner.invoke(
        app, ["summarize", str(fixtures / "identical_a.jsonl"), "--format", "yaml"]
    )

    assert result.exit_code == EXIT_BAD_INPUT
    assert "unknown format" in _output(result)


def test_unknown_adapter_exits_two(runner: CliRunner, fixtures: Path) -> None:
    result = runner.invoke(
        app, ["summarize", str(fixtures / "identical_a.jsonl"), "--adapter", "nope"]
    )

    assert result.exit_code == EXIT_BAD_INPUT
    assert "unknown adapter" in _output(result)


def test_bad_rules_file_exits_two(runner: CliRunner, fixtures: Path, tmp_path: Path) -> None:
    bad = tmp_path / "bad.toml"
    bad.write_text('[claims]\npatterns = ["(unclosed"]\n', encoding="utf-8")

    result = runner.invoke(
        app, ["summarize", str(fixtures / "identical_a.jsonl"), "--rules", str(bad)]
    )

    assert result.exit_code == EXIT_BAD_INPUT
    assert "not a valid regex" in _output(result)


def test_out_of_range_threshold_exits_two(runner: CliRunner, fixtures: Path) -> None:
    result = runner.invoke(
        app,
        [
            "compare",
            str(fixtures / "identical_a.jsonl"),
            str(fixtures / "identical_b.jsonl"),
            "--threshold",
            "3",
        ],
    )

    assert result.exit_code == EXIT_BAD_INPUT


def test_custom_rules_file_is_applied(runner: CliRunner, fixtures: Path, tmp_path: Path) -> None:
    rules_file = tmp_path / "custom.toml"
    rules_file.write_text(
        '[claims]\npatterns = ["\\\\bnothing to change\\\\b"]\n', encoding="utf-8"
    )

    result = runner.invoke(
        app,
        [
            "summarize",
            str(fixtures / "identical_a.jsonl"),
            "-f",
            "json",
            "--rules",
            str(rules_file),
            "--lookback",
            "0",
        ],
    )

    payload = json.loads(result.stdout)
    assert payload["claims"]["findings"][0]["matched_text"] == "nothing to change"
    assert payload["claims"]["findings"][0]["pattern"] == "\\bnothing to change\\b"


def test_rules_command_prints_a_reusable_file(runner: CliRunner) -> None:
    result = runner.invoke(app, ["rules"])

    assert result.exit_code == EXIT_OK
    assert "[claims]" in result.stdout
    assert "require_evidence_patterns" in result.stdout


def test_no_arguments_shows_help(runner: CliRunner) -> None:
    result = runner.invoke(app, [])

    assert "compare" in result.stdout
    assert "summarize" in result.stdout
