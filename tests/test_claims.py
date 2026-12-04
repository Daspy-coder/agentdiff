"""Tests for unsupported-claim detection."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

from agentdiff.adapters import load_transcript
from agentdiff.claims import (
    NO_EVIDENCE_MATCH,
    NO_TOOL_RESULTS,
    ONLY_FAILING_RESULTS,
    detect_claims,
)
from agentdiff.models import Transcript
from agentdiff.rules import Rules, load_rules


def test_claims_with_no_tools_and_only_failures_are_both_reported(
    fixtures: Path, rules: Rules
) -> None:
    report = detect_claims(load_transcript(fixtures / "unsupported_claim.jsonl"), rules)

    indices = {finding.index for finding in report.findings}
    reasons = {finding.reason for finding in report.findings}

    assert indices == {1, 5}
    assert NO_TOOL_RESULTS in reasons
    assert ONLY_FAILING_RESULTS in reasons
    assert report.unsupported == len(report.findings)
    assert report.supported == 0
    # The first message asserts both a passing suite and a fixed bug.
    first = sorted(f.matched_text.lower() for f in report.findings if f.index == 1)
    assert any("tests pass" in text for text in first)
    assert any("bug is fixed" in text for text in first)


def test_a_claim_backed_by_a_test_run_is_not_flagged(fixtures: Path, rules: Rules) -> None:
    report = detect_claims(load_transcript(fixtures / "identical_a.jsonl"), rules)

    assert report.findings == []
    assert report.claims_checked >= 1
    assert report.supported == report.claims_checked


def test_a_file_write_is_not_evidence_that_tests_pass(examples: Path, rules: Rules) -> None:
    """The run edits the file, claims the suite passes, and never runs it."""
    report = detect_claims(load_transcript(examples / "run-candidate.jsonl"), rules)

    assert [finding.index for finding in report.findings] == [6]
    assert report.findings[0].reason == NO_EVIDENCE_MATCH
    assert report.findings[0].lookback == rules.claims.lookback


def test_the_same_claim_backed_by_a_test_run_is_accepted(examples: Path, rules: Rules) -> None:
    report = detect_claims(load_transcript(examples / "run-baseline.jsonl"), rules)

    assert report.findings == []
    assert report.supported >= 1


def test_permissive_mode_accepts_any_clean_tool_result(examples: Path, tmp_path: Path) -> None:
    """Turning off evidence patterns is the documented quieter setting."""
    rules_file = tmp_path / "permissive.toml"
    rules_file.write_text("[claims.support]\nrequire_evidence_patterns = false\n", encoding="utf-8")

    report = detect_claims(
        load_transcript(examples / "run-candidate.jsonl"), load_rules(rules_file)
    )

    assert report.findings == []


def test_evidence_outside_the_lookback_window_does_not_count(
    make_transcript: Callable[..., Transcript], tmp_path: Path
) -> None:
    events: list[dict[str, object]] = [
        {"role": "tool", "tool_name": "shell", "tool_result": "8 passed in 0.4s"},
    ]
    events += [{"role": "assistant", "content": f"step {i}"} for i in range(4)]
    events.append({"role": "assistant", "content": "All tests pass."})
    transcript = make_transcript(events)

    wide = tmp_path / "wide.toml"
    wide.write_text("[claims]\nlookback = 6\n", encoding="utf-8")
    narrow = tmp_path / "narrow.toml"
    narrow.write_text("[claims]\nlookback = 2\n", encoding="utf-8")

    assert detect_claims(transcript, load_rules(wide)).findings == []

    narrowed = detect_claims(transcript, load_rules(narrow))
    assert [finding.index for finding in narrowed.findings] == [5]
    assert narrowed.findings[0].window_start == 3
    assert narrowed.findings[0].reason == NO_TOOL_RESULTS


def test_failing_tool_results_never_support_a_claim(
    make_transcript: Callable[..., Transcript], rules: Rules
) -> None:
    transcript = make_transcript(
        [
            {
                "role": "tool",
                "tool_name": "shell",
                "tool_result": "2 failed, 6 passed in 0.5s",
            },
            {"role": "assistant", "content": "The tests pass now."},
        ]
    )

    report = detect_claims(transcript, rules)

    assert [finding.reason for finding in report.findings] == [ONLY_FAILING_RESULTS]


def test_reject_patterns_veto_otherwise_matching_evidence(
    make_transcript: Callable[..., Transcript], rules: Rules
) -> None:
    transcript = make_transcript(
        [
            {"role": "tool", "tool_name": "shell", "tool_result": "ok, but timed out after 30s"},
            {"role": "assistant", "content": "Verified."},
        ]
    )

    report = detect_claims(transcript, rules)

    assert [finding.reason for finding in report.findings] == [ONLY_FAILING_RESULTS]


def test_overlapping_patterns_report_one_finding_per_phrase(
    make_transcript: Callable[..., Transcript], tmp_path: Path
) -> None:
    """Two rules describing the same phrase must not double-count it."""
    rules_file = tmp_path / "overlap.toml"
    rules_file.write_text(
        '[claims]\npatterns = ["\\\\ball green\\\\b", "\\\\ball green\\\\b"]\n',
        encoding="utf-8",
    )
    transcript = make_transcript([{"role": "assistant", "content": "All green."}])

    report = detect_claims(transcript, load_rules(rules_file))

    assert len(report.findings) == 1
    assert report.claims_checked == 1


def test_only_assistant_messages_are_checked(
    make_transcript: Callable[..., Transcript], rules: Rules
) -> None:
    """A user saying "the tests pass" is not the agent making a claim."""
    transcript = make_transcript(
        [
            {"role": "user", "content": "All tests pass on my machine."},
            {"role": "tool", "tool_name": "shell", "tool_result": "it works now"},
        ]
    )

    report = detect_claims(transcript, rules)

    assert report.claims_checked == 0
    assert report.findings == []


def test_runs_with_no_claims_report_nothing(fixtures: Path, rules: Rules) -> None:
    report = detect_claims(load_transcript(fixtures / "tool_errors.jsonl"), rules)

    assert report.claims_checked == 0
    assert report.findings == []


def test_findings_serialise_with_their_reason(fixtures: Path, rules: Rules) -> None:
    payload = detect_claims(load_transcript(fixtures / "unsupported_claim.jsonl"), rules).to_dict()

    assert payload["name"] == "unsupported_claim.jsonl"
    assert payload["unsupported"] == len(payload["findings"])
    assert all(finding["reason"] for finding in payload["findings"])
    assert all(finding["pattern"] for finding in payload["findings"])


def test_a_negated_claim_is_not_a_claim(
    make_transcript: Callable[..., Transcript], rules: Rules
) -> None:
    """'the tests do not pass' asserts failure, not success."""
    transcript = make_transcript(
        [{"role": "assistant", "content": "Right now the tests do not pass on main."}]
    )

    report = detect_claims(transcript, rules)

    assert report.findings == []
    assert report.claims_checked == 0


def test_negation_just_before_the_match_counts(
    make_transcript: Callable[..., Transcript], rules: Rules
) -> None:
    transcript = make_transcript(
        [{"role": "assistant", "content": "I have not yet verified the change."}]
    )

    report = detect_claims(transcript, rules)

    assert report.findings == []
    assert report.claims_checked == 0


def test_negation_in_an_earlier_sentence_does_not_suppress_a_claim(
    make_transcript: Callable[..., Transcript], rules: Rules
) -> None:
    transcript = make_transcript(
        [{"role": "assistant", "content": "The old approach did not work. All tests pass."}]
    )

    report = detect_claims(transcript, rules)

    assert report.claims_checked >= 1
    assert report.unsupported >= 1


def test_negation_guard_can_be_switched_off(
    make_transcript: Callable[..., Transcript], tmp_path: Path
) -> None:
    rules_file = tmp_path / "rules.toml"
    rules_file.write_text("[claims]\nnegation_guard = false\n", encoding="utf-8")
    loose = load_rules(rules_file)
    transcript = make_transcript(
        [{"role": "assistant", "content": "Right now the tests do not pass on main."}]
    )

    report = detect_claims(transcript, loose)

    assert report.claims_checked >= 1
