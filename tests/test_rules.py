"""Tests for rules loading, merging and validation."""

from __future__ import annotations

from pathlib import Path

import pytest

from agentdiff.rules import RulesError, default_rules_text, load_rules


def test_packaged_defaults_load() -> None:
    rules = load_rules()

    assert rules.divergence.threshold == 0.6
    assert rules.divergence.compare_tool_input is True
    assert rules.claims.lookback == 6
    assert rules.claims.patterns
    assert rules.claims.support.require_evidence_patterns is True
    assert rules.claims.support.evidence_patterns
    assert rules.error_patterns
    assert rules.source == "default_rules.toml"


def test_default_rules_text_is_valid_toml_and_round_trips(tmp_path: Path) -> None:
    """`agentdiff rules > my.toml && --rules my.toml` must be a no-op."""
    copied = tmp_path / "copy.toml"
    copied.write_text(default_rules_text(), encoding="utf-8")

    reloaded = load_rules(copied)
    defaults = load_rules()

    assert reloaded.claims.lookback == defaults.claims.lookback
    assert [p.pattern for p in reloaded.claims.patterns] == [
        p.pattern for p in defaults.claims.patterns
    ]
    assert reloaded.source == str(copied)


def test_user_file_merges_over_defaults(tmp_path: Path) -> None:
    """An override keeps every table it does not mention."""
    rules_file = tmp_path / "partial.toml"
    rules_file.write_text("[claims]\nlookback = 2\n", encoding="utf-8")

    rules = load_rules(rules_file)

    assert rules.claims.lookback == 2
    assert rules.claims.patterns  # inherited
    assert rules.divergence.threshold == 0.6  # inherited


def test_user_patterns_replace_rather_than_extend(tmp_path: Path) -> None:
    rules_file = tmp_path / "replace.toml"
    rules_file.write_text('[claims]\npatterns = ["\\\\bshipped\\\\b"]\n', encoding="utf-8")

    rules = load_rules(rules_file)

    assert [pattern.pattern for pattern in rules.claims.patterns] == ["\\bshipped\\b"]


def test_patterns_are_case_insensitive_and_multiline(tmp_path: Path) -> None:
    rules_file = tmp_path / "flags.toml"
    rules_file.write_text('[errors]\npatterns = ["^error"]\n', encoding="utf-8")

    rules = load_rules(rules_file)

    assert rules.error_patterns[0].search("fine\nERROR: broken") is not None


def test_threshold_override_is_validated() -> None:
    assert load_rules().with_threshold(0.95).divergence.threshold == 0.95
    assert load_rules().with_threshold(None).divergence.threshold == 0.6

    with pytest.raises(RulesError, match=r"between 0\.0 and 1\.0"):
        load_rules().with_threshold(1.4)


def test_lookback_override_is_validated() -> None:
    assert load_rules().with_lookback(0).claims.lookback == 0
    assert load_rules().with_lookback(None).claims.lookback == 6

    with pytest.raises(RulesError, match="zero or greater"):
        load_rules().with_lookback(-1)


def test_overrides_preserve_the_other_settings() -> None:
    rules = load_rules().with_threshold(0.9).with_lookback(3)

    assert rules.divergence.threshold == 0.9
    assert rules.claims.lookback == 3
    assert rules.claims.patterns
    assert rules.error_patterns


def test_missing_rules_file_is_reported(tmp_path: Path) -> None:
    with pytest.raises(RulesError, match="no such rules file"):
        load_rules(tmp_path / "absent.toml")


def test_invalid_toml_is_reported(tmp_path: Path) -> None:
    bad = tmp_path / "bad.toml"
    bad.write_text("[claims\nlookback = 2\n", encoding="utf-8")

    with pytest.raises(RulesError, match="not valid TOML"):
        load_rules(bad)


def test_invalid_regex_names_the_offending_key(tmp_path: Path) -> None:
    bad = tmp_path / "regex.toml"
    bad.write_text('[claims]\npatterns = ["valid", "(unclosed"]\n', encoding="utf-8")

    with pytest.raises(RulesError, match=r"claims\.patterns\[1\] is not a valid regex"):
        load_rules(bad)


@pytest.mark.parametrize(
    ("body", "message"),
    [
        ("[claims]\nlookback = 'six'\n", "claims.lookback must be an integer"),
        ("[claims]\nlookback = -1\n", "zero or greater"),
        ("[divergence]\nthreshold = 'high'\n", "divergence.threshold must be a number"),
        ("[divergence]\nthreshold = 2.0\n", r"between 0\.0 and 1\.0"),
        ("[divergence]\ncompare_tool_input = 'yes'\n", "must be true or false"),
        ("[claims]\npatterns = 'one'\n", "must be an array of strings"),
        ("[claims]\npatterns = [1, 2]\n", r"claims\.patterns\[0\] must be a string"),
    ],
)
def test_bad_values_are_rejected_with_a_useful_message(
    tmp_path: Path, body: str, message: str
) -> None:
    bad = tmp_path / "bad.toml"
    bad.write_text(body, encoding="utf-8")

    with pytest.raises(RulesError, match=message):
        load_rules(bad)
