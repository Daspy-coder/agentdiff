"""Loading and validating the rules file.

Rules are TOML. :func:`load_rules` starts from the packaged defaults
(``default_rules.toml``) and merges a user file over them table by table, so a
rules file only needs the keys it wants to change. Every regular expression is
compiled at load time with ``re.IGNORECASE | re.MULTILINE`` and a bad pattern
raises :class:`RulesError` naming the offending key.
"""

from __future__ import annotations

import re
import tomllib
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, replace
from importlib import resources
from pathlib import Path
from typing import Any

DEFAULT_RULES_RESOURCE = "default_rules.toml"

PATTERN_FLAGS = re.IGNORECASE | re.MULTILINE


class RulesError(Exception):
    """Raised when a rules file is missing, malformed or invalid."""


@dataclass(slots=True)
class SupportRules:
    """How a tool result qualifies as evidence for a claim."""

    require_evidence_patterns: bool = True
    evidence_patterns: list[re.Pattern[str]] = field(default_factory=list)
    reject_patterns: list[re.Pattern[str]] = field(default_factory=list)


@dataclass(slots=True)
class ClaimRules:
    """Claim detection settings."""

    lookback: int = 6
    patterns: list[re.Pattern[str]] = field(default_factory=list)
    support: SupportRules = field(default_factory=SupportRules)
    negation_guard: bool = True
    negation_patterns: list[re.Pattern[str]] = field(default_factory=list)


@dataclass(slots=True)
class DivergenceRules:
    """Divergence detection settings."""

    threshold: float = 0.6
    compare_tool_input: bool = True


@dataclass(slots=True)
class Rules:
    """The full rule set used by a run of ``agentdiff``."""

    divergence: DivergenceRules = field(default_factory=DivergenceRules)
    claims: ClaimRules = field(default_factory=ClaimRules)
    error_patterns: list[re.Pattern[str]] = field(default_factory=list)
    source: str = DEFAULT_RULES_RESOURCE

    def with_threshold(self, threshold: float | None) -> Rules:
        """Return a copy with ``threshold`` overridden, if one was given."""
        if threshold is None:
            return self
        if not 0.0 <= threshold <= 1.0:
            raise RulesError(f"threshold must be between 0.0 and 1.0, got {threshold}")
        return Rules(
            divergence=DivergenceRules(
                threshold=threshold,
                compare_tool_input=self.divergence.compare_tool_input,
            ),
            claims=self.claims,
            error_patterns=self.error_patterns,
            source=self.source,
        )

    def with_lookback(self, lookback: int | None) -> Rules:
        """Return a copy with the claim lookback window overridden."""
        if lookback is None:
            return self
        if lookback < 0:
            raise RulesError(f"lookback must be zero or greater, got {lookback}")
        return Rules(
            divergence=self.divergence,
            claims=replace(self.claims, lookback=lookback),
            error_patterns=self.error_patterns,
            source=self.source,
        )


def default_rules_text() -> str:
    """Return the packaged default rules file as text."""
    return resources.files("agentdiff").joinpath(DEFAULT_RULES_RESOURCE).read_text(encoding="utf-8")


def load_rules(path: str | Path | None = None) -> Rules:
    """Load the default rules, with ``path`` merged over them when given."""
    data = _parse_toml(default_rules_text(), source=f"packaged {DEFAULT_RULES_RESOURCE}")
    source = DEFAULT_RULES_RESOURCE

    if path is not None:
        rules_path = Path(path)
        try:
            text = rules_path.read_text(encoding="utf-8")
        except FileNotFoundError as exc:
            raise RulesError(f"no such rules file: {rules_path}") from exc
        except OSError as exc:
            raise RulesError(f"cannot read rules file {rules_path}: {exc}") from exc
        data = _merge(data, _parse_toml(text, source=str(rules_path)))
        source = str(rules_path)

    return _build(data, source=source)


def _parse_toml(text: str, *, source: str) -> dict[str, Any]:
    try:
        return tomllib.loads(text)
    except tomllib.TOMLDecodeError as exc:
        raise RulesError(f"{source} is not valid TOML: {exc}") from exc


def _merge(base: Mapping[str, Any], overlay: Mapping[str, Any]) -> dict[str, Any]:
    """Recursively merge ``overlay`` onto ``base``; lists are replaced whole."""
    merged: dict[str, Any] = dict(base)
    for key, value in overlay.items():
        existing = merged.get(key)
        if isinstance(existing, Mapping) and isinstance(value, Mapping):
            merged[key] = _merge(existing, value)
        else:
            merged[key] = value
    return merged


def _build(data: Mapping[str, Any], *, source: str) -> Rules:
    divergence_table = _table(data, "divergence")
    claims_table = _table(data, "claims")
    support_table = _table(claims_table, "support")
    errors_table = _table(data, "errors")

    threshold = _float(divergence_table, "divergence.threshold", default=0.6)
    if not 0.0 <= threshold <= 1.0:
        raise RulesError(f"divergence.threshold must be between 0.0 and 1.0, got {threshold}")

    lookback = _int(claims_table, "claims.lookback", default=6)
    if lookback < 0:
        raise RulesError(f"claims.lookback must be zero or greater, got {lookback}")

    return Rules(
        divergence=DivergenceRules(
            threshold=threshold,
            compare_tool_input=_bool(
                divergence_table, "divergence.compare_tool_input", default=True
            ),
        ),
        claims=ClaimRules(
            lookback=lookback,
            patterns=_patterns(claims_table, "claims.patterns"),
            negation_guard=_bool(claims_table, "claims.negation_guard", default=True),
            negation_patterns=_patterns(claims_table, "claims.negation_patterns"),
            support=SupportRules(
                require_evidence_patterns=_bool(
                    support_table, "claims.support.require_evidence_patterns", default=True
                ),
                evidence_patterns=_patterns(support_table, "claims.support.evidence_patterns"),
                reject_patterns=_patterns(support_table, "claims.support.reject_patterns"),
            ),
        ),
        error_patterns=_patterns(errors_table, "errors.patterns"),
        source=source,
    )


def _table(data: Mapping[str, Any], key: str) -> Mapping[str, Any]:
    value = data.get(key, {})
    if not isinstance(value, Mapping):
        raise RulesError(f"{key} must be a table, got {type(value).__name__}")
    return value


def _patterns(table: Mapping[str, Any], key: str) -> list[re.Pattern[str]]:
    raw = table.get(key.rsplit(".", 1)[-1], [])
    if isinstance(raw, str) or not isinstance(raw, Sequence):
        raise RulesError(f"{key} must be an array of strings")
    compiled: list[re.Pattern[str]] = []
    for position, item in enumerate(raw):
        if not isinstance(item, str):
            raise RulesError(f"{key}[{position}] must be a string, got {type(item).__name__}")
        try:
            compiled.append(re.compile(item, PATTERN_FLAGS))
        except re.error as exc:
            raise RulesError(f"{key}[{position}] is not a valid regex: {item!r} ({exc})") from exc
    return compiled


def _float(table: Mapping[str, Any], key: str, *, default: float) -> float:
    value = table.get(key.rsplit(".", 1)[-1], default)
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise RulesError(f"{key} must be a number, got {type(value).__name__}")
    return float(value)


def _int(table: Mapping[str, Any], key: str, *, default: int) -> int:
    value = table.get(key.rsplit(".", 1)[-1], default)
    if isinstance(value, bool) or not isinstance(value, int):
        raise RulesError(f"{key} must be an integer, got {type(value).__name__}")
    return value


def _bool(table: Mapping[str, Any], key: str, *, default: bool) -> bool:
    value = table.get(key.rsplit(".", 1)[-1], default)
    if not isinstance(value, bool):
        raise RulesError(f"{key} must be true or false, got {type(value).__name__}")
    return value
