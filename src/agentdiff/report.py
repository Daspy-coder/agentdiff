"""Composition layer: run the analysers and hold their combined results."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from agentdiff.claims import ClaimReport, detect_claims
from agentdiff.divergence import Divergence, ToolDiff, find_divergence, tool_diff
from agentdiff.models import Transcript
from agentdiff.rules import Rules
from agentdiff.summary import RunSummary, summarise

SCHEMA_VERSION = "1"


@dataclass(slots=True)
class RunReport:
    """Everything ``agentdiff`` knows about a single run."""

    summary: RunSummary
    claims: ClaimReport

    @property
    def name(self) -> str:
        return self.summary.name

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": SCHEMA_VERSION,
            "summary": self.summary.to_dict(),
            "claims": self.claims.to_dict(),
        }


@dataclass(slots=True)
class ComparisonReport:
    """The result of comparing two runs."""

    run_a: RunReport
    run_b: RunReport
    tools: ToolDiff
    divergence: Divergence
    threshold: float
    rules_source: str

    @property
    def unsupported_claim_count(self) -> int:
        """Unsupported claims across both runs."""
        return self.run_a.claims.unsupported + self.run_b.claims.unsupported

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": SCHEMA_VERSION,
            "threshold": self.threshold,
            "rules_source": self.rules_source,
            "runs": {"a": self.run_a.to_dict(), "b": self.run_b.to_dict()},
            "tool_diff": self.tools.to_dict(),
            "divergence": self.divergence.to_dict(),
            "unsupported_claim_count": self.unsupported_claim_count,
        }


def analyse_run(transcript: Transcript, rules: Rules) -> RunReport:
    """Summarise one run and check its claims."""
    return RunReport(
        summary=summarise(transcript, rules),
        claims=detect_claims(transcript, rules),
    )


def compare_runs(
    transcript_a: Transcript,
    transcript_b: Transcript,
    rules: Rules,
) -> ComparisonReport:
    """Compare two runs under ``rules``."""
    run_a = analyse_run(transcript_a, rules)
    run_b = analyse_run(transcript_b, rules)
    return ComparisonReport(
        run_a=run_a,
        run_b=run_b,
        tools=tool_diff(run_a.summary, run_b.summary),
        divergence=find_divergence(
            transcript_a.events,
            transcript_b.events,
            threshold=rules.divergence.threshold,
            compare_tool_input=rules.divergence.compare_tool_input,
        ),
        threshold=rules.divergence.threshold,
        rules_source=rules.source,
    )
