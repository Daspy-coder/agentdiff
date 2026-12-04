"""agentdiff: compare two LLM agent transcripts and report how they differ.

The public surface is small on purpose:

* :func:`agentdiff.adapters.load_transcript` reads a run off disk.
* :func:`agentdiff.report.compare_runs` compares two of them.
* :func:`agentdiff.report.analyse_run` summarises one.
* :func:`agentdiff.rules.load_rules` loads the detection rules.
"""

from __future__ import annotations

from agentdiff.adapters import TranscriptError, load_transcript, parse_transcript
from agentdiff.claims import ClaimFinding, ClaimReport, detect_claims
from agentdiff.divergence import Divergence, ToolDiff, find_divergence, tool_diff
from agentdiff.models import Event, Transcript
from agentdiff.report import ComparisonReport, RunReport, analyse_run, compare_runs
from agentdiff.rules import Rules, RulesError, load_rules
from agentdiff.summary import RunSummary, summarise

__version__ = "0.1.0"

__all__ = [
    "ClaimFinding",
    "ClaimReport",
    "ComparisonReport",
    "Divergence",
    "Event",
    "Rules",
    "RulesError",
    "RunReport",
    "RunSummary",
    "ToolDiff",
    "Transcript",
    "TranscriptError",
    "__version__",
    "analyse_run",
    "compare_runs",
    "detect_claims",
    "find_divergence",
    "load_rules",
    "load_transcript",
    "parse_transcript",
    "summarise",
    "tool_diff",
]
