"""Output rendering: rich terminal tables, JSON, and Markdown.

Rendering is kept strictly separate from analysis -- every renderer reads the
same :class:`~agentdiff.report.ComparisonReport` -- so a new output format
cannot change what the tool reports.
"""

from __future__ import annotations

import json
from typing import Literal, get_args

from rich.console import Console
from rich.panel import Panel
from rich.table import Table
from rich.text import Text

from agentdiff.claims import ClaimReport
from agentdiff.divergence import Divergence, ToolDiff
from agentdiff.report import ComparisonReport, RunReport
from agentdiff.summary import RunSummary

OutputFormat = Literal["text", "json", "markdown"]

OUTPUT_FORMATS: tuple[str, ...] = get_args(OutputFormat)


def _dash(value: object) -> str:
    return "-" if value is None else str(value)


def _duration(seconds: float | None) -> str:
    if seconds is None:
        return "-"
    if seconds < 60:
        return f"{seconds:.1f}s"
    minutes, remainder = divmod(seconds, 60)
    return f"{int(minutes)}m {remainder:.0f}s"


def _tools(summary: RunSummary) -> str:
    if not summary.tool_counts:
        return "-"
    return ", ".join(f"{tool} x{count}" for tool, count in sorted(summary.tool_counts.items()))


def _rows_with_claims(
    summaries: list[RunSummary], claims: list[ClaimReport]
) -> list[tuple[str, list[str]]]:
    """Metric rows shared by the terminal and Markdown renderers."""
    return [
        ("adapter", [s.adapter for s in summaries]),
        ("turns", [str(s.turns) for s in summaries]),
        ("assistant messages", [str(s.assistant_messages) for s in summaries]),
        ("user messages", [str(s.user_messages) for s in summaries]),
        ("tool calls", [str(s.tool_calls) for s in summaries]),
        ("distinct tools", [str(len(s.distinct_tools)) for s in summaries]),
        ("total tokens", [_dash(s.total_tokens) for s in summaries]),
        ("duration", [_duration(s.duration_seconds) for s in summaries]),
        ("tool errors", [str(len(s.errors)) for s in summaries]),
        ("unsupported claims", [str(c.unsupported) for c in claims]),
        ("parse warnings", [str(len(s.warnings)) for s in summaries]),
    ]


# --------------------------------------------------------------------------- #
# Terminal (rich)
# --------------------------------------------------------------------------- #


def _summary_table(summaries: list[RunSummary], claims: list[ClaimReport]) -> Table:
    table = Table(title="Run summary", title_justify="left", header_style="bold")
    table.add_column("metric", style="dim")
    for summary in summaries:
        table.add_column(summary.name, justify="right")
    for label, values in _rows_with_claims(summaries, claims):
        style = (
            "yellow"
            if label in {"tool errors", "unsupported claims"}
            and any(value not in {"0", "-"} for value in values)
            else None
        )
        table.add_row(label, *values, style=style)
    return table


def _tool_table(tools: ToolDiff, name_a: str, name_b: str) -> Table:
    table = Table(title="Tool usage", title_justify="left", header_style="bold")
    table.add_column("tool")
    table.add_column(name_a, justify="right")
    table.add_column(name_b, justify="right")
    table.add_column("note", style="dim")
    if not tools.counts:
        table.add_row("-", "0", "0", "neither run called a tool")
        return table
    for tool, (count_a, count_b) in sorted(tools.counts.items()):
        if count_b == 0:
            note, style = "only A", "cyan"
        elif count_a == 0:
            note, style = "only B", "magenta"
        elif count_a != count_b:
            note, style = "count differs", "yellow"
        else:
            note, style = "", None
        table.add_row(tool, str(count_a), str(count_b), note, style=style)
    return table


def _divergence_panel(divergence: Divergence, name_a: str, name_b: str) -> Panel:
    if divergence.identical:
        body = Text(
            f"No material difference found across {divergence.compared_events} event(s).",
            style="green",
        )
        return Panel(body, title="Divergence", title_align="left", border_style="green")

    body = Text()
    body.append("first material difference at event ", style="dim")
    body.append(f"{divergence.index}\n", style="bold")
    body.append("reason: ", style="dim")
    body.append(f"{divergence.reason}", style="bold yellow")
    body.append(f" ({divergence.detail})\n\n", style="dim")
    body.append(f"{name_a}: ", style="cyan")
    body.append(f"{divergence.excerpt_a or '<nothing>'}\n")
    body.append(f"{name_b}: ", style="magenta")
    body.append(f"{divergence.excerpt_b or '<nothing>'}")
    if divergence.realigned:
        body.append(
            f"\n\nthe runs re-align afterward for {divergence.aligned_after} event(s)",
            style="green",
        )
    return Panel(body, title="Divergence", title_align="left", border_style="yellow")


def _claim_table(claims: ClaimReport) -> Table:
    table = Table(
        title=f"Unsupported claims - {claims.name}",
        title_justify="left",
        header_style="bold",
    )
    table.add_column("event", justify="right")
    table.add_column("claim")
    table.add_column("reason", style="dim")
    for finding in claims.findings:
        table.add_row(str(finding.index), finding.matched_text, finding.reason)
    return table


def _error_table(summary: RunSummary) -> Table:
    table = Table(
        title=f"Tool errors - {summary.name}",
        title_justify="left",
        header_style="bold",
    )
    table.add_column("event", justify="right")
    table.add_column("tool")
    table.add_column("excerpt", style="dim")
    for error in summary.errors:
        table.add_row(str(error.index), error.tool_name or "-", error.excerpt)
    return table


def _print_warnings(console: Console, summaries: list[RunSummary]) -> None:
    for summary in summaries:
        for warning in summary.warnings:
            console.print(f"[yellow]warning[/yellow] {summary.name}: {warning}")


def render_comparison_text(report: ComparisonReport, console: Console) -> None:
    """Print a comparison as rich terminal output."""
    summaries = [report.run_a.summary, report.run_b.summary]
    claims = [report.run_a.claims, report.run_b.claims]

    _print_warnings(console, summaries)
    console.print(_summary_table(summaries, claims))
    console.print()
    console.print(_tool_table(report.tools, summaries[0].name, summaries[1].name))
    console.print()
    console.print(_divergence_panel(report.divergence, summaries[0].name, summaries[1].name))

    for claim_report in claims:
        if claim_report.findings:
            console.print()
            console.print(_claim_table(claim_report))
    for summary in summaries:
        if summary.errors:
            console.print()
            console.print(_error_table(summary))

    if report.unsupported_claim_count == 0:
        console.print()
        console.print("[green]No unsupported claims detected in either run.[/green]")


def render_run_text(report: RunReport, console: Console) -> None:
    """Print a single-run summary as rich terminal output."""
    summaries = [report.summary]
    _print_warnings(console, summaries)
    console.print(_summary_table(summaries, [report.claims]))
    if report.summary.tool_counts:
        console.print()
        console.print(f"[dim]tools:[/dim] {_tools(report.summary)}")
    if report.claims.findings:
        console.print()
        console.print(_claim_table(report.claims))
    if report.summary.errors:
        console.print()
        console.print(_error_table(report.summary))
    if not report.claims.findings:
        console.print()
        console.print("[green]No unsupported claims detected.[/green]")


# --------------------------------------------------------------------------- #
# Markdown
# --------------------------------------------------------------------------- #


def _markdown_table(header: list[str], rows: list[list[str]]) -> list[str]:
    lines = ["| " + " | ".join(header) + " |", "|" + "|".join(["---"] * len(header)) + "|"]
    lines.extend("| " + " | ".join(row) + " |" for row in rows)
    return lines


def _claim_markdown(claims: ClaimReport) -> list[str]:
    lines = [f"### Unsupported claims - {claims.name}", ""]
    if not claims.findings:
        lines.extend([f"None found ({claims.claims_checked} claim(s) checked).", ""])
        return lines
    lines.extend(
        _markdown_table(
            ["event", "claim", "reason", "excerpt"],
            [
                [
                    str(finding.index),
                    f"`{finding.matched_text}`",
                    finding.reason,
                    finding.excerpt,
                ]
                for finding in claims.findings
            ],
        )
    )
    lines.append("")
    return lines


def _error_markdown(summary: RunSummary) -> list[str]:
    if not summary.errors:
        return []
    lines = [f"### Tool errors - {summary.name}", ""]
    lines.extend(
        _markdown_table(
            ["event", "tool", "excerpt"],
            [[str(e.index), e.tool_name or "-", e.excerpt] for e in summary.errors],
        )
    )
    lines.append("")
    return lines


def comparison_markdown(report: ComparisonReport) -> str:
    """Render a comparison as Markdown, for pasting into a PR or CI log."""
    summaries = [report.run_a.summary, report.run_b.summary]
    claims = [report.run_a.claims, report.run_b.claims]
    name_a, name_b = summaries[0].name, summaries[1].name

    lines: list[str] = [f"# agentdiff: {name_a} vs {name_b}", ""]

    for summary in summaries:
        for warning in summary.warnings:
            lines.append(f"> warning ({summary.name}): {warning}")
    if lines[-1].startswith(">"):
        lines.append("")

    lines.extend(["## Run summary", ""])
    lines.extend(
        _markdown_table(
            ["metric", name_a, name_b],
            [[label, *values] for label, values in _rows_with_claims(summaries, claims)],
        )
    )
    lines.extend(["", "## Tool usage", ""])
    if report.tools.counts:
        lines.extend(
            _markdown_table(
                ["tool", name_a, name_b],
                [[tool, str(a), str(b)] for tool, (a, b) in sorted(report.tools.counts.items())],
            )
        )
        lines.append("")
        lines.append(f"- only {name_a}: {', '.join(report.tools.only_a) or 'none'}")
        lines.append(f"- only {name_b}: {', '.join(report.tools.only_b) or 'none'}")
    else:
        lines.append("Neither run called a tool.")

    lines.extend(["", "## Divergence", ""])
    if report.divergence.identical:
        lines.append(
            f"No material difference across {report.divergence.compared_events} event(s) "
            f"at threshold {report.threshold:.2f}."
        )
    else:
        lines.append(
            f"First material difference at event **{report.divergence.index}** "
            f"(`{report.divergence.reason}`: {report.divergence.detail})."
        )
        lines.extend(
            [
                "",
                f"- **{name_a}**: {report.divergence.excerpt_a or '_nothing_'}",
                f"- **{name_b}**: {report.divergence.excerpt_b or '_nothing_'}",
            ]
        )
        if report.divergence.realigned:
            lines.extend(
                [
                    "",
                    f"The runs re-align afterward for {report.divergence.aligned_after} event(s).",
                ]
            )

    lines.extend(["", "## Claims", ""])
    for claim_report in claims:
        lines.extend(_claim_markdown(claim_report))
    for summary in summaries:
        lines.extend(_error_markdown(summary))

    lines.append(f"_Rules: {report.rules_source}; threshold {report.threshold:.2f}._")
    return "\n".join(lines).rstrip() + "\n"


def run_markdown(report: RunReport) -> str:
    """Render a single-run summary as Markdown."""
    summary = report.summary
    lines: list[str] = [f"# agentdiff summary: {summary.name}", ""]
    for warning in summary.warnings:
        lines.append(f"> warning: {warning}")
    if summary.warnings:
        lines.append("")
    lines.extend(
        _markdown_table(
            ["metric", "value"],
            [[label, values[0]] for label, values in _rows_with_claims([summary], [report.claims])],
        )
    )
    lines.extend(["", f"Tools: {_tools(summary)}", ""])
    lines.extend(_claim_markdown(report.claims))
    lines.extend(_error_markdown(summary))
    return "\n".join(lines).rstrip() + "\n"


# --------------------------------------------------------------------------- #
# JSON
# --------------------------------------------------------------------------- #


def to_json(report: ComparisonReport | RunReport) -> str:
    """Render a report as indented JSON."""
    return json.dumps(report.to_dict(), indent=2, sort_keys=False)
