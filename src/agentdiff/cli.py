"""Command-line interface.

Exit codes:

``0``
    Success.
``1``
    ``--fail-on-unsupported-claims`` was set and at least one unsupported
    claim was found. This is the CI-gate signal.
``2``
    Bad input: a transcript or rules file that could not be read or parsed.
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Annotated, NoReturn

import typer
from rich.console import Console

from agentdiff.adapters import ADAPTERS, TranscriptError, load_transcript
from agentdiff.render import (
    OUTPUT_FORMATS,
    comparison_markdown,
    render_comparison_text,
    render_run_text,
    run_markdown,
    to_json,
)
from agentdiff.report import analyse_run, compare_runs
from agentdiff.rules import Rules, RulesError, default_rules_text, load_rules

EXIT_OK = 0
EXIT_CLAIMS_FOUND = 1
EXIT_BAD_INPUT = 2

app = typer.Typer(
    add_completion=False,
    no_args_is_help=True,
    help="Compare two LLM agent transcripts and report how they differ.",
)

_ADAPTER_NAMES = ", ".join(adapter.name for adapter in ADAPTERS)

FormatOption = Annotated[
    str,
    typer.Option("--format", "-f", help=f"Output format: {', '.join(OUTPUT_FORMATS)}."),
]
RulesOption = Annotated[
    Path | None,
    typer.Option("--rules", help="TOML rules file merged over the packaged defaults."),
]
AdapterOption = Annotated[
    str | None,
    typer.Option("--adapter", help=f"Force a transcript adapter ({_ADAPTER_NAMES})."),
]
LookbackOption = Annotated[
    int | None,
    typer.Option("--lookback", help="Override the claim lookback window, in events."),
]
FailOption = Annotated[
    bool,
    typer.Option(
        "--fail-on-unsupported-claims",
        help="Exit 1 when any unsupported claim is found.",
    ),
]


def _stdout() -> Console:
    return Console(soft_wrap=False)


def _stderr() -> Console:
    return Console(stderr=True)


def _fail(message: str) -> NoReturn:
    _stderr().print(f"[red]error:[/red] {message}")
    raise typer.Exit(EXIT_BAD_INPUT)


def _check_format(value: str) -> str:
    if value not in OUTPUT_FORMATS:
        _fail(f"unknown format {value!r}; choose one of {', '.join(OUTPUT_FORMATS)}")
    return value


def _resolve_rules(
    rules_path: Path | None,
    threshold: float | None,
    lookback: int | None,
) -> Rules:
    try:
        return load_rules(rules_path).with_threshold(threshold).with_lookback(lookback)
    except RulesError as exc:
        _fail(str(exc))


@app.command()
def compare(
    run_a: Annotated[Path, typer.Argument(help="First transcript (run A).")],
    run_b: Annotated[Path, typer.Argument(help="Second transcript (run B).")],
    output_format: FormatOption = "text",
    rules: RulesOption = None,
    threshold: Annotated[
        float | None,
        typer.Option(
            "--threshold",
            "-t",
            help="Similarity below which message text counts as a material difference.",
        ),
    ] = None,
    lookback: LookbackOption = None,
    adapter: AdapterOption = None,
    fail_on_unsupported_claims: FailOption = False,
) -> None:
    """Compare two runs of the same task."""
    chosen_format = _check_format(output_format)
    resolved = _resolve_rules(rules, threshold, lookback)

    try:
        transcript_a = load_transcript(run_a, adapter=adapter)
        transcript_b = load_transcript(run_b, adapter=adapter)
    except TranscriptError as exc:
        _fail(str(exc))

    report = compare_runs(transcript_a, transcript_b, resolved)

    if chosen_format == "json":
        typer.echo(to_json(report))
    elif chosen_format == "markdown":
        typer.echo(comparison_markdown(report), nl=False)
    else:
        render_comparison_text(report, _stdout())

    if fail_on_unsupported_claims and report.unsupported_claim_count:
        raise typer.Exit(EXIT_CLAIMS_FOUND)


@app.command()
def summarize(
    run: Annotated[Path, typer.Argument(help="Transcript to summarise.")],
    output_format: FormatOption = "text",
    rules: RulesOption = None,
    lookback: LookbackOption = None,
    adapter: AdapterOption = None,
    fail_on_unsupported_claims: FailOption = False,
) -> None:
    """Summarise a single run and check its claims."""
    chosen_format = _check_format(output_format)
    resolved = _resolve_rules(rules, None, lookback)

    try:
        transcript = load_transcript(run, adapter=adapter)
    except TranscriptError as exc:
        _fail(str(exc))

    report = analyse_run(transcript, resolved)

    if chosen_format == "json":
        typer.echo(to_json(report))
    elif chosen_format == "markdown":
        typer.echo(run_markdown(report), nl=False)
    else:
        render_run_text(report, _stdout())

    if fail_on_unsupported_claims and report.claims.unsupported:
        raise typer.Exit(EXIT_CLAIMS_FOUND)


@app.command("rules")
def show_rules() -> None:
    """Print the packaged default rules, ready to copy and edit."""
    typer.echo(default_rules_text(), nl=False)


def main() -> None:
    """Console-script entry point."""
    app()


if __name__ == "__main__":  # pragma: no cover - module execution path
    sys.exit(app())
