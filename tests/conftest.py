"""Shared test fixtures and helpers."""

from __future__ import annotations

import json
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import pytest

from agentdiff.adapters import parse_transcript
from agentdiff.models import Transcript
from agentdiff.rules import Rules, load_rules

FIXTURE_DIR = Path(__file__).parent / "fixtures"
EXAMPLE_DIR = Path(__file__).parent.parent / "examples"


@pytest.fixture
def fixtures() -> Path:
    """Directory holding the synthetic transcript fixtures."""
    return FIXTURE_DIR


@pytest.fixture
def examples() -> Path:
    """Directory holding the transcripts used by the README walkthrough."""
    return EXAMPLE_DIR


@pytest.fixture
def rules() -> Rules:
    """The packaged default rules."""
    return load_rules()


@pytest.fixture
def make_transcript() -> Callable[..., Transcript]:
    """Build a transcript in memory from a list of event dicts."""

    def _make(events: Sequence[dict[str, Any]], name: str = "inline") -> Transcript:
        text = "\n".join(json.dumps(event) for event in events)
        return parse_transcript(text, name=name)

    return _make
