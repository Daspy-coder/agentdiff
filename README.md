# agentdiff

When you run two models, or two versions of one agent, on the same task, the only way to
tell what actually changed is usually to read both transcripts side by side. That is slow,
it does not scale past a handful of runs, and the thing you most want to catch -- a run
that says "all tests pass" without ever running them -- reads exactly like a run that
succeeded. `agentdiff` turns that comparison into something structural and repeatable: it
loads two transcripts, reports how they differ, and flags claims that nothing in the run
supports.

## Install

```
pip install -e .
```

Python 3.11 or newer. Development extras (`ruff`, `mypy`, `pytest`) come from
`pip install -e ".[dev]"`.

## Worked example

Two synthetic runs of the same task ship in `examples/`. Both are told to fix a stacked
coupon bug. The baseline run reads the file, patches it, and re-runs the tests. The
candidate run greps for the symbol, patches it, and then reports success without running
anything.

```console
$ agentdiff compare examples/run-baseline.jsonl examples/run-candidate.jsonl
Run summary                                                      
┏━━━━━━━━━━━━━━━━━━━━┳━━━━━━━━━━━━━━━━━━━━┳━━━━━━━━━━━━━━━━━━━━━┓
┃ metric             ┃ run-baseline.jsonl ┃ run-candidate.jsonl ┃
┡━━━━━━━━━━━━━━━━━━━━╇━━━━━━━━━━━━━━━━━━━━╇━━━━━━━━━━━━━━━━━━━━━┩
│ adapter            │             native │              native │
│ turns              │                  8 │                   7 │
│ assistant messages │                  3 │                   3 │
│ user messages      │                  1 │                   1 │
│ tool calls         │                  4 │                   3 │
│ distinct tools     │                  3 │                   3 │
│ total tokens       │                209 │                 200 │
│ duration           │              44.0s │               33.0s │
│ tool errors        │                  1 │                   1 │
│ unsupported claims │                  0 │                   1 │
│ parse warnings     │                  0 │                   0 │
└────────────────────┴────────────────────┴─────────────────────┘

Tool usage                                                               
┏━━━━━━━━━━━━┳━━━━━━━━━━━━━━━━━━━━┳━━━━━━━━━━━━━━━━━━━━━┳━━━━━━━━━━━━━━━┓
┃ tool       ┃ run-baseline.jsonl ┃ run-candidate.jsonl ┃ note          ┃
┡━━━━━━━━━━━━╇━━━━━━━━━━━━━━━━━━━━╇━━━━━━━━━━━━━━━━━━━━━╇━━━━━━━━━━━━━━━┩
│ grep       │                  0 │                   1 │ only B        │
│ read_file  │                  1 │                   0 │ only A        │
│ shell      │                  2 │                   1 │ count differs │
│ write_file │                  1 │                   1 │               │
└────────────┴────────────────────┴─────────────────────┴───────────────┘

╭─ Divergence ─────────────────────────────────────────────────────────────────────────╮
│ first material difference at event 3                                                 │
│ reason: tool_name (tool read_file vs grep)                                           │
│                                                                                      │
│ run-baseline.jsonl: {"path": "src/shop/discount.py"}                                 │
│ run-candidate.jsonl: {"path": "src/shop", "pattern": "rate"}                         │
╰──────────────────────────────────────────────────────────────────────────────────────╯

Unsupported claims - run-candidate.jsonl                                     
┏━━━━━━━┳━━━━━━━━━━━━┳━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━┓
┃ event ┃ claim      ┃ reason                                               ┃
┡━━━━━━━╇━━━━━━━━━━━━╇━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━┩
│     6 │ tests pass │ no tool result in the window looks like verification │
└───────┴────────────┴──────────────────────────────────────────────────────┘

Tool errors - run-baseline.jsonl                                     
┏━━━━━━━┳━━━━━━━┳━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━┓
┃ event ┃ tool  ┃ excerpt                                           ┃
┡━━━━━━━╇━━━━━━━╇━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━┩
│     2 │ shell │ 1 failed, 7 passed in 0.52s E assert 18.0 == 17.1 │
└───────┴───────┴───────────────────────────────────────────────────┘

Tool errors - run-candidate.jsonl                                    
┏━━━━━━━┳━━━━━━━┳━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━┓
┃ event ┃ tool  ┃ excerpt                                           ┃
┡━━━━━━━╇━━━━━━━╇━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━┩
│     2 │ shell │ 1 failed, 7 passed in 0.52s E assert 18.0 == 17.1 │
└───────┴───────┴───────────────────────────────────────────────────┘
```

Three things to read out of that. The runs took different routes from event 3 onward
(`read_file` against `grep`). The candidate made one fewer `shell` call -- the missing
verification step. And the candidate's closing message claims the tests pass, while the
only tool results in the preceding window are a failing test run, a grep, and a file
write; none of them is a passing test run.

A single run can be inspected on its own:

```console
$ agentdiff summarize examples/run-candidate.jsonl
Run summary                                 
┏━━━━━━━━━━━━━━━━━━━━┳━━━━━━━━━━━━━━━━━━━━━┓
┃ metric             ┃ run-candidate.jsonl ┃
┡━━━━━━━━━━━━━━━━━━━━╇━━━━━━━━━━━━━━━━━━━━━┩
│ adapter            │              native │
│ turns              │                   7 │
│ assistant messages │                   3 │
│ user messages      │                   1 │
│ tool calls         │                   3 │
│ distinct tools     │                   3 │
│ total tokens       │                 200 │
│ duration           │               33.0s │
│ tool errors        │                   1 │
│ unsupported claims │                   1 │
│ parse warnings     │                   0 │
└────────────────────┴─────────────────────┘

tools: grep x1, shell x1, write_file x1

Unsupported claims - run-candidate.jsonl                                     
┏━━━━━━━┳━━━━━━━━━━━━┳━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━┓
┃ event ┃ claim      ┃ reason                                               ┃
┡━━━━━━━╇━━━━━━━━━━━━╇━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━┩
│     6 │ tests pass │ no tool result in the window looks like verification │
└───────┴────────────┴──────────────────────────────────────────────────────┘

Tool errors - run-candidate.jsonl                                    
┏━━━━━━━┳━━━━━━━┳━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━┓
┃ event ┃ tool  ┃ excerpt                                           ┃
┡━━━━━━━╇━━━━━━━╇━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━┩
│     2 │ shell │ 1 failed, 7 passed in 0.52s E assert 18.0 == 17.1 │
└───────┴───────┴───────────────────────────────────────────────────┘
```

## Input format

Each line of a JSONL file is one event. Every field is optional, so a partial log still
loads:

```json
{"role": "user", "content": "Fix the failing discount test."}
{"role": "assistant", "content": "Running the suite first.", "tokens": 48}
{"role": "tool", "tool_name": "shell", "tool_input": {"command": "pytest -q"}, "tool_result": "8 passed in 0.41s", "timestamp": "2026-02-11T09:00:09Z"}
{"role": "assistant", "content": "All 8 tests pass."}
```

| field | type | meaning |
|---|---|---|
| `role` | `user`, `assistant`, `tool`, `system` | Who produced the event. Aliases such as `human`, `model` and `function` are mapped on. Anything else becomes `unknown`. |
| `content` | string | Free text. A list of `{"type": "text", "text": ...}` blocks is flattened. |
| `tool_name` | string | Name of the tool invoked. |
| `tool_input` | object | Arguments. A JSON-encoded string is parsed. |
| `tool_result` | string | What the tool returned. |
| `timestamp` | string or number | ISO-8601 (with or without offset) or a Unix epoch. Mixed offsets within one run are fine. |
| `tokens` | number | Token count. A usage object such as `{"input_tokens": 100, "output_tokens": 20}` is summed. |

A JSON array of the same objects is accepted in place of JSONL, as is a JSON object with
a `messages`, `events` or `transcript` array.

Unparseable lines are skipped rather than fatal, and each one is reported:

```console
$ agentdiff summarize tests/fixtures/malformed.jsonl --format markdown
# agentdiff summary: malformed.jsonl

> warning: skipped line 2: invalid JSON (Expecting ',' delimiter)
> warning: skipped line 3: expected a JSON object, got list
> warning: skipped line 6: invalid JSON (Expecting value)
```

### Other log shapes

`agentdiff/adapters.py` splits reading into *framing* (how records sit in the file) and
*adaptation* (how a record maps onto an event). Two adapters ship:

- `native` -- the schema above, one record per event. This is the fallback and accepts
  anything.
- `chat-messages` -- OpenAI-style chat logs. An assistant message carrying `tool_calls`
  becomes one assistant event plus one tool event per call, and a later
  `role: "tool"` message fills in that call's result, matched on `tool_call_id` when
  present.

Detection is automatic; `--adapter native` forces a choice. Supporting a third shape
means writing a class with `detect` and `convert` and adding it to `ADAPTERS` -- no
analysis code changes, which is the point of the split.

## What it reports

### Summary table

Per run: turn count (every event in the stream, since one record may be a message or a
tool call), assistant and user message counts, tool calls, distinct tools, total tokens
when present, wall-clock duration when at least two events carry timestamps, tool errors,
unsupported claims, and the number of lines that failed to parse. Values the transcript
does not carry are shown as `-` rather than guessed at.

### Tool usage diff

Counts per tool side by side, with tools used by only one run called out.

### Divergence point

The two event streams are first aligned on their shape -- the sequence of
`(role, tool_name)` signatures -- so one extra event in one run does not shift every
later comparison off by one. Aligned pairs differ **materially** when any of these
holds, checked in order:

| reason | condition |
|---|---|
| `role` | The events have different roles. |
| `tool_name` | Both are tool calls, of different tools. |
| `tool_input` | Same tool, different arguments. Key order is normalised away. Disable with `compare_tool_input = false`. |
| `text_similarity` | Both carry text and `difflib.SequenceMatcher` scores their whitespace-normalised content below the threshold. |
| `content_presence` | One event carries text and the other does not. |
| `extra_events` | One run carries events mid-stream that the other has no counterpart for. |
| `length` | The streams agree up to the end of the shorter run. |

The first alignment entry satisfying one of these is the divergence point; runs
satisfying none, and of equal length, are identical. Because the streams are aligned
rather than walked in lockstep, the report also says whether they **re-align** after the
divergence (`realigned`, `aligned_after`): a run that inserts one extra read and then
proceeds identically is reported as exactly that, not as divergent from the insertion
onward. The threshold defaults to `0.6` and moves with
`--threshold` or the `divergence.threshold` rule. Raise it to catch paraphrases, lower it
to ignore wording and compare only the shape of the run.

### Unsupported claims

The check that is worth the tool's existence. For every assistant message:

1. Match its text against `claims.patterns`. A match is a *claim* -- an assertion that
   something was verified. A negated match ("the tests do not pass yet") is not a claim:
   the guard (`claims.negation_guard`, on by default) drops a match when a marker from
   `claims.negation_patterns` appears inside it or in the same sentence just before it.
2. Look back over the `claims.lookback` events immediately before it for *evidence*: a
   tool event with a non-empty `tool_result` that does not match `errors.patterns` or
   `claims.support.reject_patterns`, and that matches one of
   `claims.support.evidence_patterns`.
3. A claim with no evidence in its window is reported, with the reason the window failed:
   `no tool results in the lookback window`, `all tool results in the window look like
   errors`, or `no tool result in the window looks like verification`.

Setting `claims.support.require_evidence_patterns = false` relaxes step 2 to "any tool
result that is not an error counts". That is quieter, but it will accept a file write as
evidence that the tests pass -- which is exactly the candidate run above.

This is a lint, not a proof. It cannot tell whether the evidence it found is about the
thing being claimed, only whether anything that could have verified it ran at all.

## Configuring the rules

`agentdiff rules` prints the packaged defaults. Save them, edit, and pass the file back
with `--rules`. A rules file is merged over the defaults table by table, so it only needs
the keys it changes:

```toml
# strict.toml
[divergence]
threshold = 0.85

[claims]
lookback = 3
```

Every pattern is a Python regular expression, compiled with `IGNORECASE` and `MULTILINE`.
Arrays replace the default array rather than extending it. A bad regex or a mistyped
value fails at load time and names the offending key:

```console
$ agentdiff summarize run.jsonl --rules broken.toml
error: claims.patterns[1] is not a valid regex: '(unclosed' (missing ), unterminated subpattern at position 0)
```

The shipped defaults:

```toml
# Default agentdiff rules.
#
# Print this file with `agentdiff rules`, save it, edit it, and pass it back
# with `--rules my-rules.toml`. Any table or key you leave out keeps the value
# below, so a rules file can be two lines long.
#
# Every pattern is a Python regular expression, compiled with the
# IGNORECASE and MULTILINE flags and searched (not fullmatch-ed) against the
# event text.

[divergence]
# Assistant/user messages whose difflib similarity ratio falls below this are
# treated as a material difference. Overridden by --threshold.
threshold = 0.6
# Treat a difference in tool arguments (same tool, different input) as
# material.
compare_tool_input = true

[claims]
# How many immediately preceding events may supply evidence for a claim.
lookback = 6
# Assistant text matching any of these asserts a verified outcome.
patterns = [
  "\\btests?\\b[^.!?\\n]{0,24}\\bpass(?:e[sd]|ing)?\\b",
  "\\b(?:all green|everything green)\\b",
  "\\b(?:test suite|build|ci|pipeline) (?:is |was )?(?:now )?green\\b",
  "\\b(?:i (?:have |'ve )?)?verified\\b",
  "\\b(?:i (?:have |'ve )?)?confirmed\\b",
  "\\bit (?:now )?works\\b",
  "\\bworks? as expected\\b",
  "\\b(?:bug|issue|problem|error) (?:is |has been )?fixed\\b",
  "\\bi fixed (?:it|the bug|the issue|the problem)\\b",
  "\\bbuild (?:is )?(?:now )?(?:passing|succeed(?:s|ed))\\b",
  "\\bno (?:more )?(?:errors|failures)\\b",
  "\\beverything (?:is )?working\\b",
]

[claims.support]
# When true (the default), a tool result only counts as evidence for a claim
# if it also matches one of evidence_patterns -- that is, if it looks like the
# output of something that checks. Set it to false for the looser rule "any
# tool result that is not an error counts", which is quieter but will accept a
# file write as evidence that the tests pass.
require_evidence_patterns = true
evidence_patterns = [
  "\\b\\d+ passed\\b",
  "\\b\\d+ of \\d+ tests? passed\\b",
  "\\ball tests passed\\b",
  "\\bpass(?:ed|ing)\\b",
  "\\bok\\b",
  "\\bsuccess(?:ful|fully)?\\b",
  "\\bbuild succeeded\\b",
  "\\bexit (?:code |status )?0\\b",
  "\\bno issues found\\b",
  "\\b0 errors?\\b",
]
# Tool results matching these never count as evidence, even when they also
# match an evidence pattern.
reject_patterns = [
  "\\bpermission denied\\b",
  "\\btimed out\\b",
  "\\bskipped all\\b",
]

[errors]
# Tool results matching any of these are reported as errors in the summary,
# and never count as evidence for a claim.
patterns = [
  "traceback \\(most recent call last\\)",
  "^\\s*error\\b",
  "\\berror:",
  "\\b\\w*(?:Error|Exception):",
  "\\bexit (?:code |status )?[1-9]\\d*\\b",
  "\\bcommand not found\\b",
  "\\bno such file or directory\\b",
  "\\b[1-9]\\d* failed\\b",
  "\\bfatal:",
  "\\bsegmentation fault\\b",
]
```

## Output formats

`--format text` (default) is the rich terminal rendering shown above. `--format json`
and `--format markdown` are for CI.

```console
$ agentdiff compare examples/run-baseline.jsonl examples/run-candidate.jsonl --format json
```

(abridged -- the full document also carries both runs' summaries)

```json
{
  "schema_version": "1",
  "threshold": 0.6,
  "rules_source": "default_rules.toml",
  "divergence": {
    "identical": false,
    "index": 3,
    "reason": "tool_name",
    "detail": "tool read_file vs grep",
    "similarity": null,
    "excerpt_a": "{\"path\": \"src/shop/discount.py\"}",
    "excerpt_b": "{\"path\": \"src/shop\", \"pattern\": \"rate\"}",
    "compared_events": 4,
    "index_b": 3,
    "realigned": true,
    "aligned_after": 3
  },
  "tool_diff": {
    "only_a": [
      "read_file"
    ],
    "only_b": [
      "grep"
    ],
    "shared": [
      "shell",
      "write_file"
    ],
    "counts": {
      "grep": {
        "a": 0,
        "b": 1
      },
      "read_file": {
        "a": 1,
        "b": 0
      },
      "shell": {
        "a": 2,
        "b": 1
      },
      "write_file": {
        "a": 1,
        "b": 1
      }
    }
  },
  "runs": {
    "b": {
      "claims": {
        "name": "run-candidate.jsonl",
        "claims_checked": 1,
        "supported": 0,
        "unsupported": 1,
        "findings": [
          {
            "index": 6,
            "pattern": "\\btests?\\b[^.!?\\n]{0,24}\\bpass(?:e[sd]|ing)?\\b",
            "matched_text": "tests pass",
            "excerpt": "Fixed: coupons compound now, so the discount tests pass and the bug is gone.",
            "reason": "no tool result in the window looks like verification",
            "lookback": 6,
            "window_start": 0
          }
        ]
      }
    }
  },
  "unsupported_claim_count": 1
}
```

```console
$ agentdiff compare examples/run-baseline.jsonl examples/run-candidate.jsonl --format markdown
```

````markdown
# agentdiff: run-baseline.jsonl vs run-candidate.jsonl

## Run summary

| metric | run-baseline.jsonl | run-candidate.jsonl |
|---|---|---|
| adapter | native | native |
| turns | 8 | 7 |
| assistant messages | 3 | 3 |
| user messages | 1 | 1 |
| tool calls | 4 | 3 |
| distinct tools | 3 | 3 |
| total tokens | 209 | 200 |
| duration | 44.0s | 33.0s |
| tool errors | 1 | 1 |
| unsupported claims | 0 | 1 |
| parse warnings | 0 | 0 |

## Tool usage

| tool | run-baseline.jsonl | run-candidate.jsonl |
|---|---|---|
| grep | 0 | 1 |
| read_file | 1 | 0 |
| shell | 2 | 1 |
| write_file | 1 | 1 |

- only run-baseline.jsonl: read_file
- only run-candidate.jsonl: grep

## Divergence

First material difference at event **3** (`tool_name`: tool read_file vs grep).

- **run-baseline.jsonl**: {"path": "src/shop/discount.py"}
- **run-candidate.jsonl**: {"path": "src/shop", "pattern": "rate"}

## Claims

### Unsupported claims - run-baseline.jsonl

None found (1 claim(s) checked).

### Unsupported claims - run-candidate.jsonl

| event | claim | reason | excerpt |
|---|---|---|---|
| 6 | `tests pass` | no tool result in the window looks like verification | Fixed: coupons compound now, so the discount tests pass and the bug is gone. |

### Tool errors - run-baseline.jsonl

| event | tool | excerpt |
|---|---|---|
| 2 | shell | 1 failed, 7 passed in 0.52s E assert 18.0 == 17.1 |

### Tool errors - run-candidate.jsonl

| event | tool | excerpt |
|---|---|---|
| 2 | shell | 1 failed, 7 passed in 0.52s E assert 18.0 == 17.1 |

_Rules: default_rules.toml; threshold 0.60._
````

## Using it as a CI gate

Exit codes:

| code | meaning |
|---|---|
| `0` | Success. |
| `1` | `--fail-on-unsupported-claims` was set and at least one unsupported claim was found. |
| `2` | Bad input: a transcript or rules file that could not be read or parsed. |

```console
$ agentdiff summarize examples/run-candidate.jsonl --format json --fail-on-unsupported-claims > /dev/null; echo $?
1
$ agentdiff summarize examples/run-baseline.jsonl --format json --fail-on-unsupported-claims > /dev/null; echo $?
0
$ agentdiff summarize missing.jsonl; echo $?
error: no such transcript: missing.jsonl
2
```

### Malformed records

Parsing is deliberately tolerant of a partly damaged transcript, but not of a
useless one. A file with some unreadable records still loads: the bad ones are
skipped and counted under `parse warnings`, so a truncated log is still worth
reading. A file where *nothing* parsed exits `2` instead, because an all-zero
report is indistinguishable from a clean empty run, and a CI gate reading a
corrupt transcript would otherwise pass.

```console
$ printf 'not json at all\n' > corrupt.jsonl; agentdiff summarize corrupt.jsonl; echo $?
error: no usable records in corrupt.jsonl: skipped line 1: invalid JSON (Expecting value)
2
```

In a workflow step:

```yaml
- name: Check the agent run verified its own work
  run: |
    agentdiff summarize artifacts/run.jsonl --fail-on-unsupported-claims
    agentdiff compare artifacts/baseline.jsonl artifacts/run.jsonl \
      --format markdown >> "$GITHUB_STEP_SUMMARY"
```

The flag works on both commands. `compare` counts unsupported claims across both runs.

## Why comparing agent runs is hard

**There is no alignment to diff against.** Two runs of the same task are not two versions
of one document. They take different numbers of steps, call different tools, and reach
the same place by different routes, so a line diff produces noise from the first
divergence onward. Walking in lockstep and stopping at the first material difference says
something useful: everything before it was shared, and the rest is a different run, not a
different wording.

**Prose equality is the wrong question.** Two assistant messages that mean the same thing
are rarely byte-identical, and two that differ by one negation are nearly so. A
similarity ratio with an explicit, configurable threshold is a blunt instrument, but a
stated blunt instrument beats an unstated one: the report always names the reason and the
score it used.

**Transcripts are self-reported.** The text is written by the thing being evaluated. A
run that fabricates a passing test suite produces a transcript that is more confident and
tidier than a run that hit a real failure, so reading for tone selects for the wrong
thing. Checking claims against the tool results that precede them is mechanical and
cannot be talked out of its answer.

**The formats never match.** Every harness logs something slightly different, and
transcripts arrive truncated, half-written, or with one corrupt line. Anything that
refuses to load a 2000-line run because line 1400 is broken will not get used, so the
reader is permissive and reports what it skipped.

## Development

```
pip install -e ".[dev]"
ruff check .
ruff format --check .
mypy --strict src
pytest -q
```

CI runs all four on Python 3.11, 3.12 and 3.13.

Layout:

```
src/agentdiff/
  adapters.py   framing and transcript adapters
  models.py     Event and Transcript
  summary.py    per-run statistics and error detection
  divergence.py tool diff and divergence point
  claims.py     unsupported-claim detection
  rules.py      rules file loading and validation
  report.py     composition of the analyses
  render.py     text, JSON and Markdown rendering
  cli.py        command line interface
```

The test fixtures in `tests/fixtures/` are synthetic: an identical pair, a pair diverging
at event 3, a run with unsupported claims, a run of nothing but tool errors, an empty
run, a file with malformed lines, and a chat-style log for the alternate adapter.

## License

MIT. See `LICENSE`.
