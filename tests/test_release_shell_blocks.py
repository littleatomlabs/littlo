"""Shell code blocks in the shipped Markdown carry no `#` comments.

Why: a reader pastes these blocks into a terminal. Interactive zsh, the macOS default, does not treat `#` as a comment
unless `interactivecomments` is set, so a trailing comment becomes arguments to the command (`uv sync` fails, `make`
looks for a target named `#`), and an apostrophe inside a comment leaves the shell waiting at a `quote>` prompt. A line
that is only a comment fails as well (`command not found: #`). The rc2 cold start found this in REPRODUCE (23 Dec 2026).
Explanations belong in the text around a block; example output belongs in a `text` block.

Scope: the Markdown the public copy ships as reading matter, release/fatura2/**/*.md and prereg/README.md. Only shipped
paths are named here, so the export keeps this test. Python blocks are not shell and may keep comments.

The scanner reads a whole block as shell words do: quotes may span lines, a backslash escapes the next character, and a
`#` starts a comment only at the start of a word (after a line start, a blank, or ; | & ( ) ). So `a#b`, `$#`, `${#v}`
and `\\#` are not comments, and neither is a `#` inside quotes.
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SHELL_LANGS = {"bash", "sh", "shell", "zsh", "console"}
FENCE = re.compile(r"^\s*```\s*([A-Za-z0-9_+-]*)")
WORD_START = set(" \t\n;|&()")


def shipped_markdown() -> list[Path]:
    files = sorted((ROOT / "release" / "fatura2").rglob("*.md"))
    files.append(ROOT / "prereg/README.md")
    return files


def comment_lines(block: str) -> list[int]:
    """1-based line numbers (within the block) where an unquoted `#` starts a word."""
    hits: list[int] = []
    line, quote, prev, i = 1, "", "\n", 0
    while i < len(block):
        c = block[i]
        if c == "\n":
            line += 1
        if quote == "'":
            if c == "'":
                quote = ""
        elif c == "\\":
            if i + 1 < len(block) and block[i + 1] == "\n":
                line += 1
            prev, i = "x", i + 2
            continue
        elif quote == '"':
            if c == '"':
                quote = ""
        elif c in "'\"":
            quote = c
        elif c == "#" and prev in WORD_START:
            hits.append(line)
            while i < len(block) and block[i] != "\n":
                i += 1
            continue
        prev = c
        i += 1
    return hits


def shell_comment_lines(text: str) -> list[tuple[int, str]]:
    """(file line number, line) for each comment in a shell block."""
    lines = text.splitlines()
    hits: list[tuple[int, str]] = []
    start, lang = None, ""
    for n, line in enumerate(lines, 1):
        m = FENCE.match(line)
        if not m:
            continue
        if start is None:
            start, lang = n, m.group(1).lower()
            continue
        if lang in SHELL_LANGS:
            block = "\n".join(lines[start : n - 1])
            hits += [(start + k, lines[start + k - 1].strip()) for k in comment_lines(block)]
        start = None
    return hits


FLAGGED = ["echo x # c", "# line", "a; # c", "uv sync --extra dev   # laptop", "make check;# c"]
ALLOWED = [
    "echo a#b",
    "echo $#",
    "echo ${#v}",
    "echo \\#",
    'echo "x # y"',
    "echo 'a # b'",
    "curl 'https://example.org/#frag' | jq '.a'",
]


@pytest.mark.parametrize("cmd", FLAGGED)
def test_the_scanner_flags_comments(cmd: str):
    assert [n for n, _ in shell_comment_lines(f"```bash\n{cmd}\n```")] == [2]


@pytest.mark.parametrize("cmd", ALLOWED)
def test_the_scanner_allows_non_comments(cmd: str):
    assert shell_comment_lines(f"```bash\n{cmd}\n```") == []


def test_the_scanner_follows_quotes_across_lines_and_skips_other_languages():
    sample = "\n".join(
        [
            "```bash",
            "echo 'one",
            "# still quoted' # but this is a comment",
            'printf "a',
            '#b" x',
            "```",
            "```python",
            "x = 1  # fine in Python",
            "```",
            "```text",
            "# ok: example output",
            "```",
        ]
    )
    assert [n for n, _ in shell_comment_lines(sample)] == [3]


@pytest.mark.parametrize("path", shipped_markdown(), ids=lambda p: str(p.relative_to(ROOT)))
def test_shipped_shell_blocks_have_no_comments(path: Path):
    hits = shell_comment_lines(path.read_text(encoding="utf-8"))
    assert not hits, (
        f"{path.relative_to(ROOT)}: '#' comments in shell blocks break in interactive zsh: {hits}"
    )
