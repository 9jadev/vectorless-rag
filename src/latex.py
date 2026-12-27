r"""Make the LLM's maths display properly in the browser.

LLMs write LaTeX in several styles. Streamlit only understands two of them:
    $...$    maths inside a sentence
    $$...$$  a formula on its own line
This file converts the other common styles, \(...\) and \[...\], into those two.
"""

from __future__ import annotations

import re

# Code blocks and `inline code`. Text inside these must be left alone.
CODE = re.compile(r"(```.*?```|`[^`\n]*`)", re.DOTALL)


def _as_block(match: re.Match[str]) -> str:
    """Put a formula on its own lines, keeping its indent so lists don't break."""
    indent = match.group(1)
    body = [line.strip() for line in match.group(2).strip().splitlines() if line.strip()]
    return "\n".join(indent + line for line in ["$$", *body, "$$"])


def _convert(text: str) -> str:
    # A formula alone on its line(s): \[ x \] or $$ x $$
    text = re.sub(r"(?m)^([ \t]*)\\\[((?:(?!\\\]).)+)\\\][ \t]*$", _as_block, text, flags=re.DOTALL)
    text = re.sub(r"(?m)^([ \t]*)\$\$([^$\n]+)\$\$[ \t]*$", _as_block, text)
    # A formula in the middle of a line
    text = re.sub(r"\\\[(.+?)\\\]", lambda m: f"$${' '.join(m[1].split())}$$", text, flags=re.DOTALL)
    # Streamlit ignores "$ x $", so the spaces next to the dollar signs are removed.
    return re.sub(r"\\\((.+?)\\\)", lambda m: f"${' '.join(m[1].split())}$", text, flags=re.DOTALL)


def normalize_latex(text: str) -> str:
    """Convert every LaTeX style in the text to $...$ or $$...$$, skipping code."""
    # split() with a capture group puts the code pieces at the odd positions.
    pieces = CODE.split(text)
    return "".join(piece if i % 2 else _convert(piece) for i, piece in enumerate(pieces))
