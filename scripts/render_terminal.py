"""Run a command and render its real output, colours kept, to an SVG for the README.

The command is shown on the first line as `$ <command>`, so a screenshot says how to reproduce
it. Nothing is written if the text holds anything shaped like a key, or this machine's home path.

    uv run python scripts/render_terminal.py docs/screenshots/01-tests.svg -- make check
"""

from __future__ import annotations

import argparse
import io
import os
import re
import shlex
import subprocess
import sys
from collections.abc import Sequence
from pathlib import Path

from rich.console import Console
from rich.text import Text

# PayFlow keys (pf_a_, pf_o_, ...), Anthropic keys, bearer tokens and webhook secrets.
SECRET = re.compile(r"pf_[A-Za-z0-9]|sk-ant|Bearer\s+\S|whsec_")


class SecretInOutputError(Exception):
    """The output holds something shaped like a key, so it must not be published."""


def find_secret(text: str, home: str | None = None) -> str | None:
    """What in `text` must not be published: a key shape, cut short, or this machine's home path."""
    match = SECRET.search(text)
    if match is not None:
        return match.group(0)[:8] + "…"
    home = home if home is not None else str(Path.home())
    if len(home) > 1 and home in text:
        return "this machine's home path"
    return None


def run(command: Sequence[str]) -> tuple[str, int]:
    """The command's stdout, then its stderr (not interleaved), and its exit status."""
    env = {**os.environ, "FORCE_COLOR": "1", "PY_COLORS": "1", "COLUMNS": "100"}
    done = subprocess.run(
        list(command), capture_output=True, text=True, env=env, check=False, stdin=None
    )
    return done.stdout + done.stderr, done.returncode


def render_svg(command: Sequence[str], output: str, *, title: str, width: int = 100) -> str:
    shown = "$ " + shlex.join(command)
    # The title is printed in the window bar, so it's checked like the rest.
    found = find_secret("\n".join((title, shown, output)))
    if found is not None:
        raise SecretInOutputError(f"the output holds {found}; nothing written")
    console = Console(
        file=io.StringIO(), record=True, width=width, force_terminal=True, color_system="truecolor"
    )
    console.print(Text(shown, style="bold"))
    console.print(Text.from_ansi(output.rstrip("\n")))
    # The renderer stamps its own name in a comment; the screenshot is only the terminal.
    return re.sub(r"\s*<!-- Generated with Rich[^>]*-->", "", console.export_svg(title=title))


def main(argv: Sequence[str] | None = None) -> int:
    given = list(sys.argv[1:] if argv is None else argv)
    if "--" not in given:
        print("render_terminal: give the command after --", file=sys.stderr)
        return 2
    split = given.index("--")
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("out", type=Path, help="The SVG to write.")
    parser.add_argument("--title", help="Window title (default: the command).")
    parser.add_argument("--width", type=int, default=100)
    args = parser.parse_args(given[:split])
    command = given[split + 1 :]
    if not command:
        print("render_terminal: give the command after --", file=sys.stderr)
        return 2
    output, status = run(command)
    try:
        svg = render_svg(command, output, title=args.title or shlex.join(command), width=args.width)
    except SecretInOutputError as exc:
        print(f"render_terminal: {exc}", file=sys.stderr)
        return 2
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(svg)
    if status != 0:
        print(f"render_terminal: the command exited {status}; rendered anyway", file=sys.stderr)
    print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
