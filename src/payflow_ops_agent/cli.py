"""The `ops-agent` command line."""

import argparse
import sys
from collections.abc import Sequence
from pathlib import Path

from payflow_ops_agent import __version__
from payflow_ops_agent.tracing import read_trace, render_trace


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="ops-agent", description="Diagnose PayFlow Reliability payments."
    )
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    commands = parser.add_subparsers(dest="command", metavar="command")

    trace = commands.add_parser("trace", help="Read run traces.")
    trace_commands = trace.add_subparsers(dest="trace_command", metavar="command", required=True)
    show = trace_commands.add_parser("show", help="Print a trace file for a person to read.")
    show.add_argument("file", type=Path, help="A .jsonl trace written by a run.")
    show.set_defaults(handler=_trace_show)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    handler = getattr(args, "handler", None)
    if handler is None:
        parser.print_help()
        return 0
    result: int = handler(args)
    return result


def _trace_show(args: argparse.Namespace) -> int:
    path: Path = args.file
    try:
        events = read_trace(path)
    except OSError as exc:
        print(f"ops-agent: cannot read {path}: {exc.strerror}", file=sys.stderr)
        return 2
    except ValueError as exc:
        print(f"ops-agent: {exc}", file=sys.stderr)
        return 2
    print(render_trace(events))
    return 0
