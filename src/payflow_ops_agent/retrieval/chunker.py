"""Splits a markdown document into chunks at its ## and ### headings."""

import re
from dataclasses import dataclass

MAX_CHUNK_CHARS = 1200
HEADING_SEPARATOR = " \N{SINGLE RIGHT-POINTING ANGLE QUOTATION MARK} "

_HEADING = re.compile(r"^(#{1,3})\s+(.+?)\s*#*\s*$")
_FENCE = re.compile(r"^\s*(```|~~~)")


@dataclass(frozen=True)
class Chunk:
    path: str
    heading_path: str
    text: str
    commit: str
    ordinal: int

    def embedding_input(self) -> str:
        """What gets embedded: the heading path keeps the document's title with every chunk."""
        return f"{self.heading_path}\n\n{self.text}"


def chunk_markdown(
    markdown: str, *, path: str, commit: str, max_chars: int = MAX_CHUNK_CHARS
) -> list[Chunk]:
    sections = _sections(markdown, fallback_title=path)
    chunks: list[Chunk] = []
    for heading_path, body in sections:
        for piece in _split(body, max_chars):
            chunks.append(Chunk(path, heading_path, piece, commit, len(chunks)))
    return chunks


def _sections(markdown: str, *, fallback_title: str) -> list[tuple[str, str]]:
    """(heading path, body) per section. A # line names the document; ## and ### split it."""
    trail: list[tuple[int, str]] = []
    sections: list[tuple[str, list[str]]] = []
    current: list[str] = []
    in_fence = False
    for line in markdown.splitlines():
        if _FENCE.match(line):
            in_fence = not in_fence
        match = None if in_fence else _HEADING.match(line)
        if match is None:
            current.append(line)
            continue
        sections.append((_path(trail, fallback_title), current))
        current = []
        level = len(match.group(1))
        trail = [(depth, title) for depth, title in trail if depth < level]
        trail.append((level, match.group(2)))
    sections.append((_path(trail, fallback_title), current))
    return [(heading, "\n".join(lines).strip()) for heading, lines in sections if _has_text(lines)]


def _path(trail: list[tuple[int, str]], fallback_title: str) -> str:
    if not trail or trail[0][0] != 1:
        trail = [(1, fallback_title), *trail]
    return HEADING_SEPARATOR.join(f"{'#' * depth} {title}" for depth, title in trail)


def _has_text(lines: list[str]) -> bool:
    return any(line.strip() for line in lines)


def _split(body: str, max_chars: int) -> list[str]:
    """Pieces of at most `max_chars`, broken at paragraphs, then lines, then hard."""
    if len(body) <= max_chars:
        return [body]
    pieces: list[str] = []
    current = ""
    for unit in _units(body, max_chars):
        candidate = f"{current}\n\n{unit}" if current else unit
        if len(candidate) <= max_chars:
            current = candidate
            continue
        if current:
            pieces.append(current)
        current = unit
    if current:
        pieces.append(current)
    return pieces


def _units(body: str, max_chars: int) -> list[str]:
    units: list[str] = []
    for paragraph in re.split(r"\n\s*\n", body):
        paragraph = paragraph.strip()
        if not paragraph:
            continue
        if len(paragraph) <= max_chars:
            units.append(paragraph)
            continue
        line_group = ""
        for line in paragraph.splitlines():
            for part in _hard_wrap(line, max_chars):
                candidate = f"{line_group}\n{part}" if line_group else part
                if len(candidate) <= max_chars:
                    line_group = candidate
                else:
                    units.append(line_group)
                    line_group = part
        if line_group:
            units.append(line_group)
    return units


def _hard_wrap(line: str, max_chars: int) -> list[str]:
    return [line[i : i + max_chars] for i in range(0, len(line), max_chars)] or [line]
