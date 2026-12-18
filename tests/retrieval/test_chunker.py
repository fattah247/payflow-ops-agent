from payflow_ops_agent.retrieval.chunker import MAX_CHUNK_CHARS, chunk_markdown

ADR = """# 018 Two-Person Approval

Amends 011.

## Context

One operator could approve alone.

## Decision

- Dual control.

### Edge cases

Approval re-checks the state.

#### Not a split

Still in Edge cases.

## Consequences

Two names in the audit chain.
"""


def paths(markdown: str) -> list[str]:
    return [c.heading_path for c in chunk_markdown(markdown, path="docs/adr/018.md", commit="c1")]


def test_splits_at_h2_and_h3_and_keeps_the_heading_path() -> None:
    assert paths(ADR) == [
        "# 018 Two-Person Approval",
        "# 018 Two-Person Approval › ## Context",
        "# 018 Two-Person Approval › ## Decision",
        "# 018 Two-Person Approval › ## Decision › ### Edge cases",
        "# 018 Two-Person Approval › ## Consequences",
    ]


def test_deeper_headings_stay_in_the_body() -> None:
    chunks = chunk_markdown(ADR, path="docs/adr/018.md", commit="c1")
    edge = chunks[3]
    assert "#### Not a split" in edge.text
    assert "Still in Edge cases." in edge.text


def test_each_chunk_carries_path_commit_and_order() -> None:
    chunks = chunk_markdown(ADR, path="docs/adr/018.md", commit="c1")
    assert {(c.path, c.commit) for c in chunks} == {("docs/adr/018.md", "c1")}
    assert [c.ordinal for c in chunks] == list(range(len(chunks)))
    assert chunks[1].embedding_input() == (
        "# 018 Two-Person Approval › ## Context\n\nOne operator could approve alone."
    )


def test_hashes_inside_code_fences_are_not_headings() -> None:
    markdown = "# Runbook\n\n## Steps\n\n```bash\n# not a heading\ncurl x\n```\n\nDone.\n"
    [steps] = chunk_markdown(markdown, path="docs/runbook.md", commit="c1")
    assert steps.heading_path == "# Runbook › ## Steps"
    assert "# not a heading" in steps.text


def test_a_document_without_a_title_is_named_by_its_path() -> None:
    assert paths("## Only\n\ntext\n") == ["# docs/adr/018.md › ## Only"]


def test_empty_sections_are_skipped() -> None:
    assert paths("# T\n\n## Empty\n\n## Full\n\ntext\n") == ["# T › ## Full"]


def test_a_title_with_a_hash_in_it_is_kept_whole() -> None:
    assert paths("# Fix #42 in the outbox\n\n## Why\n\ntext\n") == [
        "# Fix #42 in the outbox › ## Why"
    ]


def test_long_sections_split_at_paragraphs_under_the_limit() -> None:
    paragraphs = [f"Paragraph {n}. " + "word " * 60 for n in range(12)]
    markdown = "# Doc\n\n## Long\n\n" + "\n\n".join(paragraphs)
    chunks = chunk_markdown(markdown, path="docs/x.md", commit="c1")
    assert len(chunks) > 1
    assert all(len(c.text) <= MAX_CHUNK_CHARS for c in chunks)
    assert {c.heading_path for c in chunks} == {"# Doc › ## Long"}
    rejoined = " ".join(c.text for c in chunks).split()
    assert rejoined == " ".join(paragraphs).split()


def test_a_single_huge_line_is_cut_hard() -> None:
    markdown = "# Doc\n\n## Table\n\n" + "x" * 3000
    chunks = chunk_markdown(markdown, path="docs/x.md", commit="c1")
    assert [len(c.text) for c in chunks] == [1200, 1200, 600]
