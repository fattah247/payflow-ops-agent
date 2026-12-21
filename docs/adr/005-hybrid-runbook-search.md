# 005 Runbook Search Matches Words and Alert Names, Not Only Meaning

## Context

Runbook search (ADR 004) ranked passages only by the cosine distance between a query's embedding and each chunk's. Before the first live run we measured how often it finds the runbook section a golden diagnosis should cite. We ran five cases, each searched three ways, against the real index at PayFlow `75067db`, with `scripts/runbook_recall.py`. Recall@5:

| Query | Vector only |
|---|---|
| The section's alert name, e.g. `PayflowLedgerInvariantViolated` | 0.60 |
| A plain sentence describing the symptom | 0.60 |
| Text taken from the case file | 0.40 |

Two sections didn't come back when asked for by their own alert names. The embedding model has no reliable sense of a CamelCase identifier, and PayFlow's runbook is organised by exactly those names.

## Decision

- `runbook_chunks` gets a generated `search_text` column with the English `tsvector` of the heading path and the text, and a GIN index on it.
- One query ranks the commit's chunks three ways and fuses the rankings with reciprocal rank fusion (k = 60). Each ranking adds `1 / (60 + rank)` to a chunk's score:
  - by cosine distance, as before;
  - by full-text match of every word in the query (`websearch_to_tsquery`), ordered by `ts_rank_cd`;
  - chunks whose heading names, exactly, an alert the query names (a CamelCase word of three or more parts).
- A passage's `score` is now that fused score, not a cosine similarity.
- `search_runbooks` tells the model to search with PayFlow's own terms from what it read, such as a break category, an alert name, a status or an error code, not a paraphrase.
- Everything stays in the same table and the same database. There's no new service.
- Indexing adds the column to an older table in place, and PostgreSQL fills it. A search never changes the schema, because `ALTER TABLE` would lock out every other search. A search against an index built before this change reports `unavailable` and says to run `ops-agent index-runbooks`.

## Consequences

Measured again with the same script on the same index:

| Query | Vector only | Hybrid |
|---|---|---|
| Alert name | 0.60 | 1.00 |
| Symptom sentence | 0.60 | 0.60 |
| Case-file text | 0.40 | 0.40 |

An alert name now always finds its section, and nothing vector search found was lost.

Plain descriptions don't improve, and that is a known limit. The misses are a vocabulary gap: "the money never arrived in our bank" shares no words with a runbook section about a `MISSING_CREDIT` break, and the vector search lands on related prose in the failure scenarios instead. Requiring any of the query's words, rather than all of them, was measured too. It let long, wordy passages crowd out the right one and dropped symptom recall to 0 of 5, so it was left out. The search's description asks for PayFlow's own terms because that's where matching words helps.

Whether a stronger embedding model narrows the gap is measured separately, with the same script. The golden citations stay on the runbook sections that say what to do.

Five cases are few. These numbers show which kind of query works, not a precise rate.
