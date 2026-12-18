# 004 Runbook Search Lives in PostgreSQL with pgvector

## Context

The agent can look up what PayFlow's ADRs and runbooks say about a situation. The corpus is small: at the pinned PayFlow commit, 31 ADRs and 8 operational docs split into 374 chunks. Each chunk needs a vector, its file, its heading path and the commit it came from.

Those vectors have to live somewhere. A separate vector database, hosted or self-run, would be one more service with its own client, its own way of replacing data and, if hosted, an API key and the docs leaving this machine.

## Decision

- The chunks go in PostgreSQL 16 with the pgvector extension, in a `runbook_chunks` table with a cosine HNSW index. It's the agent's own database (`ops_agent`, its own compose service on port 5433), never PayFlow's.
- Re-indexing a commit deletes and inserts that commit's rows in one transaction, so a search never sees half an index.
- Embeddings come from a sentence-transformers model run locally on CPU (`all-MiniLM-L6-v2` by default, 384 dimensions), with no API key. The model and the database driver are an optional `retrieval` extra, so the core install stays light.
- The image is pinned by tag and digest (`pgvector/pgvector:0.8.7-pg16`), the same in compose and CI. A new pgvector major version waits two weeks after its release and moves in its own PR, with the index test run again.
- CI runs the store's test against that image as a service container. Every other test, and the evals, use a fake embedder or recorded search results, so they need neither the database nor the model.

## Consequences

Runbook search uses the same SQL, driver and transactions as any other table, and the whole stack is one more container next to PayFlow. The vector size is fixed at 384 in the table, so switching to a model with another size means a schema change and a full re-index. At 374 chunks the HNSW index isn't needed for speed, but it keeps the query the same if the corpus grows. If the corpus ever outgrew one PostgreSQL instance, this decision would need revisiting.
