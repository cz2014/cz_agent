Absolutely—here's a reorganized, **three-part** design that matches your flow and your "first‑step" constraints (single retriever, Gemini embeddings, **no fusion**, **no cross‑encoder re‑rank**, **no compression** in the evidence gate).

> **IMPLEMENTATION NOTE**: The current implementation (mcp_tools/rag.py, mcp_tools/store.py) does NOT use `corpus_id`.
> This design document shows the original concept with multi-corpus support, but the actual code uses a simpler
> single-corpus approach with FAISS (not PGVector). All references to `corpus_id` below should be considered
> as design notes for future multi-corpus support, not the current implementation.

---

## Part (A) **Ingest & Index (outside the flowchart)**

> *Fetch URL/PDF → split → embed with Gemini → build vector store → persist to SQL (session/interrupt‑safe)*

First, we should set the documents (name, type, etc) in file llm_config.yaml, and as a first step, we will set a single url: https://www.quantum-espresso.org/Doc/INPUT_PW.html. We will add more later for test.  

### Pseudo‑code (ingestion/build/persist)

```pseudo
FUNCTION INDEX_CORPUS(doc_specs[], corpus_id, session_id):

  # A.0 – short‑circuit if this corpus is already indexed
  if CHECKPOINTER.get(key=("index_status", corpus_id)) == "READY":
      RETURN "READY"

  # A.1 – load raw documents
  raw_docs = []
  FOR spec IN doc_specs:
      IF spec.type == "url":
          raw_docs += WebBaseLoader(spec.url).load()
      ELSE IF spec.type == "pdf":
          raw_docs += PyPDFLoader(spec.uri_or_url).load()

  # A.2 – normalize & split into chunks
  splitter = RecursiveCharacterTextSplitter(
               chunk_size_chars = 1800,
               chunk_overlap_chars = 200)
  chunks = splitter.split_documents(raw_docs)

  # A.3 – embed chunks (document mode) using Gemini
  embedder_docs = GoogleGenerativeAIEmbeddings(
                    model="models/gemini-embedding-001",
                    task_type="RETRIEVAL_DOCUMENT",
                    output_dimensionality=1536)
  vectors = embedder_docs.embed_documents(chunks.map(text))

  # A.4 – upsert into SQL‑backed vector store (e.g., PGVector)
  vecstore = PGVector.connect(sql_conn_str, collection=corpus_id, distance="cosine")
  vecstore.upsert(ids=chunks.map(chunk_id),
                  embeddings=vectors,
                  metadatas={
                     doc_id, source, page, url, sha1, session_id, ts, chunk_index
                  },
                  documents=chunks.map(text))

  # A.5 – persist ingestion metadata (for resume/interrupt)
  SQL.exec("INSERT OR IGNORE INTO docs(...) VALUES ...")
  SQL.exec("INSERT OR IGNORE INTO chunks(...) VALUES ...")
  CHECKPOINTER.set(key=("index_status", corpus_id), value="READY")

  RETURN "READY"
```

**Human‑readable settings (Part A)**

* Generator LLM calls: **0** (embeddings only)
* Loaders: **WebBaseLoader**, **PyPDFLoader**
* Splitter: **RecursiveCharacterTextSplitter** (1800 chars, 200 overlap)
* Embeddings: **Gemini `gemini-embedding-001`**, task=`RETRIEVAL_DOCUMENT`, dim=**1536**
* Vector store: **PGVector** (Postgres), metric=**cosine**
* Persistence: **SQL tables** for `docs`, `chunks`; **checkpointer** key=`("index_status", corpus_id)`

**Functions referenced & what they do**

* **WebBaseLoader / PyPDFLoader (LangChain)** — fetch and parse HTML/PDF into `Document` objects.
* **RecursiveCharacterTextSplitter (LangChain)** — stable paragraph‑aware chunking to balance recall/cohesion.
* **GoogleGenerativeAIEmbeddings (LangChain)** — produces Gemini embeddings; use `RETRIEVAL_DOCUMENT` for corpus.
* **PGVector (LangChain)** — SQL/Postgres vector index; supports upsert, persistence, similarity search.
* **CHECKPOINTER (LangGraph: `SqliteSaver`/`PostgresSaver`)** — marks corpus ready; enables resume after interrupts.

**Helpful LangGraph pieces you can plug in here**

* **`StateGraph`** to host an “Index” node you can call explicitly before the Query branch runs.
* **`SqliteSaver` / `PostgresSaver`** as the graph checkpointer to persist index status & ingestion cursors.
* **`interrupt()`** if you want a human‑in‑the‑loop prompt when a URL fails to load or requires auth.

---

## Part (B) **Pure RAG Retrieval** (this is your **Tool: RAG retrieval** node `E` in the flowchart)

> *Single retriever only (your “first step” simplification). No fusion, no re‑rank.*

### Pseudo‑code (single‑stage retrieval)

```pseudo
FUNCTION RAG_RETRIEVE(query, corpus_id, k_top=8):

  # B.1 – ensure index is ready
  assert CHECKPOINTER.get(key=("index_status", corpus_id)) == "READY"

  # B.2 – embed query using Gemini (query mode)
  embedder_q = GoogleGenerativeAIEmbeddings(
                  model="models/gemini-embedding-001",
                  task_type="RETRIEVAL_QUERY",
                  output_dimensionality=1536)
  q_vec = embedder_q.embed_query(query)

  # B.3 – retrieve from SQL vector store (single retriever)
  vecstore = PGVector.connect(sql_conn_str, collection=corpus_id, distance="cosine")
  retriever = vecstore.as_retriever(search_type="similarity",
                                    search_kwargs={ "k": k_top })
  results = retriever.get_relevant_documents(query_embedding=q_vec)

  # B.4 – package minimal retrieval metrics (used by Evidence Gate)
  metrics = {
    "k_requested": k_top,
    "k_returned": len(results),
    "best_distance": min(results.map(score), default=inf),  # L2 distance, lower = better
    "unique_sources": COUNT_UNIQUE(results.map(meta.source))
  }

  RETURN { "results": results, "metrics": metrics }
```

**Human‑readable settings (Part B)**

* Generator LLM calls: **0** (embeddings only)
* Query expansion: **none** (single query)
* Retrieval: **vector similarity (PGVector)**
* Fusion: **none**
* Re‑rank: **none**
* Top‑K: **8** (tune to 8–12 for longer queries)

**Functions referenced & what they do**

* **GoogleGenerativeAIEmbeddings** — use `RETRIEVAL_QUERY` for queries; matches doc embeddings distribution.
* **PGVector.as_retriever(search_type="similarity")** — nearest‑neighbor over stored vectors.

**Helpful LangGraph pieces here**

* **`ToolNode`** to expose `RAG_RETRIEVE` as a callable tool inside the agent loop.
* **`add_conditional_edges`** — after retrieval returns, route directly to the Evidence Gate node.

---

## Part (C) **Evidence Gate** (node `F` in the flowchart)

> *Decide **retry / success / fail**. No compression in this first step. Save evidence to SQL.*

### Pseudo‑code (gate + persist evidence)

```pseudo
FUNCTION EVIDENCE_GATE(retrieval_payload, query, corpus_id, retry_count, limits):

  results = retrieval_payload.results
  metrics = retrieval_payload.metrics

  # C.1 – fast heuristics to judge quality
  min_sources = limits.get("min_sources", 1)
  max_distance_threshold = limits.get("max_distance_threshold", 0.50)

  decision = "fail"
  if metrics.k_returned == 0:
      decision = "retry" if retry_count < 2 else "fail"
  else if (metrics.unique_sources >= min_sources) AND (metrics.best_distance <= max_distance_threshold):
      decision = "success"
  else:
      decision = "retry" if retry_count < 2 else "fail"

  # C.2 – on retry, propose widened retrieval (no fusion/compression in first step)
  if decision == "retry":
      new_k = min(24, metrics.k_requested * 2)   # simple broadening
      RETURN { "status": "retry", "next_params": { "k_top": new_k }, "metrics": metrics }

  # C.3 – on success, persist evidence rows (summary + raw text)
  if decision == "success":
      evidence_keys = []
      FOR doc IN TAKE_TOP(results, n=limits.get("max_evidence", 8)):
          key_id  = UUID.v4()
          summary = EXTRACTIVE_SUMMARY(doc.page_content, max_chars=280)  # lead sentences / first window
          SQL.exec("""
              INSERT INTO rag_evidence(
                 key_id, corpus_id, query, doc_id, source, page, score,
                 summary, raw_text, ts
              ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, NOW())
          """, key_id, corpus_id, query, doc.meta.doc_id, doc.meta.source,
               doc.meta.page, doc.score, summary, doc.page_content)

          evidence_keys += [key_id]

      RETURN { "status": "success",
               "metrics": metrics,
               "evidence_keys": evidence_keys }

  # C.4 – final fail
  RETURN { "status": "fail",
           "metrics": metrics,
           "reason": "Insufficient evidence; provide more sources or narrow the query." }
```

**Human‑readable settings (Part C)**

* Decision logic: **heuristics** (no LLM)
* Thresholds: **min_sources=1**, **max_distance_threshold=0.50** (L2 distance, lower = better; tune with evals)
* Retry policy: **increase Top‑K** (e.g., 8 → 16 → 24)
* Compression: **none** (per your first step)
* Evidence stored fields: **`key_id` (UUID), summary (extractive), raw_text, score, source, page, doc_id, query, corpus_id, ts`**

**Functions referenced & what they do**

* **EXTRACTIVE_SUMMARY** — *non‑LLM*; return first sentences or a fixed window around the top chunk (fast & deterministic).
* **SQL.exec(...)** — persist evidence to a dedicated table (e.g., `rag_evidence`).

**Helpful LangGraph pieces here**

* **`add_conditional_edges`** — route `success → Router node B` (your loop), `retry → RAG retrieval`, `fail → Fallback G`.
* **Checkpointer** — store `retry_count`, chosen thresholds, last `k_top` to make retries idempotent across interrupts.

---

## Minimal SQL footprint (suggested tables)

```text
TABLE docs(
  doc_id TEXT PRIMARY KEY,
  source TEXT, url TEXT, sha1 TEXT, ts TIMESTAMP
)

TABLE chunks(
  chunk_id TEXT PRIMARY KEY,
  doc_id TEXT REFERENCES docs(doc_id),
  chunk_index INT,
  page INT,
  text TEXT,
  ts TIMESTAMP
)

-- PGVector manages its own vector table(s) for embeddings tied to collection=corpus_id

TABLE rag_evidence(
  key_id TEXT PRIMARY KEY,
  corpus_id TEXT,
  query TEXT,
  doc_id TEXT,
  source TEXT,
  page INT,
  score FLOAT,
  summary TEXT,
  raw_text TEXT,
  ts TIMESTAMP
)
```

> **Why this schema?**
>
> * Keeps **documents/chunks** auditable and re‑indexable.
> * **Evidence** is query‑scoped and immutable (great for audits and training evals).
> * PGVector holds the vectors; you keep rich metadata and raw texts in SQL for joins/debugging.

---

## Where this fits your flowchart

* **(A) Ingest & Index** — *outside* the flowchart; run once per `corpus_id` (or whenever docs change).
* **(B) Tool: RAG retrieval (E)** — single‑stage retrieval from PGVector using Gemini query embeddings.
* **(C) Evidence Gate (F)** — independent node that decides **retry/success/fail**; saves evidence; on “retry” loops back to **E**; on “success” outputs to **B** (router) as in your diagram.

---

## Next steps:

* Current implementation:
    * **Single retriever** with Gemini embeddings
    * **no fusion or cross‑encoder re‑rank**
    *  **No compression** in the gate for now; keep it simple and deterministic.
* When you’re ready, you can layer in:
  * **BM25 + RRF fusion** (hybrid recall),
  * **cross‑encoder re‑rank** for precision,
  * **contextual compression** to slim tokens,
    without touching the external graph interfaces—only Part (B) internals.

---

## Quick reference: components you’ll likely wire up

**LangChain (data & retrieval)**

* `WebBaseLoader`, `PyPDFLoader` — load URL/PDF.
* `RecursiveCharacterTextSplitter` — split (≈1800/200).
* `GoogleGenerativeAIEmbeddings` — `model="models/gemini-embedding-001"`, task=`RETRIEVAL_DOCUMENT|RETRIEVAL_QUERY`, dim=1536.
* `PGVector` — SQL‑backed vector store; `as_retriever(search_type="similarity", k=8..12)`.

**LangGraph (orchestration & persistence)**

* `StateGraph` — define nodes: Indexer (optional), RAG_RETRIEVE, EVIDENCE_GATE, Router.
* `ToolNode` — expose `RAG_RETRIEVE` as a tool.
* `add_conditional_edges` — wire `retry/success/fail` paths cleanly.
* `SqliteSaver` / `PostgresSaver` — checkpointer to persist state (index status, retry counters, params).
* `interrupt()` — optional human‑in‑the‑loop when “fail” needs user guidance.


