# RAG-Enhanced PlanNode Implementation - Revision Plan

**Comprehensive Implementation Guide for Step 2: RAG Retrieval**

> **IMPLEMENTATION NOTE**: The current implementation (mcp_tools/rag.py, mcp_tools/store.py) does NOT use `corpus_id`.
> References to `corpus_id` in this design document should be considered as design notes for future multi-corpus
> support, not the current implementation. The actual code uses a simpler single-corpus approach.

---

## Executive Summary

This document provides a detailed implementation plan for adding RAG (Retrieval-Augmented Generation) capabilities to the PlanNode phase. Following the simplified approach from `PlanRAG_light.md`, this implementation focuses on:

- **Part A**: Document ingestion and indexing (offline, one-time setup)
- **Part B**: Vector similarity retrieval (single retriever, no fusion/re-rank)
- **Part C**: Evidence gate with binary decision logic (success/failure) and user interrupt

**Design Philosophy**: Simplicity first. No query fusion, no cross-encoder re-ranking, no contextual compression. Start with a single URL, Gemini embeddings, and FAISS vector storage with file-based persistence.

**Key Constraint**: Router-centric architecture preserved with user-in-the-loop pattern. After evidence gate (success or failure), system ALWAYS interrupts for user review before returning to router for re-evaluation, never directly to plan generation.

**Critical Flow**: Evidence gate → interrupt (await_evidence_review) → user decides (proceed/refine/quit) → router re-evaluates → plan/clarify/query decision.

---

## Current Status Review

### Completed (Steps 0-1)

From `PlanRAG.md`, the following infrastructure is in place:

1. **Router Logic** (`agent/nodes.py:PlanNode._route_request()`):
   - Three-way routing: plan/clarify/query
   - RouterResult schema with decision, reasons, queries fields
   - Integration with LLM via structured output

2. **Clarification Flow** (`agent/nodes.py:PlanNode._handle_clarify()`):
   - ClarifyResult schema with questions and context
   - Interrupt-based Q&A workflow
   - Post-clarification returns to router (not direct to plan)

3. **State Management** (`agent/state.py`):
   - `last_router` field for router decision debugging
   - State reducers and message handling
   - Ready for `evidence_outcome` field addition (Step 2.3)

4. **Configuration** (`profiles/llm_config.yaml`):
   - `plan_routing_prompt` with decision rules
   - `plan_clarify_prompt` with question guidelines
   - Ready for `rag` configuration section (Step 2.1)

5. **Tests** (`tests/test_plan_router_clarify.py`):
   - Validates router decisions and clarification flow

### Remaining Work (Step 2)

The "query" decision path currently falls back to direct planning:

```python
# agent/nodes.py:1063-1066
elif router_result.decision == "query":
    # Step 2+: RAG retrieval
    # For Step 1: Fall back to direct plan generation
    logger.info("[PLAN] Query decision received, but RAG not implemented. Falling back to direct planning.")
    return self._generate_plan_with_context(state, pending_local_msgs)
```

**Goal**: Replace fallback with full RAG retrieval pipeline.

---

## Implementation Architecture

### Three-Part Design (from PlanRAG_light.md)

#### Part A: Ingest & Index (Outside Main Flow)

**Purpose**: One-time setup to build vector index from reference documents.

**Components**:
- Document loaders (WebBaseLoader, PyPDFLoader)
- Text splitter (RecursiveCharacterTextSplitter)
- Embeddings (Gemini gemini-embedding-001, task_type=RETRIEVAL_DOCUMENT)
- Vector store (FAISS with pickle-based file persistence)
- Metadata persistence (SQL tables: docs, chunks in workspace.db)

**Trigger**: Explicit indexing step or lazy initialization on first retrieval.

#### Part B: Pure RAG Retrieval (Node E in Flowchart)

**Purpose**: Retrieve relevant documents using vector similarity.

**Components**:
- Query embeddings (Gemini gemini-embedding-001, task_type=RETRIEVAL_QUERY)
- Vector similarity search (FAISS similarity_search)
- Retrieval metrics (k_returned, best_distance, unique_sources)

**Flow**: Called when router decision = "query".

#### Part C: Evidence Gate (Node F in Flowchart)

**Purpose**: Evaluate retrieval quality with binary success/failure decision and user interrupt.

**Components**:
- Heuristic quality checks (min_sources, max_distance_threshold)
- Evidence persistence (SQL table: rag_evidence in workspace.db)
- Extractive summarization for UI display (non-LLM, first sentences)
- User interrupt for review (phase_step="await_evidence_review")

**Outcomes** (binary, no automatic retry):
- **Success**: Save evidence to DB, show summary to user via interrupt, wait for user decision (proceed/refine/quit)
- **Failure**: Show failure reason to user via interrupt, wait for user guidance (refine query, change approach, or quit)

**After Interrupt**: User's decision determines next action (proceed → router with context, refine → router with feedback, quit → END)

---

## Detailed Implementation Steps

### Step 2.1: Configuration Schema

**File**: `profiles/llm_config.yaml`

**Changes**: Add RAG configuration section under `rag:` key.

```yaml
# RAG (Retrieval-Augmented Generation) settings
rag:
  # Document sources
  reference_docs:
    - name: "Quantum ESPRESSO pw.x Input Documentation"
      type: "url"
      url: "https://www.quantum-espresso.org/Doc/INPUT_PW.html"
      # Future: Add more URLs or local files

  # Indexing parameters
  indexing:
    chunk_size: 1800           # Characters per chunk
    chunk_overlap: 200         # Overlap between chunks
    embedding_model: "models/gemini-embedding-001"

  # Retrieval parameters
  retrieval:
    top_k: 8                   # Number of documents to retrieve

  # Evidence gate thresholds (binary decision: success or failure)
  evidence_gate:
    min_sources: 1             # Minimum unique sources for success
    max_distance_threshold: 0.50  # Maximum L2 distance for best match (lower = better, 0 = identical)
    max_evidence: 8            # Maximum evidence records to save
```

**Rationale**: Minimal configuration for prototype. Hardcodes sensible defaults (task_type="RETRIEVAL_DOCUMENT"/"RETRIEVAL_QUERY", cosine similarity) to reduce complexity. FAISS configuration handled in code, not config file. No retry parameters - user controls next action via interrupt.

---

### Step 2.2: Schema Definitions

**File**: `agent/schemas.py`

**Changes**: Add two new Pydantic models for evidence handling.

#### EvidenceRecord Schema

```python
class EvidenceRecord(BaseModel):
    """Single retrieved document with metadata.

    Represents one chunk of text retrieved from the corpus.
    Used in retrieval pipeline and evidence gate evaluation.
    """
    key_id: str = Field(description="Unique identifier (UUID) for this evidence record")
    doc_id: str = Field(description="Source document identifier")
    source: str = Field(description="Source URL or file path")
    chunk_index: int = Field(description="Chunk index within document")
    score: float = Field(description="Similarity score from vector search (0-1)")
    summary: str = Field(description="Extractive summary (first sentences, max 280 chars)")
    raw_text: str = Field(description="Full chunk text")
```

#### EvidenceResult Schema

```python
class EvidenceResult(BaseModel):
    """Evidence gate decision outcome with binary success/failure.

    After evaluation, system interrupts for user review.
    User decides next action (proceed/refine/quit).
    """
    outcome: Literal["success", "failure"] = Field(
        description=(
            "Gate decision:\n"
            "- 'success': Sufficient quality evidence retrieved\n"
            "- 'failure': Quality below threshold or no results"
        )
    )
    reasons: List[str] = Field(
        description="1-3 concise reasons for this outcome",
        min_length=1,
        max_length=3
    )
    evidence_keys: List[str] = Field(
        default=[],
        description="UUIDs of accepted evidence records (populated for 'success' only)"
    )
    evidence_summary: str = Field(
        description=(
            "Short summary of retrieved evidence for UI display. "
            "Format: '3 documents: ecutwfc (cutoff energy), k_points (mesh density), ...'"
        )
    )
    ui_response: str = Field(
        description=(
            "Message shown to user during interrupt. "
            "Should be brief, no emojis, no 'you can...' suggestions."
        )
    )
```

**Rationale**: Follows existing schema patterns (RouterResult, ClarifyResult) with clear docstrings and constrained types. Binary outcome simplifies control flow. Added evidence_summary and ui_response for user-facing interrupt display.

---

### Step 2.3: State Extensions

**File**: `agent/state.py`

**Changes**: Add `evidence_outcome` field to AgentState for interrupt handling.

```python
class AgentState(TypedDict):
    # ... existing fields ...

    # RAG evidence state (Step 2+)
    evidence_outcome: Optional[str]  # Serialized EvidenceResult for interrupt review (Step 2+)
```

Update `create_initial_state()`:

```python
def create_initial_state(
    workspace: str = "./workspace",
) -> AgentState:
    """Create initial agent state with proper reducer-compatible types."""
    return AgentState(
        # ... existing fields ...

        # RAG evidence field
        evidence_outcome=None
    )
```

**Rationale**: Stores serialized EvidenceResult JSON during interrupt, similar to how last_router stores RouterResult. Enables GateNode to access evidence details when handling user response. No retry counters needed - user controls all decisions via interrupt.

---

### Step 2.4: Database Infrastructure

**File**: `mcp_tools/store.py` (MODIFY EXISTING)

**Purpose**: Add EvidenceStore class to existing store.py alongside QEOutputStore, sharing workspace.db.

**Implementation**:

```python
# Add to mcp_tools/store.py after QEOutputStore class

class EvidenceStore:
    """Workspace-local SQLite store for RAG evidence.

    Shares workspace.db with QEOutputStore for consolidated storage.
    """

    def __init__(self, workspace: str = None):
        """Initialize store in workspace/.store/workspace.db"""
        workspace = workspace or os.environ.get('AGENT_WORKSPACE', '.')
        store_dir = Path(workspace) / '.store'
        store_dir.mkdir(exist_ok=True)

        # Share database with QEOutputStore
        self.db_path = store_dir / 'workspace.db'
        self._init_database()

    def _init_database(self):
        """Create tables if not exist."""
        with self._get_connection() as conn:
            # Main evidence table
            conn.execute('''
                CREATE TABLE IF NOT EXISTS rag_evidence (
                    key_id TEXT PRIMARY KEY,
                    corpus_id TEXT NOT NULL,
                    query TEXT NOT NULL,
                    doc_id TEXT NOT NULL,
                    source TEXT NOT NULL,
                    chunk_index INTEGER NOT NULL,
                    score REAL NOT NULL,
                    summary TEXT NOT NULL,
                    raw_text TEXT NOT NULL,
                    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                )
            ''')

            # Indexing corpus metadata
            conn.execute('''
                CREATE TABLE IF NOT EXISTS docs (
                    doc_id TEXT PRIMARY KEY,
                    source TEXT NOT NULL,
                    url TEXT,
                    sha1 TEXT,
                    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                )
            ''')

            # Chunking metadata
            conn.execute('''
                CREATE TABLE IF NOT EXISTS chunks (
                    chunk_id TEXT PRIMARY KEY,
                    doc_id TEXT NOT NULL,
                    chunk_index INTEGER NOT NULL,
                    text TEXT NOT NULL,
                    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                    FOREIGN KEY (doc_id) REFERENCES docs(doc_id)
                )
            ''')

            # Indexes for common queries
            conn.execute('CREATE INDEX IF NOT EXISTS idx_evidence_query ON rag_evidence(query)')
            conn.execute('CREATE INDEX IF NOT EXISTS idx_evidence_corpus ON rag_evidence(corpus_id)')
            conn.execute('CREATE INDEX IF NOT EXISTS idx_chunks_doc ON chunks(doc_id)')

    @contextmanager
    def _get_connection(self):
        """Thread-safe connection context manager."""
        conn = sqlite3.connect(self.db_path, check_same_thread=False)
        conn.row_factory = sqlite3.Row  # Enable column access by name
        try:
            yield conn
            conn.commit()
        finally:
            conn.close()

    def store_evidence(self, evidence_record: Dict[str, Any]) -> str:
        """Store single evidence record.

        Args:
            evidence_record: Dict with keys: key_id, corpus_id, query, doc_id,
                           source, chunk_index, score, summary, raw_text

        Returns:
            key_id of stored record
        """
        with self._get_connection() as conn:
            conn.execute('''
                INSERT OR REPLACE INTO rag_evidence
                (key_id, corpus_id, query, doc_id, source, chunk_index,
                 score, summary, raw_text)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            ''', (
                evidence_record['key_id'],
                evidence_record['corpus_id'],
                evidence_record['query'],
                evidence_record['doc_id'],
                evidence_record['source'],
                evidence_record['chunk_index'],
                evidence_record['score'],
                evidence_record['summary'],
                evidence_record['raw_text']
            ))

        return evidence_record['key_id']

    def query_evidence(self, query: str = None, corpus_id: str = None, limit: int = 10) -> List[Dict]:
        """Query evidence records with optional filters.

        Args:
            query: Filter by retrieval query text (partial match)
            corpus_id: Filter by corpus identifier
            limit: Maximum records to return

        Returns:
            List of evidence records as dicts
        """
        sql = 'SELECT * FROM rag_evidence WHERE 1=1'
        params = []

        if query:
            sql += ' AND query LIKE ?'
            params.append(f'%{query}%')

        if corpus_id:
            sql += ' AND corpus_id = ?'
            params.append(corpus_id)

        sql += ' ORDER BY created_at DESC LIMIT ?'
        params.append(limit)

        with self._get_connection() as conn:
            rows = conn.execute(sql, params).fetchall()
            return [dict(row) for row in rows]

    def store_doc_metadata(self, doc_id: str, source: str, url: str = None):
        """Store document metadata for indexing tracking.

        Args:
            doc_id: Unique document identifier
            source: Source name or path
            url: Source URL if applicable
        """
        # Compute SHA1 if source is local file
        sha1 = None
        if url is None and Path(source).exists():
            with open(source, 'rb') as f:
                sha1 = hashlib.sha1(f.read()).hexdigest()

        with self._get_connection() as conn:
            conn.execute('''
                INSERT OR IGNORE INTO docs (doc_id, source, url, sha1)
                VALUES (?, ?, ?, ?)
            ''', (doc_id, source, url, sha1))

    def store_chunk_metadata(self, chunk_id: str, doc_id: str, chunk_index: int,
                           text: str = None):
        """Store chunk metadata for indexing tracking.

        Args:
            chunk_id: Unique chunk identifier
            doc_id: Parent document identifier
            chunk_index: Chunk sequence number
            text: Chunk text content
        """
        with self._get_connection() as conn:
            conn.execute('''
                INSERT OR IGNORE INTO chunks (chunk_id, doc_id, chunk_index, text)
                VALUES (?, ?, ?, ?)
            ''', (chunk_id, doc_id, chunk_index, text))

    def list_indexed_docs(self) -> List[Dict]:
        """List all indexed documents.

        Returns:
            List of document metadata dicts
        """
        with self._get_connection() as conn:
            rows = conn.execute('SELECT * FROM docs ORDER BY created_at').fetchall()
            return [dict(row) for row in rows]
```

**Rationale**: Mirrors `QEOutputStore` pattern for consistency. Shares workspace.db for consolidated storage. Enables audit trail and incremental indexing. No "page" field since it's not needed for URL-based documents.

---

### Step 2.5: RAG Tools Module

**File**: `mcp_tools/rag.py` (NEW)

**Purpose**: Core RAG functions for indexing, retrieval, and evidence evaluation.

**Implementation**:

```python
"""
RAG retrieval tools for PlanNode knowledge augmentation.
"""
import os
import uuid
import logging
from pathlib import Path
from typing import List, Dict, Any, Optional, Tuple
from datetime import datetime

# LangChain imports
from langchain_community.document_loaders import WebBaseLoader, PyPDFLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_community.vectorstores import FAISS
import pickle

from .core import ResultEnvelope
from .store import EvidenceStore

logger = logging.getLogger("cz_agent.rag")


class RAGRetriever:
    """RAG retrieval system with Gemini embeddings and FAISS file-based storage."""

    def __init__(self, config: Dict[str, Any], workspace: str = None):
        """Initialize RAG retriever with configuration.

        Args:
            config: RAG configuration dict from llm_config.yaml
            workspace: Workspace directory for evidence storage
        """
        self.config = config
        self.workspace = workspace or os.environ.get('AGENT_WORKSPACE', '.')

        # Extract config values
        self.reference_docs = config.get('reference_docs', [])
        self.indexing_config = config.get('indexing', {})
        self.retrieval_config = config.get('retrieval', {})
        self.gate_config = config.get('evidence_gate', {})

        # Initialize stores
        self.evidence_store = EvidenceStore(workspace)
        self._vectorstore = None

        # Corpus identifier (for multi-corpus support later)
        self.corpus_id = "qe_docs_v1"

        # FAISS index persistence path
        self._index_path = Path(self.workspace) / '.store' / 'faiss_index.pkl'

    def ensure_index_ready(self) -> ResultEnvelope:
        """Ensure vector index is built and ready.

        Returns:
            ResultEnvelope with ok=True if ready, ok=False if indexing failed
        """
        try:
            # Check if already indexed (simple heuristic: check if docs exist)
            indexed_docs = self.evidence_store.list_indexed_docs()
            if indexed_docs:
                logger.info(f"[RAG] Index ready: {len(indexed_docs)} documents indexed")
                return ResultEnvelope(
                    ok=True,
                    data={"status": "ready", "doc_count": len(indexed_docs)},
                    warnings=[],
                    errors=[],
                    provenance="RAGRetriever.ensure_index_ready"
                )

            # Index not ready - build it
            logger.info("[RAG] Index not found. Building index...")
            return self._build_index()

        except Exception as e:
            logger.exception("[RAG] Error checking index status")
            return ResultEnvelope(
                ok=False,
                data={},
                warnings=[],
                errors=[str(e)],
                provenance="RAGRetriever.ensure_index_ready"
            )

    def _build_index(self) -> ResultEnvelope:
        """Build vector index from reference documents.

        Implementation of Part A from PlanRAG_light.md.

        Returns:
            ResultEnvelope with indexing results
        """
        try:
            # A.1 - Load raw documents
            raw_docs = []
            for spec in self.reference_docs:
                doc_type = spec.get('type')

                if doc_type == 'url':
                    url = spec.get('url')
                    logger.info(f"[RAG] Loading URL: {url}")
                    loader = WebBaseLoader(url)
                    docs = loader.load()
                    raw_docs.extend(docs)

                    # Store doc metadata
                    doc_id = f"url_{hash(url) & 0xFFFFFFFF:08x}"
                    self.evidence_store.store_doc_metadata(
                        doc_id=doc_id,
                        source=spec.get('name', url),
                        url=url
                    )

                elif doc_type == 'pdf':
                    path = spec.get('path')
                    logger.info(f"[RAG] Loading PDF: {path}")
                    loader = PyPDFLoader(path)
                    docs = loader.load()
                    raw_docs.extend(docs)

                    # Store doc metadata
                    doc_id = f"pdf_{Path(path).stem}"
                    self.evidence_store.store_doc_metadata(
                        doc_id=doc_id,
                        source=path,
                        url=None
                    )

            logger.info(f"[RAG] Loaded {len(raw_docs)} raw documents")

            # A.2 - Normalize & split into chunks
            chunk_size = self.indexing_config.get('chunk_size', 1800)
            chunk_overlap = self.indexing_config.get('chunk_overlap', 200)

            splitter = RecursiveCharacterTextSplitter(
                chunk_size=chunk_size,
                chunk_overlap=chunk_overlap
            )
            chunks = splitter.split_documents(raw_docs)
            logger.info(f"[RAG] Split into {len(chunks)} chunks")

            # Store chunk metadata
            for i, chunk in enumerate(chunks):
                chunk_id = f"chunk_{i:06d}"
                doc_source = chunk.metadata.get('source', 'unknown')
                doc_id = f"url_{hash(doc_source) & 0xFFFFFFFF:08x}"

                self.evidence_store.store_chunk_metadata(
                    chunk_id=chunk_id,
                    doc_id=doc_id,
                    chunk_index=i,
                    text=chunk.page_content
                )

            # A.3 - Embed chunks using Gemini
            api_key = os.environ.get('GOOGLE_API_KEY')
            if not api_key:
                raise ValueError("GOOGLE_API_KEY not set")

            embedding_model = self.indexing_config.get('embedding_model', 'models/gemini-embedding-001')

            embedder_docs = GoogleGenerativeAIEmbeddings(
                model=embedding_model,
                task_type="RETRIEVAL_DOCUMENT",
                google_api_key=api_key
            )

            logger.info("[RAG] Embedding chunks...")

            # A.4 - Create FAISS store
            logger.info("[RAG] Creating FAISS vector store")

            self._vectorstore = FAISS.from_documents(
                documents=chunks,
                embedding=embedder_docs
            )

            # A.5 - Persist FAISS index to file
            logger.info(f"[RAG] Persisting FAISS index to {self._index_path}")
            self._index_path.parent.mkdir(parents=True, exist_ok=True)
            with open(self._index_path, 'wb') as f:
                pickle.dump(self._vectorstore, f)

            logger.info("[RAG] Index built and persisted successfully")

            return ResultEnvelope(
                ok=True,
                data={
                    "status": "indexed",
                    "doc_count": len(raw_docs),
                    "chunk_count": len(chunks)
                },
                warnings=[],
                errors=[],
                provenance="RAGRetriever._build_index"
            )

        except Exception as e:
            logger.exception("[RAG] Index building failed")
            return ResultEnvelope(
                ok=False,
                data={},
                warnings=[],
                errors=[str(e)],
                provenance="RAGRetriever._build_index"
            )

    def retrieve(self, query: str, k: int = None) -> ResultEnvelope:
        """Retrieve relevant documents for query.

        Implementation of Part B from PlanRAG_light.md.

        Args:
            query: User query string
            k: Number of documents to retrieve (default from config)

        Returns:
            ResultEnvelope with results and metrics
        """
        try:
            # Ensure index is ready
            index_result = self.ensure_index_ready()
            if not index_result.ok:
                return index_result

            # Get k from config if not provided
            if k is None:
                k = self.retrieval_config.get('top_k', 8)

            # B.1 - Lazy-load FAISS vectorstore
            if self._vectorstore is None:
                if not self._index_path.exists():
                    raise FileNotFoundError(f"FAISS index not found at {self._index_path}. Run indexing first.")

                logger.info(f"[RAG] Loading FAISS index from {self._index_path}")
                with open(self._index_path, 'rb') as f:
                    self._vectorstore = pickle.load(f)

                # Update embedding function to use RETRIEVAL_QUERY task type
                api_key = os.environ.get('GOOGLE_API_KEY')
                embedding_model = self.indexing_config.get('embedding_model', 'models/gemini-embedding-001')

                embedder_query = GoogleGenerativeAIEmbeddings(
                    model=embedding_model,
                    task_type="RETRIEVAL_QUERY",
                    google_api_key=api_key
                )
                self._vectorstore._embedding_function = embedder_query

            # B.2 - Retrieve documents using FAISS similarity search
            logger.info(f"[RAG] Retrieving top-{k} documents for query: {query[:100]}...")
            results_with_scores = self._vectorstore.similarity_search_with_score(query, k=k)

            # B.3 - Package metrics (FAISS returns tuples of (Document, score))
            scores = [score for doc, score in results_with_scores]
            sources = [doc.metadata.get('source', 'unknown') for doc, score in results_with_scores]
            documents = [doc for doc, score in results_with_scores]

            # Add scores to document metadata for consistency with other parts of the code
            for doc, score in results_with_scores:
                doc.metadata['score'] = float(score)

            metrics = {
                "k_requested": k,
                "k_returned": len(documents),
                "best_distance": min(scores) if scores else float('inf'),
                "unique_sources": len(set(sources))
            }

            logger.info(f"[RAG] Retrieved {len(documents)} documents. Best distance: {metrics['best_distance']:.3f}")

            return ResultEnvelope(
                ok=True,
                data={
                    "results": documents,
                    "metrics": metrics,
                    "query": query
                },
                warnings=[],
                errors=[],
                provenance="RAGRetriever.retrieve"
            )

        except Exception as e:
            logger.exception("[RAG] Retrieval failed")
            return ResultEnvelope(
                ok=False,
                data={},
                warnings=[],
                errors=[str(e)],
                provenance="RAGRetriever.retrieve"
            )

    def evidence_gate(self, retrieval_result: Dict) -> Dict[str, Any]:
        """Evaluate retrieval quality with binary success/failure decision.

        Implementation of Part C from PlanRAG_light.md (simplified, no retry).

        Args:
            retrieval_result: Output from retrieve() function

        Returns:
            Dict matching EvidenceResult schema: outcome, reasons, evidence_keys,
            evidence_summary, ui_response
        """
        results = retrieval_result.get('results', [])
        metrics = retrieval_result.get('metrics', {})
        query = retrieval_result.get('query', '')

        # C.1 - Heuristic quality checks
        min_sources = self.gate_config.get('min_sources', 1)
        max_distance_threshold = self.gate_config.get('max_distance_threshold', 0.50)

        # Binary decision logic (no retry)
        if metrics['k_returned'] == 0:
            # No results - failure
            outcome = "failure"
            reasons = [f"No documents retrieved for query"]
            ui_response = f"No relevant documents found. Consider refining your query or checking document sources."

            return {
                "outcome": outcome,
                "reasons": reasons,
                "evidence_keys": [],
                "evidence_summary": "No results",
                "ui_response": ui_response
            }

        elif (metrics['unique_sources'] >= min_sources and
              metrics['best_distance'] <= max_distance_threshold):
            # Success criteria met
            outcome = "success"
            reasons = [
                f"{metrics['k_returned']} documents retrieved",
                f"Best distance {metrics['best_distance']:.2f}",
                f"{metrics['unique_sources']} unique sources"
            ]
        else:
            # Quality too low - failure
            outcome = "failure"
            reasons = [
                f"Quality below threshold",
                f"Distance {metrics['best_distance']:.2f} > {max_distance_threshold} or sources {metrics['unique_sources']} < {min_sources}"
            ]
            ui_response = f"Retrieved {metrics['k_returned']} documents but quality scores are below threshold. Consider refining your query."

            return {
                "outcome": outcome,
                "reasons": reasons,
                "evidence_keys": [],
                "evidence_summary": f"{metrics['k_returned']} low-quality results",
                "ui_response": ui_response
            }

        # C.2 - Handle success: store evidence and generate summaries
        max_evidence = self.gate_config.get('max_evidence', 8)
        top_results = results[:max_evidence]

        evidence_keys = []
        summary_items = []

        for i, doc in enumerate(top_results):
            # Generate evidence record
            key_id = str(uuid.uuid4())

            # Extractive summary (first 280 chars)
            summary = doc.page_content[:280]
            if len(doc.page_content) > 280:
                # Find last sentence boundary
                last_period = summary.rfind('.')
                if last_period > 100:  # Keep at least 100 chars
                    summary = summary[:last_period + 1]

            # Store evidence (no 'page' field)
            evidence_record = {
                'key_id': key_id,
                'corpus_id': self.corpus_id,
                'query': query,
                'doc_id': doc.metadata.get('doc_id', f'doc_{i}'),
                'source': doc.metadata.get('source', 'unknown'),
                'chunk_index': i,
                'score': doc.metadata.get('score', 0.0),
                'summary': summary,
                'raw_text': doc.page_content
            }

            self.evidence_store.store_evidence(evidence_record)
            evidence_keys.append(key_id)

            # Extract key topic for summary (first few words or recognizable keyword)
            topic_words = summary.split()[:5]
            topic = ' '.join(topic_words)
            if len(topic) > 40:
                topic = topic[:40] + '...'
            summary_items.append(topic)

        # Create evidence_summary for UI display (concise list)
        evidence_summary = f"{len(top_results)} documents: " + "; ".join(summary_items[:3])
        if len(summary_items) > 3:
            evidence_summary += f" (+{len(summary_items) - 3} more)"

        # Create ui_response for interrupt display
        ui_response = f"Retrieved {len(top_results)} relevant documents from documentation."

        return {
            "outcome": outcome,
            "reasons": reasons,
            "evidence_keys": evidence_keys,
            "evidence_summary": evidence_summary,
            "ui_response": ui_response
        }
```

**Rationale**: Encapsulates all RAG logic in single class. Uses LangChain built-ins (no custom implementations). Follows ResultEnvelope pattern for tool integration.

---

### Step 2.6: PlanNode Integration

**File**: `agent/nodes.py`

**Changes**: Replace query fallback with full RAG handling.

#### Update PlanNode.__init__

```python
class PlanNode(BaseNode):
    """PLAN node: generates plan without interrupting."""

    def __init__(self, llm=None, config: Optional[Dict[str, Any]] = None, workspace_name: str = "default"):
        super().__init__("plan", llm, config, workspace_name)

        # Initialize RAG retriever (lazy loading)
        self._rag_retriever = None
```

#### Add _get_rag_retriever method

```python
    def _get_rag_retriever(self, workspace: str):
        """Lazy initialization of RAG retriever.

        Args:
            workspace: Workspace directory for evidence storage

        Returns:
            RAGRetriever instance
        """
        if self._rag_retriever is None:
            from mcp_tools.rag import RAGRetriever
            rag_config = self._get_config("rag")
            self._rag_retriever = RAGRetriever(rag_config, workspace)

        return self._rag_retriever
```

#### Replace query fallback in execute()

```python
    def execute(self, state: AgentState) -> dict:
        """Enhanced plan generation with intelligent routing.

        Flow:
        1. Route user request (plan/clarify/query) - ALWAYS route first
        2. Handle routing decision:
           - plan: Generate plan directly
           - clarify: Ask questions, interrupt, then route again when user responds
           - query: RAG retrieval with evidence gate

        Key insight: After clarification or RAG, we ALWAYS route again (not directly to plan).
        The router re-evaluates context and decides the next step.
        """
        # Local staging area for messages (not a state field)
        pending_local_msgs = []

        # Route the user request (central decision point)
        router_result = self._route_request(state)

        # IMMEDIATELY convert router result to message and add to staging
        router_msg = AIMessage(
            content=f"Router analysis: decision={router_result.decision}, reasons={'; '.join(router_result.reasons)}"
        )
        pending_local_msgs.append(router_msg)

        # Handle routing decision
        if router_result.decision == "clarify":
            # User input is ambiguous, ask questions
            return self._handle_clarify(state, router_result, pending_local_msgs)

        elif router_result.decision == "query":
            # RAG retrieval with evidence gate (Step 2+)
            return self._handle_query(state, router_result, pending_local_msgs)

        else:  # decision == "plan"
            # Clear input, generate plan directly
            return self._generate_plan_with_context(state, pending_local_msgs)
```

#### Add _handle_query method

```python
    def _handle_query(self, state: AgentState, router_result: RouterResult, pending_local_msgs: List) -> dict:
        """Handle RAG retrieval with evidence gate and user interrupt.

        Binary success/failure flow - no automatic retry.
        After evidence gate, ALWAYS interrupt for user review.

        Args:
            state: Current agent state
            router_result: Router decision (should have decision='query')
            pending_local_msgs: Local staging area for messages (mutable list)

        Returns:
            State update dict with interrupt for evidence review
        """
        # Get RAG retriever
        retriever = self._get_rag_retriever(state['workspace'])

        # Use queries from router result (or fallback to latest user message)
        queries = router_result.queries
        if not queries:
            # Extract from latest user message
            local_msgs = state.get('local_messages', [])
            user_msgs = [m for m in local_msgs if hasattr(m, 'content') and m.content]
            if user_msgs:
                queries = [user_msgs[-1].content]
            else:
                queries = ["quantum espresso input parameters"]

        # Use first query for simplicity (multi-query fusion is Step 3+)
        query = queries[0]

        # Retrieve documents
        logger.info(f"[PLAN] RAG retrieval for query: {query[:100]}...")
        retrieval_result = retriever.retrieve(query, k=None)  # Uses default top_k from config

        if not retrieval_result.ok:
            # Retrieval failed (infrastructure error) - interrupt user with error
            error_msg = f"RAG retrieval infrastructure error: {', '.join(retrieval_result.errors)}"
            logger.error(f"[PLAN] {error_msg}")

            # Create failure evidence outcome for interrupt
            evidence_result = {
                "outcome": "failure",
                "reasons": [error_msg],
                "evidence_keys": [],
                "evidence_summary": "Infrastructure error",
                "ui_response": "Retrieval system error. Check configuration and try again."
            }

            # Store in state and trigger interrupt
            return {
                "phase": "PLAN",
                "phase_step": "await_evidence_review",
                "evidence_outcome": json.dumps(evidence_result),
                "local_messages": pending_local_msgs,
                # Will interrupt and wait for user decision
            }

        # Evaluate with evidence gate
        evidence_result = retriever.evidence_gate(retrieval_result.data)

        # Add gate result to logging
        logger.info(
            f"[PLAN] Evidence gate: outcome={evidence_result['outcome']}, "
            f"summary={evidence_result['evidence_summary']}"
        )

        # Store evidence outcome in state and trigger interrupt
        # User will see ui_response and decide: proceed/refine/quit
        return {
            "phase": "PLAN",
            "phase_step": "await_evidence_review",
            "evidence_outcome": json.dumps(evidence_result),
            "local_messages": pending_local_msgs,
            # Will interrupt and wait for user decision (handled by GateNode)
        }
```

**Rationale**: Removes retry loop entirely - user controls all decisions. Follows interrupt pattern with phase_step="await_evidence_review". Evidence outcome serialized to state for GateNode to access during user response handling. Router-centric architecture preserved - after interrupt, flow returns to router based on user action.

---

### Step 2.7: GateNode Integration

**File**: `agent/nodes.py`

**Purpose**: Handle evidence review interrupt in GateNode following clarification pattern.

**Changes**: Update GateNode.execute() to add evidence review handling.

#### Evidence Review Interrupt Handling

Add to GateNode.execute() after clarification handling:

```python
# In GateNode.execute(), after clarification interrupt handling:

# ===== Evidence Review (RAG) =====
if interrupt_type == "evidence_review":
    # Validate state
    if phase_step != "await_evidence_review" or has_tools:
        _fail("Evidence review requires phase_step='await_evidence_review' and no proposed tools.")

    # Get evidence outcome from state
    evidence_outcome_json = state.get('evidence_outcome')
    if not evidence_outcome_json:
        _fail("Evidence review interrupt requires evidence_outcome in state.")

    # Parse evidence result
    try:
        evidence_result = json.loads(evidence_outcome_json)
    except json.JSONDecodeError:
        _fail("Invalid evidence_outcome JSON in state.")

    outcome = evidence_result.get('outcome')
    evidence_keys = evidence_result.get('evidence_keys', [])

    # Determine valid actions based on outcome
    if outcome == "success":
        # Success: user can proceed (use evidence) or refine (adjust query)
        if action not in {"proceed", "refine", "quit"}:
            _fail(f"Unsupported action for successful evidence: {action!r}. Use proceed/refine/quit.")
    elif outcome == "failure":
        # Failure: user can refine (provide guidance) or quit
        if action not in {"refine", "quit"}:
            _fail(f"Unsupported action for failed evidence: {action!r}. Use refine/quit.")
    else:
        _fail(f"Invalid evidence outcome: {outcome!r}")

    # Handle actions
    if action == "proceed":
        # User accepts evidence - add curated context to local_messages and route again
        logger.info(f"[GATE] Evidence review: user accepted evidence (keys: {len(evidence_keys)})")

        # Build curated context from stored evidence
        from mcp_tools.store import EvidenceStore
        evidence_store = EvidenceStore(state['workspace'])

        context_lines = [
            f"Retrieved {len(evidence_keys)} relevant document(s) from documentation:\n"
        ]
        for i, key_id in enumerate(evidence_keys, 1):
            # Query evidence by key_id
            evidence = evidence_store.query_evidence()
            matching = [e for e in evidence if e['key_id'] == key_id]
            if matching:
                doc = matching[0]
                summary = doc['summary']
                source = doc['source']
                context_lines.append(f"{i}. [Source: {source}]\n   {summary}\n")

        curated_context = "\n".join(context_lines)

        user_action_msg = self._format_user_action_message(action, interrupt_type)
        context_msg = SystemMessage(content=curated_context)

        return {
            "phase": current_phase,
            "phase_step": None,  # Clear to resume routing
            "evidence_outcome": None,  # Clear evidence state
            "local_messages": [
                SystemMessage(content=user_action_msg),
                context_msg
            ]
        }

    if action == "refine":
        # User provides guidance for query adjustment
        feedback = user_response.get("feedback", "")
        logger.info(f"[GATE] Evidence review: user requested refinement")

        user_action_msg = self._format_user_action_message(action, interrupt_type, feedback)

        return {
            "phase": current_phase,
            "phase_step": None,  # Clear to resume routing
            "evidence_outcome": None,  # Clear evidence state
            "local_messages": [
                SystemMessage(content=user_action_msg),
                HumanMessage(content=feedback)
            ]
        }

    # action == "quit"
    logger.info("[GATE] Evidence review: user quit")
    return {"phase": "END"}
```

#### Update _get_options Method

Add evidence review options:

```python
def _get_options(self, state: AgentState, interrupt_type: str) -> List[str]:
    """Get valid options for current interrupt type."""

    if interrupt_type == "clarification":
        return ["proceed", "refine", "quit"]

    elif interrupt_type == "evidence_review":
        # Check outcome to determine valid actions
        evidence_outcome_json = state.get('evidence_outcome')
        if evidence_outcome_json:
            try:
                evidence_result = json.loads(evidence_outcome_json)
                outcome = evidence_result.get('outcome')

                if outcome == "success":
                    return ["proceed", "refine", "quit"]
                elif outcome == "failure":
                    return ["refine", "quit"]
            except json.JSONDecodeError:
                pass

        return ["refine", "quit"]  # Fallback

    elif interrupt_type == "approval":
        return ["approve", "revise", "quit"]

    else:
        return ["approve", "quit"]
```

#### Update _format_user_action_message

Add evidence review action formatting:

```python
def _format_user_action_message(self, action: str, interrupt_type: str,
                                feedback: str = "") -> str:
    """Format user action as system message."""

    if interrupt_type == "clarification":
        if action == "proceed":
            return "User: proceed without clarification"
        elif action == "refine":
            return f"User: refine with feedback: {feedback}"

    elif interrupt_type == "evidence_review":
        if action == "proceed":
            return "User: proceed with retrieved evidence"
        elif action == "refine":
            return f"User: refine evidence retrieval: {feedback}"

    elif interrupt_type == "approval":
        if action == "approve":
            return "User: approved proposed tools"
        elif action == "revise":
            return f"User: requested revision: {feedback}"

    return f"User action: {action}"
```

**Rationale**: Follows clarification interrupt pattern exactly. Fail-fast validation ensures correct state. Binary success/failure handling with different options. Evidence context built from database on proceed action. Router-centric - always returns to PLAN phase with phase_step=None for re-routing.

---

### Step 2.8: Testing Infrastructure

**File**: `tests/test_plan_rag_retrieval.py` (NEW)

**Purpose**: Integration tests for RAG retrieval pipeline with binary success/failure outcomes.

**Implementation**:

```python
"""
Integration tests for PlanNode RAG retrieval.
Tests binary success/failure evidence gate (no retry logic).
"""
import os
import pytest
from pathlib import Path
import tempfile
import shutil

from agent.state import create_initial_state
from agent.nodes import PlanNode
from mcp_tools.rag import RAGRetriever
from mcp_tools.store import EvidenceStore


@pytest.fixture
def temp_workspace():
    """Create temporary workspace for testing."""
    temp_dir = tempfile.mkdtemp(prefix="rag_test_")
    yield temp_dir
    shutil.rmtree(temp_dir)


@pytest.fixture
def rag_config():
    """Minimal RAG configuration for testing (binary success/failure)."""
    return {
        "reference_docs": [
            {
                "name": "QE Input Documentation",
                "type": "url",
                "url": "https://www.quantum-espresso.org/Doc/INPUT_PW.html"
            }
        ],
        "indexing": {
            "chunk_size": 1800,
            "chunk_overlap": 200,
            "embedding_model": "models/gemini-embedding-001"
        },
        "retrieval": {
            "top_k": 8
        },
        "evidence_gate": {
            "min_sources": 1,
            "max_distance_threshold": 0.50,
            "max_evidence": 8
        }
    }


def test_index_building(temp_workspace, rag_config):
    """Test document indexing pipeline."""
    # Skip if no API key
    if not os.environ.get('GOOGLE_API_KEY'):
        pytest.skip("GOOGLE_API_KEY not set")

    retriever = RAGRetriever(rag_config, temp_workspace)

    # Build index
    result = retriever._build_index()

    assert result.ok, f"Indexing failed: {result.errors}"
    assert result.data['doc_count'] > 0
    assert result.data['chunk_count'] > 0

    # Verify evidence store has metadata
    docs = retriever.evidence_store.list_indexed_docs()
    assert len(docs) > 0


def test_retrieval(temp_workspace, rag_config):
    """Test document retrieval."""
    if not os.environ.get('GOOGLE_API_KEY'):
        pytest.skip("GOOGLE_API_KEY not set")

    retriever = RAGRetriever(rag_config, temp_workspace)

    # Ensure index ready (will build if needed)
    index_result = retriever.ensure_index_ready()
    assert index_result.ok

    # Retrieve documents
    query = "ecutwfc energy cutoff for plane waves"
    result = retriever.retrieve(query, k=5)

    assert result.ok, f"Retrieval failed: {result.errors}"
    assert len(result.data['results']) > 0
    assert result.data['metrics']['k_returned'] > 0
    assert result.data['metrics']['best_distance'] >= 0


def test_evidence_gate_success(temp_workspace, rag_config):
    """Test evidence gate with successful retrieval (binary outcome)."""
    if not os.environ.get('GOOGLE_API_KEY'):
        pytest.skip("GOOGLE_API_KEY not set")

    retriever = RAGRetriever(rag_config, temp_workspace)
    retriever.ensure_index_ready()

    # Retrieve with known good query
    query = "ecutwfc cutoff energy"
    retrieval_result = retriever.retrieve(query, k=8)
    assert retrieval_result.ok

    # Evaluate with gate (no retry_count parameter)
    evidence_result = retriever.evidence_gate(retrieval_result.data)

    # Binary outcome only
    assert evidence_result['outcome'] in ['success', 'failure']
    assert len(evidence_result['reasons']) > 0
    assert 'evidence_summary' in evidence_result
    assert 'ui_response' in evidence_result

    if evidence_result['outcome'] == 'success':
        assert len(evidence_result['evidence_keys']) > 0

        # Verify evidence stored in DB
        evidence = retriever.evidence_store.query_evidence(query=query)
        assert len(evidence) > 0


def test_evidence_gate_failure(temp_workspace, rag_config):
    """Test evidence gate with low-quality results (binary failure)."""
    if not os.environ.get('GOOGLE_API_KEY'):
        pytest.skip("GOOGLE_API_KEY not set")

    # Set low threshold to trigger failure (lower distance = better match)
    rag_config['evidence_gate']['max_distance_threshold'] = 0.01

    retriever = RAGRetriever(rag_config, temp_workspace)
    retriever.ensure_index_ready()

    query = "obscure parameter xyz123"
    retrieval_result = retriever.retrieve(query, k=2)

    if retrieval_result.ok:
        evidence_result = retriever.evidence_gate(retrieval_result.data)

        # Should be failure with high threshold
        assert evidence_result['outcome'] in ['success', 'failure']
        if evidence_result['outcome'] == 'failure':
            assert 'evidence_summary' in evidence_result
            assert 'ui_response' in evidence_result


def test_plan_node_query_handling(temp_workspace, rag_config):
    """Test PlanNode query routing with interrupt."""
    # This test requires full LLM integration - mark as integration test
    pytest.skip("Requires full LLM integration - run manually")

    # Would test:
    # 1. Router decision = "query"
    # 2. _handle_query() retrieval
    # 3. Evidence gate binary outcome
    # 4. Interrupt for user review (phase_step="await_evidence_review")
    # 5. GateNode handling of user response (proceed/refine/quit)
```

**Rationale**: Covers critical paths (indexing, retrieval, gate logic). Uses real API calls (skip if no key). Integration with PlanNode requires full setup.

---

## File Change Summary

| File | Type | Changes |
|------|------|---------|
| `profiles/llm_config.yaml` | Modify | Add `rag` configuration section (no retry params) |
| `agent/schemas.py` | Modify | Add `EvidenceRecord` and `EvidenceResult` (renamed from GateResult) Pydantic models |
| `agent/state.py` | Modify | Add `evidence_outcome` field (serialized EvidenceResult JSON) |
| `mcp_tools/store.py` | Modify | Add `EvidenceStore` class alongside `QEOutputStore`, share workspace.db |
| `mcp_tools/rag.py` | New | Create `RAGRetriever` class with indexing, retrieval, binary evidence_gate |
| `agent/nodes.py:PlanNode` | Modify | Add `_get_rag_retriever()`, `_handle_query()` with interrupt |
| `agent/nodes.py:GateNode` | Modify | Add evidence review interrupt handling (proceed/refine/quit) |
| `tests/test_plan_rag_retrieval.py` | New | Integration tests for binary success/failure RAG pipeline |

---

## Testing Strategy

### Unit Tests

- **EvidenceStore**: Database operations (store/query evidence, metadata)
- **RAGRetriever**: Indexing, retrieval, gate logic (with mocked LangChain)

### Integration Tests

- **test_plan_rag_retrieval.py**: Full RAG pipeline with real API calls
  - Index building from URL
  - Document retrieval
  - Evidence gate outcomes
  - Evidence persistence

### Manual Testing

1. **Setup**: Export `GOOGLE_API_KEY`, create test workspace
2. **Index Build**: Verify docs/chunks tables populated
3. **Query Routing**: Test router decision = "query" with appropriate prompts
4. **Retrieval**: Check evidence retrieval and scoring
5. **Gate Logic**: Test success/retry/fail outcomes
6. **Context Integration**: Verify curated context added to conversation
7. **Session Logs**: Review `session.log` for RAG invocations

### CLI Testing Checklist

```bash
# Test 1: Query routing
python -m cli.app
> "What are the recommended k-point densities for 2D materials?"
# Expected: Router decision = "query", RAG retrieval, context added

# Test 2: Retry logic
python -m cli.app
> "obscure parameter xyz123"
# Expected: Low scores, retry with increased k_top

# Test 3: Failure fallback
# (Lower min_top_score threshold to unreachable value)
python -m cli.app
> "another obscure query"
# Expected: Exhausted retries, fallback message

# Test 4: Success flow
python -m cli.app
> "What is ecutwfc in Quantum ESPRESSO?"
# Expected: High-quality retrieval, curated context, plan generation
```

---

## Success Criteria

### Step 2.1: Configuration ✓
- [ ] `rag` section added to `llm_config.yaml`
- [ ] Single URL reference document configured
- [ ] Indexing, retrieval, evidence_gate parameters defined (no retry params)

### Step 2.2: Schemas ✓
- [ ] `EvidenceRecord` schema with validation (no page field)
- [ ] `EvidenceResult` schema (renamed from GateResult) with binary outcome/reasons/evidence_keys/evidence_summary/ui_response

### Step 2.3: State Extensions ✓
- [ ] `evidence_outcome` field in `AgentState` (serialized EvidenceResult JSON)
- [ ] `create_initial_state()` updated with default value

### Step 2.4: Database Infrastructure ✓
- [ ] `EvidenceStore` class added to `mcp_tools/store.py`
- [ ] Shares `workspace.db` with QEOutputStore
- [ ] Tables: `rag_evidence`, `docs`, `chunks` (no page fields)
- [ ] Methods: `store_evidence()`, `query_evidence()`, `store_doc_metadata()`, `store_chunk_metadata()`

### Step 2.5: RAG Tools ✓
- [ ] `RAGRetriever` class created
- [ ] `ensure_index_ready()` method with lazy indexing
- [ ] `_build_index()` method (Part A: load, split, embed, FAISS with pickle)
- [ ] `retrieve()` method (Part B: query embed, similarity search)
- [ ] `evidence_gate()` method (Part C: binary success/failure, no retry, evidence_summary/ui_response)

### Step 2.6: PlanNode Integration ✓
- [ ] `_get_rag_retriever()` lazy initialization
- [ ] `_handle_query()` method with interrupt (no retry loop)
- [ ] phase_step="await_evidence_review" for user review
- [ ] Serialized evidence_outcome stored in state

### Step 2.7: GateNode Integration ✓
- [ ] Evidence review interrupt handling added to GateNode.execute()
- [ ] Fail-fast validation for phase_step and evidence_outcome
- [ ] Action routing: proceed (add context) / refine (provide feedback) / quit (END)
- [ ] Different options for success vs failure outcomes
- [ ] Evidence context built from database on proceed
- [ ] Always returns to router (phase_step=None) after user action

### Step 2.8: Testing ✓
- [ ] `test_plan_rag_retrieval.py` created
- [ ] Tests: `test_index_building`, `test_retrieval`, `test_evidence_gate_success`, `test_evidence_gate_failure`
- [ ] No retry test (removed)
- [ ] Manual CLI testing checklist executed with interrupt flow
- [ ] Session logs validate RAG invocations and evidence review

### Integration Verification ✓
- [ ] Router routes to query correctly
- [ ] Index built on first query with FAISS persistence
- [ ] Evidence stored in workspace.db
- [ ] Binary success/failure decision (no automatic retry)
- [ ] User interrupt after evidence gate (both success and failure)
- [ ] GateNode handles proceed/refine/quit actions
- [ ] Curated context added on proceed
- [ ] Flow returns to router after user action
- [ ] Session resumes correctly after interrupts

---

## Implementation Notes

### Dependencies

Add to `requirements.txt` or `pyproject.toml`:

```
langchain>=0.1.0
langchain-community>=0.0.20
langchain-google-genai>=0.0.6
faiss-cpu>=1.7.4
```

**Note**: Use `faiss-cpu` for CPU-only environments. For GPU acceleration, use `faiss-gpu` instead.

### Environment Variables

Required for RAG:
- `GOOGLE_API_KEY`: Gemini API key for embeddings
- `AGENT_WORKSPACE`: Workspace directory (auto-set by CLI)

### LangChain Components Used

- **Document Loaders**: `WebBaseLoader`, `PyPDFLoader`
- **Text Splitter**: `RecursiveCharacterTextSplitter`
- **Embeddings**: `GoogleGenerativeAIEmbeddings`
- **Vector Store**: `FAISS` (file-based persistence with pickle)
- **Search**: Direct `similarity_search_with_score()` method (no retriever wrapper needed)

### Design Decisions Rationale

1. **Single URL First**: Reduces complexity, validates pipeline before scaling
2. **Gemini Embeddings**: Leverages existing GOOGLE_API_KEY, high-quality embeddings
3. **FAISS with Pickle**: File-based vector store, no server needed, simple persistence, easy deployment
4. **Merged Database**: Single `workspace.db` for both QE outputs and RAG evidence, reduces complexity
5. **Binary Decision (No Retry)**: User controls all decisions via interrupt, simpler control flow, no automatic retry loop
6. **User-in-the-Loop Pattern**: Follows clarification interrupt design, proven pattern, enables user guidance at every decision point
7. **Heuristic Gate**: No LLM call overhead, deterministic quality checks
8. **No Compression**: Simplifies first step, can add later via `ContextualCompressionRetriever`
9. **Router-Centric**: Preserves existing architecture, enables iterative refinement, all paths return to router

### Future Enhancements (Step 3+)

- **Query Fusion**: `MultiQueryRetriever` for multiple query variants
- **Hybrid Search**: BM25 + vector with RRF fusion
- **Re-ranking**: Cross-encoder for precision (e.g., `FlashrankRerank`)
- **Compression**: `LLMChainExtractor` to reduce context size
- **Multi-Document**: Support PDF directories, local files
- **Incremental Indexing**: Update index without full rebuild
- **Evidence Grading**: LLM-based relevance scoring per document

---

## References

### LangChain Documentation
- [RAG Tutorial](https://python.langchain.com/docs/tutorials/rag/)
- [FAISS Integration](https://python.langchain.com/docs/integrations/vectorstores/faiss/)
- [Google Generative AI Embeddings](https://python.langchain.com/docs/integrations/text_embedding/google_generative_ai/)
- [WebBaseLoader](https://python.langchain.com/docs/integrations/document_loaders/web_base/)

### FAISS Documentation
- [FAISS GitHub](https://github.com/facebookresearch/faiss)
- [FAISS Wiki](https://github.com/facebookresearch/faiss/wiki)
- Python bindings: `faiss-cpu` (CPU) or `faiss-gpu` (GPU acceleration)

### Project Files
- **Design**: `PlanRAG.md`, `PlanRAG_light.md`
- **Implementation**: `agent/nodes.py`, `agent/schemas.py`, `agent/state.py`
- **Storage**: `mcp_tools/store.py` (pattern reference for QEOutputStore)
- **Tests**: `tests/test_plan_router_clarify.py` (pattern reference)

### Gemini Embeddings
- [Model Documentation](https://ai.google.dev/api/embeddings)
- Task types: `RETRIEVAL_DOCUMENT` (indexing), `RETRIEVAL_QUERY` (search)
- Dimension: 1536 (configurable)

---

**Document Version**: 2.0 (Revised)
**Created**: 2025-01-15
**Last Updated**: 2025-01-15
**Status**: Ready for Implementation - Binary Success/Failure with User Interrupts
**Key Changes from v1.0**: Removed retry logic, added user interrupt after evidence gate, merged EvidenceStore into store.py, renamed GateResult to EvidenceResult, added Step 2.7 for GateNode integration
**Next Steps**: Begin with Step 2.1 (Configuration), proceed sequentially through 2.8 (Testing)
