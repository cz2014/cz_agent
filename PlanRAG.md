# RAG-Enhanced PlanNode Implementation Plan v3
**Comprehensive Design Document for Agentic RAG Integration**

---

## Executive Summary

This document details the implementation of an **Agentic RAG (Retrieval-Augmented Generation)** system for the PlanNode phase of our Quantum ESPRESSO workflow agent. The enhancement transforms PlanNode from a simple plan generator into an intelligent routing system with three paths:

1. **Plan** - Direct plan generation when user input is clear
2. **Clarify** - Ask targeted questions when input is ambiguous
3. **Query** - Retrieve domain knowledge from reference materials (RAG pipeline)

**Critical Design Principle**: The router is always the central decision point. After clarification or RAG retrieval, we ALWAYS route again rather than proceeding directly to plan generation. This enables iterative refinement, graceful fallback, and clean state management.

**Status**: Steps 0-1 completed (infrastructure + router + clarify). Step 2+ (RAG retrieval) remains as future work.

---

## Current Implementation Status

**Step 0 (Test Cleanup)** and **Step 1 (Router + Clarify)** are complete. The system now supports:
- Intelligent routing of user requests (plan/clarify/query decisions)
- Structured clarification flow with interrupt-based Q&A
- Router-centric control flow where all paths loop back to router
- Database awareness context to prevent invalid data_keys usage

---

## Architecture Overview

### Enhanced PlanNode Flow

```mermaid
flowchart LR
  %% --- Nodes & edges ---
  A[/User Input/]:::io --"LLM Call"--> B{Router: Plan/Clarify/Query }:::cond
  B --"Plan"--> B2(Tool: Generate Plan):::tool --"LLM call"--> C[\Plan\]:::io
  B --"Clarify"--> D[\Ask user to clarify the question\]:::io
  B --"Query"--> E(Tool: RAG retrieval):::tool
  E --"LLM Call"--> F{Evidence Gate}:::cond
  F --"Failure"--> G[\No enough references, ask the user to specify\]:::io
  F --"Success"--> H[\Got references, show it to the user\]:::io

  %% --- Styling (optional) ---
  classDef io fill:#FFE8C6,stroke:#E07B00,stroke-width:1.5px,color:#1A1200;
  classDef cond fill:#FFD8E1,stroke:#E2546F,stroke-width:1.5px,color:#2B0B12;
  classDef node fill:#D9ECFF,stroke:#4A90E2,stroke-width:1.5px,color:#051427;
  classDef tool fill:#E6F7F0,stroke:#1E8E5A,stroke-width:1.5px,color:#05261A;
  classDef data fill:#F1F0FF,stroke:#6F63FF,stroke-width:1.5px,color:#100D33;
```

**Key Insight**: Clarification (D) and RAG success (F) both loop back to Router (B), not directly to Plan generation (B2). The router re-evaluates context at each iteration.

### State Schema Extensions

New fields added to AgentState:
- `last_router`: Serialized RouterResult for debugging
- `retrieval_attempts`: Counter for RAG retry loop (Step 2+)
- `max_retrievals`: Maximum retrieval attempts before fallback
- `last_gate`: Serialized GateResult (Step 2+, placeholder)

### Pydantic Schemas

**RouterResult** - LLM routing decision with three outcomes:
- `decision`: Literal["plan", "clarify", "query"]
- `reasons`: List[str] (1-3 justifications)
- `queries`: List[str] (populated for query decision)

**ClarifyResult** - Structured clarification questions:
- `questions`: List[str] (2-5 specific questions)
- `context`: str (1-2 sentences explaining what's unclear)

---

## Completed Work Summary

### Step 1: Router and Clarify Implementation ✓

**Implemented Components**:

1. **Schemas** (`agent/schemas.py`):
   - RouterResult with validation
   - ClarifyResult with min/max question constraints

2. **State Extensions** (`agent/state.py`):
   - New RAG-related fields
   - Updated `create_initial_state()` with defaults

3. **PlanNode Refactor** (`agent/nodes.py`):
   - `execute()`: Router-first flow with three decision branches
   - `_route_request()`: LLM call for plan/clarify/query decision
   - `_handle_clarify()`: Question generation and interrupt preparation
   - `_generate_plan_with_context()`: Extracted from original execute()
   - `_format_clarify_questions()`: UI formatting helper

4. **GateNode Extensions** (`agent/nodes.py`):
   - `execute()`: Added `await_clarification` interrupt handling
   - `_get_options()`: Clarification-specific options
   - `_route()`: Clarification action routing (proceed/refine/quit)

5. **Configuration** (`profiles/llm_config.yaml`):
   - `routing_prompt`: Decision rules and examples
   - `clarify_prompt`: Question generation guidelines

6. **Tests** (`tests/test_plan_router_clarify.py`):
   - Test 1: Clear input → direct plan
   - Test 2: Ambiguous input → clarify → answer → plan
   - Test 3: Skip clarification → plan with assumptions

**Key Features**:
- Router called multiple times per session (initial + post-clarification + post-RAG)
- No direct paths to plan generation (enforces router evaluation)
- Clarification uses phase_step="await_clarification" for interrupt
- After interrupt, phase_step returns to None and router re-evaluates
- Database awareness: PREPARE/POSTRUN receive available calc_ids via system message

---

## Step 2: RAG Retrieval Pipeline (Future Work)

This step implements the "query" routing decision with full document retrieval and evidence evaluation.

### 2.1 Configuration Schema

**RAGProfile** configuration in `llm_config.yaml`:
- `reference_dir`: Local directory with reference documents
- `reference_urls`: URLs to crawl for additional content
- `chunk_size`/`chunk_overlap`: Text splitting parameters
- `top_k`/`compress_k`: Retrieval and compression limits
- `vectorstore`: Backend choice (faiss/chroma/pgvector)
- `max_retrievals`: Maximum retry attempts
- Quality thresholds (min_relevance_score, min_documents)

### 2.2 Document Indexing

**PlanNode._build_index()** method:
- Use LangChain DirectoryLoader for local files
- Use WebBaseLoader for URLs
- RecursiveCharacterTextSplitter for chunking
- HuggingFaceEmbeddings for vectors
- FAISS/Chroma/pgvector for storage
- Return retriever with compression support

### 2.3 Retrieval Method

**PlanNode._retrieve_documents()** method:
- Lazy-load retriever on first query
- Convert Document objects to EvidenceRecord format
- Return list with source_uri, raw_text, relevance_score
- Metadata tracking for provenance

### 2.4 Evidence Gate

**Components**:
- **_grade_evidence()**: LLM-based relevance grading per document
- **_compress_context()**: Summarize top documents with citations
- **_evidence_gate()**: Decision logic (success/retry/failure)
  - Success: Sufficient quality evidence → add curated context → route again
  - Retry: Insufficient evidence + retries remaining → rewrite query → retrieve again
  - Failure: Exhausted retries → notify user → route again

**GateResult Schema**:
- `outcome`: Literal["success", "retry", "failure"]
- `curated_context`: Compressed summary with citations (success only)
- `accepted`: List[EvidenceRecord] of graded documents
- `retry_query`: Rewritten query string (retry only)
- `reasons`: Justifications for outcome

### 2.5 Evidence Storage

**Database Schema** (`mcp_tools/evidence_store.py`):
- `evidence_keys`: Primary metadata (source_uri, doc_hash, retrieval_query, timestamp)
- `evidence_summaries`: LLM-generated summaries and entity extraction
- `evidence_raw`: Full text storage with optional compression

**EvidenceStore Class**:
- Follows QEOutputStore pattern
- Location: `{workspace}/.store/evidence.db`
- Methods: `save_evidence()`, `query_evidence()`
- Enables audit trail and reusability

### 2.6 Integration Points

**PlanNode.execute() update**:
- Replace "query fallback to plan" with `_handle_query()` call
- Query handler manages retrieval loop with attempts counter
- After gate outcome, route again (not directly to plan)

**State updates during RAG loop**:
- Increment `retrieval_attempts`
- Store `last_gate` for debugging
- Add curated_context to local_messages on success
- Clear attempts counter on success or final failure

---

## Testing Strategy

### Integration Tests (Completed)
`tests/test_plan_router_clarify.py` validates:
- Clear input routing (direct to plan)
- Ambiguous input routing (clarification flow)
- Clarification skip behavior (assumptions)

Uses real LLM (Gemini) and SQLite persistence.

### Future Tests (Step 2)
`tests/test_plan_rag_retrieval.py` will validate:
- Query routing with reference documents
- Evidence grading and compression
- Retry logic with query rewriting
- Storage and retrieval history

Requires reference document setup (QE docs download).

### Manual Testing Checklist
- CLI routing for clear/ambiguous/query inputs
- Clarification Q&A workflow
- Session log captures routing decisions
- Database stores evidence with provenance

---

## Success Criteria

### Step 1 ✓
- RouterResult and ClarifyResult schemas with validation
- State fields (last_router, retrieval_attempts, max_retrievals)
- PlanNode routing methods (_route_request, _handle_clarify, _generate_plan_with_context)
- GateNode clarification interrupt handling
- Configuration prompts (routing_prompt, clarify_prompt)
- Test suite (test_plan_router_clarify.py) passes
- CLI demonstrates routing and clarification flows

### Step 2 (Future)
- [ ] RAGProfile configuration in llm_config.yaml
- [ ] Document indexing pipeline (_build_index)
- [ ] Retrieval method with embedding search (_retrieve_documents)
- [ ] Evidence gate with grading and compression (_grade_evidence, _compress_context, _evidence_gate)
- [ ] EvidenceRecord and GateResult schemas
- [ ] Evidence database schema (evidence_keys, evidence_summaries, evidence_raw)
- [ ] EvidenceStore class with save/query methods
- [ ] Query rewriting for retries
- [ ] Integration tests with real reference documents
- [ ] CLI demonstrates RAG retrieval with citations

---

## References

### LangChain Documentation
- [RAG Tutorial](https://python.langchain.com/docs/tutorials/rag/)
- [Contextual Compression Retriever](https://python.langchain.com/docs/how_to/contextual_compression/)
- [MultiQueryRetriever](https://python.langchain.com/docs/how_to/MultiQueryRetriever/)

### LangGraph Patterns
- [Interrupt and Resume](https://langchain-ai.github.io/langgraph/how-tos/human_in_the_loop/wait-user-input/)
- [State Reducers](https://langchain-ai.github.io/langgraph/concepts/low_level/#reducers)
- [Conditional Edges](https://langchain-ai.github.io/langgraph/concepts/low_level/#conditional-edges)

### Project Files
- **agent/nodes.py**: PlanNode routing implementation, GateNode clarification handling
- **agent/schemas.py**: RouterResult, ClarifyResult schemas
- **agent/state.py**: AgentState extensions
- **tests/test_plan_router_clarify.py**: Router and clarify integration tests

---

**Document Version**: 3.0
**Last Updated**: 2025-01-XX
**Status**: Steps 0-1 Complete | Step 2 RAG Pipeline - Future Work
**Next Steps**: Implement RAG retrieval infrastructure (Step 2.1-2.6)
