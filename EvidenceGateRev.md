# Evidence Gate Revision Plan

## Overview

Replace extractive summarization with single LLM call generating both per-chunk summaries and collective synthesis. Store with run_id grouping. Add collective summary to pending_local_msgs for agent context.

## Key Design Decisions

1. **Single LLM call** - Generate per-chunk AND collective summaries together (efficient, maintains consistency)
2. **Pass LLM from caller** - Reuse existing PlanNode's `self.model` instead of initializing new LLM
3. **Collective summary in context** - Add as HumanMessage to pending_local_msgs for agent awareness
4. **Minimal config** - Only add summarization prompt to system_prompts (no separate config block)
5. **Fail-fast** - No extractive fallback; let LLM errors surface clearly

## Changes Required

### 1. Database Schema (mcp_tools/store.py)

**Extend rag_evidence table:**
- Add column: `run_id TEXT` - Groups all chunks from one retrieve�gate cycle
- Add column: `summary_text TEXT` - LLM-generated per-chunk one-line summary

**Create new table: rag_collective_summary**
```sql
CREATE TABLE IF NOT EXISTS rag_collective_summary (
    run_id TEXT PRIMARY KEY,
    query TEXT NOT NULL,
    summary_text TEXT NOT NULL,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
)
```

**Add index:**
```sql
CREATE INDEX IF NOT EXISTS idx_evidence_run ON rag_evidence(run_id)
```

**Migration logic in _init_database():**
- Check if rag_evidence exists and columns missing
- Use ALTER TABLE to add run_id and summary_text if needed
- Idempotent: safe to re-run

**New methods in EvidenceStore:**

- `store_collective_summary(run_id: str, query: str, summary_text: str) -> None`
  - Insert single row into rag_collective_summary

- `get_evidence_by_run(run_id: str) -> List[Dict]`
  - Fetch all chunks for a run_id (for tool selection later)
  - Query: `SELECT raw_text, summary_text, source, doc_id, chunk_index FROM rag_evidence WHERE run_id = ? ORDER BY created_at DESC`

- `get_collective_summary(run_id: str) -> Optional[str]`
  - Fetch collective summary for a run_id
  - Query: `SELECT summary_text FROM rag_collective_summary WHERE run_id = ?`

**Update store_evidence() signature:**
- Add parameters: `run_id: str`, `summary_text: str`
- Update INSERT to include these fields

### 2. LLM Configuration (profiles/llm_config.yaml)

**Add to system_prompts section:**

```yaml
system_prompts:
  # ... existing prompts ...

  evidence_summarization_prompt: |
    You are a technical documentation summarizer for RAG retrieval results.

    Given a user query and retrieved documentation chunks, generate:

    1. PER-CHUNK SUMMARIES (one line each, d120 chars):
       - Capture key technical content of each chunk
       - Focus on concepts, parameters, or procedures mentioned
       - Maintain order matching input chunks

    2. COLLECTIVE SUMMARY (2-3 sentences):
       - Synthesize main themes across all chunks
       - Highlight how chunks relate to user query
       - Identify key technical concepts or patterns

    Guidelines:
    - Be concise and technical
    - Preserve important terminology (parameter names, commands, concepts)
    - Focus on actionable information relevant to query
    - Avoid generic phrases like "this section discusses"
```

### 3. Structured Schema (agent/schemas.py or mcp_tools/rag.py)

**Add new Pydantic model:**

```python
class EvidenceSummaries(BaseModel):
    """LLM-generated summaries for RAG evidence."""

    per_chunk_summaries: List[str] = Field(
        description="One-line summary for each chunk (d120 chars), in order"
    )

    collective_summary: str = Field(
        description="2-3 sentence synthesis across all chunks"
    )
```

**Location decision:**
- If only used in rag.py: define in mcp_tools/rag.py
- If needed elsewhere: define in agent/schemas.py

### 4. Evidence Gate Signature Update (mcp_tools/rag.py)

**Current signature:**
```python
def evidence_gate(self, retrieval_result: Dict) -> Dict[str, Any]:
```

**New signature:**
```python
def evidence_gate(self, retrieval_result: Dict, llm) -> Dict[str, Any]:
```

**Parameters:**
- `retrieval_result`: Output from retrieve() function
- `llm`: LLM instance from caller (PlanNode's self.model)

### 5. Evidence Gate Flow (mcp_tools/rag.py)

**Updated implementation flow:**

**A. Quality gate (unchanged)**
- Binary decision: success or failure based on metrics
- Return early on failure (no summarization needed)

**B. On success - Generate run_id**
```python
run_id = str(uuid.uuid4())
```

**C. Single LLM call for summarization**
- Input context:
  - User query
  - All chunk texts (up to max_evidence limit, already filtered)
  - Chunk metadata (source, doc_id)

- LLM invocation:
  - Use passed `llm` parameter (not new instance)
  - Use structured output with EvidenceSummaries schema
  - Prompt from config: `system_prompts.evidence_summarization_prompt`

- Output: EvidenceSummaries object with per_chunk_summaries and collective_summary

**D. Validation**
- Check len(per_chunk_summaries) == len(results)
- If mismatch: raise ValueError with clear message (fail-fast)

**E. Store evidence records**
- For each chunk + corresponding summary:
  ```python
  evidence_record = {
      'key_id': str(uuid.uuid4()),
      'run_id': run_id,  # NEW
      'query': query,
      'doc_id': doc.metadata.get('doc_id', f'doc_{i}'),
      'source': doc.metadata.get('source', 'unknown'),
      'chunk_index': i,
      'score': doc.metadata.get('score', 0.0),
      'summary_text': per_chunk_summaries[i],  # NEW - LLM generated
      'raw_text': doc.page_content
  }
  self.evidence_store.store_evidence(evidence_record)
  ```

**F. Store collective summary**
```python
self.evidence_store.store_collective_summary(
    run_id=run_id,
    query=query,
    summary_text=collective_summary
)
```

**G. Add collective summary to pending_local_msgs**
- Create HumanMessage with collective summary
- Append to pending_local_msgs for agent context
- Format: Clear indication this is RAG evidence context

**H. Update return dict**
```python
return {
    "outcome": "success",
    "evidence_keys": evidence_keys,
    "evidence_summary": collective_summary,  # Use LLM synthesis, not manual concat
    "response": f"Retrieved {len(top_results)} relevant documents from documentation.",
    "run_id": run_id  # Optional: for potential future use
}
```

### 6. Caller Updates (agent/nodes.py - PlanNode)

**Current call (approximate):**
```python
gate_result = rag_retriever.evidence_gate(retrieval_result)
```

**Updated call:**
```python
gate_result = rag_retriever.evidence_gate(retrieval_result, llm=self.model)
```

**Context:**
- PlanNode already has `self.model` (LLM instance)
- Evidence gate will automatically update pending_local_msgs with collective summary
- No additional work needed in PlanNode to add summary to messages

### 7. Error Handling Strategy

**Follow fail-fast principles:**

**LLM summarization failures:**
- Let exceptions propagate naturally
- No try-except wrapper around LLM call
- Clear error message includes: query, chunk count, model used

**Validation failures:**
- Summary count mismatch: `raise ValueError(f"Expected {len(chunks)} summaries, got {len(summaries)}")`
- Empty collective summary: `raise ValueError("Collective summary cannot be empty")`

**Token limit considerations:**
- If context exceeds reasonable limit (e.g., 10k tokens), truncate chunks with warning
- Log: `logger.warning(f"[RAG] Truncating from {len(chunks)} to {limit} chunks for summarization")`

**Configuration errors:**
- Missing prompt: Raise KeyError at function entry via `_get_config()`
- Invalid LLM parameter: Let TypeError propagate naturally

### 8. Testing Considerations

**Unit tests needed:**
- Schema migration: Verify columns added without data loss
- LLM summarization: Mock LLM call, verify structured output parsing
- Evidence storage: Verify run_id grouping and retrieval
- Validation: Verify count mismatch raises error

**Integration tests needed:**
- End-to-end: Query � retrieve � summarize � store � fetch
- Collective summary in messages: Verify pending_local_msgs updated correctly
- Multiple runs: Verify run_id uniqueness and isolation

**Edge cases:**
- Single chunk: Should still generate collective summary
- Empty results: Already handled by early return in quality gate
- Very long chunks: Token limit handling

### 9. New Test Function: test_5_llm_summarization (tests/test_plan_rag_retrieval.py)

**Purpose:**
Verify that LLM-generated summaries (both per-chunk and collective) are correctly created, stored, and retrievable after evidence_gate revision.

**Test function structure:**

```python
def test_5_llm_summarization(temp_workspace, rag_config):
    """Test LLM-generated summaries in evidence gate (reuses existing FAISS index)."""
    if not os.environ.get('EMBEDDING_API_KEY'):
        pytest.skip("EMBEDDING_API_KEY not set")

    # Test implementation details...
```

**Test flow:**

1. **Setup**:
   - Initialize RAGRetriever with config
   - Ensure FAISS index ready (reuses existing)
   - Initialize LLM instance matching agent's provider (from llm_config.yaml)

2. **Retrieval**:
   - Use ACCURATE_QUERY for reliable results
   - Call `retriever.retrieve(query, k=8)`
   - Verify retrieval succeeded

3. **Evidence gate with LLM**:
   - Call `retriever.evidence_gate(retrieval_result.data, llm=llm_instance)`
   - Verify outcome is "success"
   - Extract run_id from result

4. **Verify per-chunk summaries**:
   - Query database: `retriever.evidence_store.get_evidence_by_run(run_id)`
   - Verify each record has non-empty `summary_text` field
   - Count should match number of retrieved chunks
   - Verify all summaries are different (not duplicates)

5. **Verify collective summary**:
   - Query database: `retriever.evidence_store.get_collective_summary(run_id)`
   - Verify collective summary exists and is non-empty
   - Verify length is reasonable (2-3 sentences, roughly 100-300 chars)

6. **Generate comprehensive report**:
   - Include query text
   - Include run_id for traceability
   - Include all per-chunk summaries with corresponding:
     - Chunk index
     - Source
     - Score
     - First 100 chars of raw_text (for reference)
   - Include collective summary
   - Include metrics (count, uniqueness check)

**Report format in extra_data:**

```python
extra_data = {
    "query": query,
    "run_id": run_id,
    "chunk_count": len(per_chunk_evidence),
    "per_chunk_summaries": [
        {
            "index": record['chunk_index'],
            "summary": record['summary_text'],
            "source": record['source'],
            "score": record['score'],
            "raw_text_preview": record['raw_text'][:100] + "..."
        }
        for record in per_chunk_evidence
    ],
    "collective_summary": collective_summary,
    "collective_summary_length": len(collective_summary),
    "summaries_unique": len(set(s['summary'] for s in per_chunk_summaries))
}
```

**Assertions:**

```python
# Outcome
assert evidence_result['outcome'] == 'success'

# Per-chunk summaries
assert len(per_chunk_evidence) > 0
assert all(record['summary_text'] for record in per_chunk_evidence)
assert all(len(record['summary_text']) <= 150 for record in per_chunk_evidence)

# Collective summary
assert collective_summary is not None
assert len(collective_summary) > 0
assert 50 <= len(collective_summary) <= 500  # Reasonable length

# Uniqueness
summary_texts = [r['summary_text'] for r in per_chunk_evidence]
assert len(set(summary_texts)) == len(summary_texts)  # All unique
```

**Why this test is important:**

1. **Validation**: Confirms LLM integration works end-to-end
2. **Database verification**: Ensures summaries are correctly stored with run_id
3. **Quality check**: Verifies summaries are unique and reasonable length
4. **Report generation**: Provides human-readable output for manual review
5. **Regression prevention**: Catches issues if summarization breaks later

**Test dependencies:**
- Requires EMBEDDING_API_KEY (for retrieval)
- Requires LLM API key (from llm_config.yaml default_provider)
- Requires evidence_summarization_prompt in config
- Reuses FAISS index from test_1_index_building

## Implementation Order

1. **Database schema** (store.py):
   - Add migration logic
   - Extend rag_evidence table
   - Create rag_collective_summary table
   - Add new methods

2. **Configuration** (llm_config.yaml):
   - Add evidence_summarization_prompt

3. **Structured schema**:
   - Add EvidenceSummaries model (decide location)

4. **Evidence gate revision** (rag.py):
   - Update signature
   - Implement new flow with LLM call
   - Update storage calls
   - Add collective summary to pending_local_msgs

5. **Caller update** (nodes.py):
   - Pass llm parameter to evidence_gate

6. **Testing** (test_plan_rag_retrieval.py):
   - Add test_5_llm_summarization function
   - Initialize LLM instance in test
   - Call evidence_gate with llm parameter
   - Verify per-chunk and collective summaries
   - Generate comprehensive report with all summaries
   - Run all tests to verify end-to-end integration

## Benefits of This Approach

1. **Efficiency**: Single LLM call instead of batched + synthesis
2. **Consistency**: Per-chunk and collective summaries use same context
3. **Simplicity**: Reuse existing LLM, no provider initialization logic
4. **Context-aware**: Collective summary immediately available to agent
5. **Fail-fast**: Clear errors guide debugging and configuration
6. **Token-efficient**: All summaries generated in one API call
7. **Maintainability**: Minimal config, follows existing patterns
