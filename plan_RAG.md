```mermaid
flowchart LR
  %% --- Nodes & edges ---
  A[/User Input/]:::io --"LLM Call"--> B{Router: Plan/Clarify/Query }:::cond
  B --"Plan"--> B2(Tool: Generate Plan):::tool --"LLM call"--> C[\Plan\]:::io
  B --"Clarify"--> D[\Ask user to clarify the question\]:::io
  B --"Query"--> E(Tool: RAG retrieval):::tool
  E --"LLM Call"--> F{Evidence Gate}:::cond
  F --"Retry"--> E
  F --"Success"--> B
  F --"Faiure/Fallback"--> G[\No enough references, ask the user to specify\]:::io

  %% --- Styling (optional) ---
  classDef io fill:#FFE8C6,stroke:#E07B00,stroke-width:1.5px,color:#1A1200;
  classDef cond fill:#FFD8E1,stroke:#E2546F,stroke-width:1.5px,color:#2B0B12;
  classDef node fill:#D9ECFF,stroke:#4A90E2,stroke-width:1.5px,color:#051427;
  classDef tool fill:#E6F7F0,stroke:#1E8E5A,stroke-width:1.5px,color:#05261A;
  classDef data fill:#F1F0FF,stroke:#6F63FF,stroke-width:1.5px,color:#100D33;
```

Below is a **self‑contained**, implementation‑ready design for your Plan‑Node workflow and Agentic RAG.

---

## 0) Minimal shared data types (Pydantic)

```python
from __future__ import annotations
from typing import List, Dict, Optional, Literal
from pydantic import BaseModel, Field, HttpUrl, conint
from datetime import datetime
from uuid import UUID, uuid4

RouterDecision = Literal["plan", "clarify", "query"]
GateOutcome    = Literal["success", "retry", "failure"]

class RAGProfile(BaseModel):
    reference_dir: str
    reference_urls: List[HttpUrl] = []
    prefer_user_sources: bool = True
    chunk_size: int = 1000
    chunk_overlap: int = 150
    top_k: int = 8
    compress_k: int = 6
    allowed_domains: List[str] = []
    recency_days: Optional[int] = None
    vectorstore: Literal["pgvector", "faiss", "chroma"] = "pgvector"

class AgentProfile(BaseModel):
    rag: RAGProfile
    yaml_path: str

class EvidenceKey(BaseModel):
    evidence_id: UUID = Field(default_factory=uuid4)
    source_uri: str
    source_type: Literal["local","web","user"]
    doc_hash: str
    chunk_id: str
    content_sha256: str
    retrieved_at: datetime
    retrieval_query: str
    retriever_score: float = 0.0

class EvidenceSummary(BaseModel):
    evidence_id: UUID
    summary: str
    salient_entities: List[str] = []
    key_facts: List[str] = []
    suggested_citations: List[str] = []
    token_estimate: int = 0
    quality_grade: float = 0.0
    relevance_grade: float = 0.0

class EvidenceRecord(BaseModel):
    key: EvidenceKey
    raw_text: str
    compressed_text: Optional[str] = None
    metadata: Dict[str, str | int | float | bool] = {}
    is_relevant: bool = False
    reasons: List[str] = []

class RetrievalRequest(BaseModel):
    query: str
    top_k: int
    use_compression: bool = True

class RetrievalResult(BaseModel):
    docs: List[EvidenceRecord] = []
    query_used: str
    elapsed_ms: int

class RouterResult(BaseModel):
    decision: RouterDecision
    reasons: List[str] = []
    queries: List[str] = []

class GateResult(BaseModel):
    outcome: GateOutcome
    curated_context: Optional[str] = None
    accepted: List[EvidenceRecord] = []
    citations: List[str] = []
    retry_query: Optional[str] = None
    reasons: List[str] = []

# Plan models match your PlanNode
class Task(BaseModel): id: str; description: str
class Material(BaseModel): name: str
class Plan(BaseModel):
    topology: BaseModel
    tasks: List[Task] = []
    materials: List[Material] = []

class PlanAnalysis(BaseModel):
    plan: Plan
    analysis: str
    questions: List[str] = []
    confidence: float

class AgentState(BaseModel):
    global_messages: List[Dict] = []
    local_messages: List[Dict] = []
    workspace: str
    profile: AgentProfile
    plan: Optional[Dict] = None
    ui_response: Optional[str] = None
    pending_assistant_msg: Optional[Dict] = None
    retrieval_attempts: conint(ge=0) = 0
    max_retrievals: conint(ge=1) = 3
    last_router: Optional[RouterResult] = None
    last_gate: Optional[GateResult] = None
```

> **Note** 
> Above definitions of pydantic class is just a prototype. 
>
> It is not exact definition!!!
> 
> Please incorporate this definition into our code, use above definitiosn to complete our code.

---

## 1) Nodes and helpers — **function contracts + LLM usage**

For each function: **LLM?** Yes/No; and whether it calls **`_invoke_structured_llm`**.

### 1.1 `route(state) -> RouterResult`

* **Purpose:** Decide **plan/clarify/query**; if **query**, propose 1–3 normalized queries.
* **LLM:** **YES** (preferred). Calls `_invoke_structured_llm` with a small schema; has a deterministic rule fallback.
* **Signature:**

```python
def route(state: AgentState) -> RouterResult: ...
```

* **Pseudocode:**

```
messages = system + user + short rubric with examples
result = _invoke_structured_llm(schema=RouterResult, messages)
if LLM unavailable:
    if user input lacks required fields -> clarify
    elif task depends on external facts -> query
    else -> plan
return result
```

### 1.2 `clarify(state) -> Dict`

* **Purpose:** Produce 2–5 high‑signal clarifying Qs and a user‑facing message.
* **LLM:** **YES.** Uses `_invoke_structured_llm` to *generate the questions here* (Router does not generate them).
* **Signature:**

```python
def clarify(state: AgentState) -> Dict: ...
```

* **Pseudocode:**

```
prompt = "Given the user goal and current context, ask 2–5 concise questions..."
qs = _invoke_structured_llm(schema=List[str], messages=prompt+context)
ui = format_markdown_questions(qs)
return {"ui_response": ui, "pending_assistant_msg": {"role":"assistant","content":ui}}
```

### 1.3 `build_or_attach_index(profile) -> AnyRetriever`

* **Purpose:** Load local `reference_dir` and `reference_urls`; split, embed, and return a retriever (optionally wrapped for compression).
* **LLM:** **NO** (indexing and base retrieval).
  *Note:* If you later wrap with `ContextualCompressionRetriever`, the *compressor* uses an LLM, but this function itself doesn’t call `_invoke_structured_llm`.
* **Signature:**

```python
def build_or_attach_index(profile: RAGProfile): ...
```

* **Pseudocode:**

```
local_docs = DirectoryLoader(profile.reference_dir).load()
web_docs = WebBaseLoader(profile.reference_urls).load()
docs = split(local_docs + web_docs, chunk_size, chunk_overlap)
vs = ensure_vectorstore(profile.vectorstore); vs.add_documents(docs)
base = vs.as_retriever(search_kwargs={"k": profile.top_k})
return base
```

### 1.4 `retrieve(state, req) -> RetrievalResult`

* **Purpose:** Retrieve (and optionally compress) candidate chunks with provenance.
* **LLM:** **INDIRECT / OPTIONAL.** If `use_compression=True`, we wrap the base retriever in a **ContextualCompressionRetriever** which calls an LLM internally. This function itself does **not** call `_invoke_structured_llm`.
* **Signature:**

```python
def retrieve(state: AgentState, req: RetrievalRequest) -> RetrievalResult: ...
```

* **Pseudocode:**

```
retriever = build_or_attach_index(state.profile.rag)
if req.use_compression:
    retriever = wrap_with_contextual_compression(retriever, k=profile.compress_k)

docs = retriever.get_relevant_documents(req.query)  # attach scores/provenance
records = to_evidence_records(docs, req.query)
return RetrievalResult(docs=records, query_used=req.query, elapsed_ms=...)
```

### 1.5 `evidence_gate(state, retr) -> GateResult`

* **Purpose:** (1) Relevance grading, (2) Rerank/compress to budget, (3) Quality decision → `success/retry/failure`.
* **LLM:** **YES.** Calls `_invoke_structured_llm` twice: **grade** each doc and **summarize/compress** accepted docs into `curated_context`.
* **Signature:**

```python
def evidence_gate(state: AgentState, retr: RetrievalResult) -> GateResult: ...
```

* **Pseudocode:**

```
graded = []
for doc in retr.docs:
    grade = _invoke_structured_llm(schema={"is_relevant": bool, "rel_score": float, "reasons": [str]},
                                   messages=[system rubric, query, doc.raw_text])
    if passes_hard_filters(doc, profile): graded.append((doc, grade))

ranked = sort_by(combined_score = 0.6*rel + 0.3*retriever + 0.1*recency + user_source_bonus)
accepted = take_until_token_budget(ranked)

if not accepted and state.retrieval_attempts < state.max_retrievals:
    retry_q = rewrite_query(retr.query_used, failure_reasons=["no quality evidence"])
    return GateResult(outcome="retry", retry_query=retry_q, reasons=["no acceptable evidence"])

if not accepted:
    return GateResult(outcome="failure", reasons=["exhausted or no acceptable evidence"])

curated_context = _invoke_structured_llm(schema=str, messages=[
    "Summarize facts & constraints for planning; 300-600 tokens, with inline [#] markers",
    accepted_text_blobs
])
cites = [doc.key.source_uri for doc,_ in accepted]
return GateResult(outcome="success", curated_context=curated_context,
                  accepted=[doc for doc,_ in accepted], citations=cites, reasons=["sufficient evidence"])
```

### 1.6 `rewrite_query(prev_query, failure_reasons, traces) -> str`

* **Purpose:** Produce a better query (entity expansion, domain/recency constraints).
* **LLM:** **YES.** Calls `_invoke_structured_llm` to rewrite.
* **Signature:**

```python
def rewrite_query(prev_query: str, failure_reasons: List[str], traces: Dict | None = None) -> str: ...
```

### 1.7 `advance_retrieval_counter(state) -> AgentState`

* **Purpose:** Increment attempts and enforce max.
* **LLM:** **NO.**
* **Signature:**

```python
def advance_retrieval_counter(state: AgentState) -> AgentState: ...
```

* **Pseudocode:**

```
state.retrieval_attempts += 1
return state
```

### 1.8 `consolidate_context(accepted) -> str` (optional micro‑node)

* **Purpose:** If you prefer separating summarization from the Gate, produce the planner‑ready brief.
* **LLM:** **YES.** Calls `_invoke_structured_llm`.

### 1.9 `generate_plan(state) -> Dict` (your `PlanNode.execute` wrapper)

* **Purpose:** Create/refine a plan using (a) user convo + (b) `GateResult.curated_context`.
* **LLM:** **YES.** Calls `_invoke_structured_llm(PlanAnalysis, messages)`.
* **Signature:**

```python
def generate_plan(state: AgentState) -> Dict: ...
```

> **Notes:** This is directly compatible with your `PlanNode.execute()`; the only addition is reading `state.last_gate.curated_context` if present.
>
> You should revise its name, since execute() should be the name of main function of PlanNode (required by LangGraph and our code). So generate_plan should do similar thing as PlanNode.execute but we should name the main control function (see below "control flow" orchestrator) as execute(). 

### 1.10 Persistence helpers (DB)

* **Purpose:** Store keys, summaries, and raw evidence.
* **LLM:** **NO.**
* **Signatures:**

```python
def save_evidence_keys(keys: List[EvidenceKey]) -> None: ...
def save_evidence_blobs(records: List[EvidenceRecord]) -> None: ...
def save_evidence_summaries(sums: List[EvidenceSummary]) -> None: ...
```

---

## 2) RAG usage — profile + loaders (LangGraph / LangChain)

**`profile.yaml` example**

```yaml
rag:
  reference_dir: "./references"
  reference_urls:
    - "https://python.langchain.com/docs/tutorials/rag/"
    - "https://example.com/specA.html"
  prefer_user_sources: true
  chunk_size: 1000
  chunk_overlap: 150
  top_k: 8
  compress_k: 6
  allowed_domains:
    - "python.langchain.com"
    - "example.com"
  recency_days: 365
  vectorstore: "pgvector"
```

**Wiring outline**

* **Local**: `DirectoryLoader` (PDF/Markdown/CSV loaders under the hood) → `RecursiveCharacterTextSplitter`.
* **Web**: `WebBaseLoader(profile.rag.reference_urls).load()`.
* **Index**: pgvector / FAISS / Chroma (choose by `profile.rag.vectorstore`).
* **Retriever**: `vectorstore.as_retriever(k=top_k)`.
* **Optional compression**: `ContextualCompressionRetriever(base_retriever, compressor=LLM)`.

---

## 3) Database persistence — what we save (Evidence Gate / Evidence Lake)

**Always persist three layers:**

1. **Evidence Keys** (index):
   `evidence_id, source_uri, source_type, doc_hash, chunk_id, content_sha256, retrieved_at, retrieval_query, retriever_score`.

2. **Evidence Summary** (skim layer for the LLM later):
   `evidence_id, summary, salient_entities[], key_facts[], suggested_citations[], token_estimate, quality_grade, relevance_grade`.

3. **Raw Evidence**:
   `raw_text, compressed_text (optional), metadata (page, title, author, date, domain)`.

**Best practice choice:**

* Use **your SQL database with pgvector** for the Evidence Lake (auditable, queryable, reusable across runs).
* Use **LangGraph checkpointers** for **graph state** (messages, counters), not for evidence archival.

> This preserves test invariants and gives you explicit control over the Evidence Gate while keeping state persistence simple.

---

## 4) Short **control flow** (orchestrator) — real, compact Python

```python
from typing import Tuple

def run_workflow(state: AgentState) -> AgentState:
    """
    Orchestrates the Mermaid graph:
      A(User) -> B(Router) -> {Plan|Clarify|Query}
      Query -> E(Retrieve) -> F(Evidence Gate) -> {Retry->E | Success->B | Failure->G->B}
    Enforces maximum loop control.
    """
    # --- Step B: Router ---
    router = route(state)  # LLM = YES
    state.last_router = router

    if router.decision == "clarify":
        clar = clarify(state)  # LLM = YES
        state.ui_response = clar["ui_response"]
        state.pending_assistant_msg = clar["pending_assistant_msg"]
        return state  # Waits for user reply in outer loop

    if router.decision == "plan":
        out = generate_plan(state)  # LLM = YES
        # Update state with whatever your PlanNode.execute returns
        state.plan = out.get("plan")
        state.ui_response = out.get("ui_response")
        state.pending_assistant_msg = out.get("pending_assistant_msg")
        return state

    # --- router.decision == "query" ---
    # IMPORTANT: honor maximum loop control
    while state.retrieval_attempts < state.max_retrievals:
        # Choose query (first preferred)
        proposed_q = router.queries[0] if router.queries else extract_query_from_user(state)

        req = RetrievalRequest(query=proposed_q, top_k=state.profile.rag.top_k, use_compression=True)
        retr = retrieve(state, req)  # LLM = indirect (if using compression)
        state = advance_retrieval_counter(state)    # LLM = NO

        gate = evidence_gate(state, retr)           # LLM = YES
        state.last_gate = gate

        if gate.outcome == "success":
            # Attach curated context to messages for the planner
            if gate.curated_context:
                state.global_messages.append(
                    {"role":"system","name":"evidence_context","content":gate.curated_context}
                )
            # Router again (new context may allow direct planning)
            router = route(state)  # LLM = YES
            state.last_router = router
            if router.decision in ("plan","clarify"):
                break
            # else, loop again with possibly refined query proposals
            if router.queries:
                continue

        elif gate.outcome == "retry" and gate.retry_query:
            # Prepare for next retrieval cycle using rewritten query
            router = RouterResult(decision="query", reasons=["gate requested retry"], queries=[gate.retry_query])
            continue

        else:  # failure
            # Fall back: tell user we lack references; still force plan if loops exhausted
            fallback_ui = "I couldn't find enough high-quality references. Please specify sources or proceed with assumptions."
            state.ui_response = fallback_ui
            break

    # --- Forced plan if retrieval exhausted or Router chose plan ---
    if router.decision != "plan":
        # If queries exhausted, force planning with limitations noted
        state.global_messages.append({"role":"system","content":"Evidence limited; plan must note assumptions and uncertainties."})
    out = generate_plan(state)  # LLM = YES
    state.plan = out.get("plan")
    state.ui_response = out.get("ui_response")
    state.pending_assistant_msg = out.get("pending_assistant_msg")
    return state
```

## 6) What the database stores (and why)

* **Evidence Keys** → stable lookup keys to raw content (used later to fetch raw evidence).
* **Evidence Summaries** → small “previews” the LLM reads to decide which raw evidence to fetch/expand.
* **Raw Evidence** → exact text for citations and final grounding.

**Recommendation:** Use your **SQL + pgvector** for the evidence lake (keys, summaries, raw, embeddings). Use **LangGraph checkpointers** for session/graph state (not evidence). This separation ensures auditability and reusability of evidence while keeping runtime state simple.

---

## 7) Multiple steps for implementation and test

### Step 0 

Remove following test files, @test_real_llm_plan.py, @test_real_llm_prepare.py, @test_core_workflow_no_llm.py, @test_fixed_llm_plan.py, @test_llm_connection_count.py, @test_llm_connection.py, @test_python_exec_tools.py, @test_qeschema_pw_methods.py.

### Step 1 

**We implement:**
1. Revise the current code to accept the new control flow.
2. We define all functions but do not implement the RAG retrieval functions, and do not implement the evidence store. 
3. Let the Router only lead to "Plan" and "Clarify", we will not enter the query process.

**Test:**
Do not set any references, test the control flow without query. Generate a new test file under './tests', similar to @test_real_llm_plan_db.py, but this run we test two cases user input: (1) same user input @test_real_llm_plan_db.py without restart and resume. In this test, we examine the Plan flow. (2) we delibrately give a ambiguous user input, e.g., I want to do a calculation of MoS2. This test we examine the "Clarify" flow.

### Step 2 

**We implement:**
1. We implement all workflow in this documents, including RAG retrival, and evidence store.

**Test:**

We use a single reference "https://www.quantum-espresso.org/Doc/INPUT_PW.html", this test will test the "Query" flow. And we mimic the user input and ask the agent to have a gated DFT calculation for charged MoS2 supercell with a S vacancy, q=-1. We will examine the plan generated. 