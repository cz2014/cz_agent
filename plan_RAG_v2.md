# RAG-Enhanced PlanNode Implementation Plan v2
**Comprehensive Design Document for Agentic RAG Integration**

---

## Executive Summary

This document details the implementation of an **Agentic RAG (Retrieval-Augmented Generation)** system for the PlanNode phase of our Quantum ESPRESSO workflow agent. The enhancement transforms PlanNode from a simple plan generator into an intelligent routing system with three paths:

1. **Plan** - Direct plan generation when user input is clear
2. **Clarify** - Ask targeted questions when input is ambiguous
3. **Query** - Retrieve domain knowledge from reference materials (RAG pipeline)

This version reconciles the original `plan_RAG.md` proposal with our existing LangGraph-based architecture, providing a pragmatic, incremental implementation approach.

**Scope of this Document**: Steps 0-1 (Infrastructure + Router + Clarify). RAG retrieval (Step 2+) is outlined but not implemented yet.

### Critical Design Principle: Router-Centric Control Flow

The most important architectural decision in this design is that **the router is always the central decision point**. This means:

1. **No direct paths to plan generation**: After clarification or RAG retrieval, we ALWAYS route again
2. **Router re-evaluates context**: Each routing call sees the accumulated conversation (original input + clarifications + RAG context)
3. **No special post-clarification state**: We don't have `phase_step = "post_clarify"` that bypasses the router
4. **Matches original flowchart**: The original plan_RAG.md flowchart shows clarification (D) and RAG success (F) looping back to Router (B), not going directly to Plan (B2)

This design enables:
- **Iterative refinement**: Can ask multiple rounds of clarifying questions if needed
- **RAG + Clarification**: Can retrieve docs, then still ask for clarification if needed
- **Graceful fallback**: If RAG fails or clarification is skipped, router can still decide next steps
- **Clean state machine**: No complex state tracking for different paths to plan generation

---

## Table of Contents

1. [Context & Goals](#context--goals)
2. [Current System Architecture](#current-system-architecture)
3. [Original Plan Analysis](#original-plan-analysis)
4. [Architectural Deviations & Rationale](#architectural-deviations--rationale)
5. [Enhanced Architecture Overview](#enhanced-architecture-overview)
6. [Step 0: Test Cleanup](#step-0-test-cleanup)
7. [Step 1: Router and Clarify Implementation](#step-1-router-and-clarify-implementation)
8. [Testing Strategy](#testing-strategy)
9. [Future Work: RAG Pipeline (Steps 2+)](#future-work-rag-pipeline-steps-2)
10. [Success Criteria](#success-criteria)
11. [References](#references)

---

## Context & Goals

### Current Problem

The existing PlanNode generates workflow plans directly from user input using a single LLM call. This approach has limitations:

- **No domain knowledge access**: Cannot reference latest QE best practices, parameter recommendations, or example workflows
- **Poor handling of ambiguity**: When user input is unclear, the LLM guesses rather than asking clarifying questions
- **No provenance**: Plans lack citations to source materials or expert guidance

### Goals of RAG Enhancement

1. **Intelligent Routing**: Automatically determine whether to plan directly, ask questions, or retrieve knowledge
2. **Clarification Flow**: Structured Q&A when user intent is ambiguous
3. **Knowledge Integration**: Access reference materials (docs, papers, example workflows) to ground plan generation
4. **Evidence Tracking**: Store and cite retrieved documents for reproducibility
5. **Graceful Degradation**: Fall back to direct planning when RAG fails or is unnecessary

### Design Principles

- **Incremental Implementation**: Build infrastructure first (router, clarify), add RAG later
- **LangGraph Native**: Use built-in graph patterns, not custom control loops
- **Test-Driven**: Each step has corresponding test coverage
- **Backwards Compatible**: Existing clear inputs still work (fast path to plan generation)

---

## Current System Architecture

**Note**: See `CLAUDE.md` for complete project architecture documentation. Key points relevant to RAG implementation:

- **Compute-Gate Pattern**: PlanNode (compute) → GateNode (interrupt/routing)
- **Current PlanNode**: Single LLM call → PlanAnalysis → Save plan.json → Finalize
- **No routing logic**: Direct plan generation without clarify/query paths
- **Phase transitions**: `phase_step = "finalize"` triggers GateNode interrupt for phase boundary

---

## Original Plan Analysis

The `plan_RAG.md` document proposes a comprehensive RAG architecture with:

### Proposed Components

1. **Router** (`route(state) -> RouterResult`): Decide plan/clarify/query
2. **Clarifier** (`clarify(state) -> Dict`): Generate questions for ambiguous input
3. **RAG Pipeline**:
   - `build_or_attach_index()`: Load reference docs, embed, create retriever
   - `retrieve()`: Fetch candidate chunks with compression
   - `evidence_gate()`: Grade relevance, rerank, compress to budget
   - `rewrite_query()`: Improve queries on retry
4. **Evidence Storage**: SQL database with keys, summaries, raw text
5. **Control Flow**: `run_workflow()` orchestrator with while loops

### Proposed Data Models

```python
class RouterResult(BaseModel):
    decision: Literal["plan", "clarify", "query"]
    reasons: List[str]
    queries: List[str]

class EvidenceRecord(BaseModel):
    key: EvidenceKey
    raw_text: str
    compressed_text: Optional[str]
    is_relevant: bool
    reasons: List[str]

class GateResult(BaseModel):
    outcome: Literal["success", "retry", "failure"]
    curated_context: Optional[str]
    accepted: List[EvidenceRecord]
    retry_query: Optional[str]
```

### Proposed Control Flow

```python
def run_workflow(state: AgentState) -> AgentState:
    router = route(state)  # LLM call

    if router.decision == "clarify":
        clar = clarify(state)  # LLM call
        return state

    if router.decision == "query":
        while state.retrieval_attempts < state.max_retrievals:
            req = RetrievalRequest(query=router.queries[0], ...)
            retr = retrieve(state, req)  # Embedding search + compression
            gate = evidence_gate(state, retr)  # LLM grading + summarization

            if gate.outcome == "success":
                state.global_messages.append(gate.curated_context)
                router = route(state)  # Re-route with new context
                if router.decision == "plan":
                    break
            elif gate.outcome == "retry":
                router.queries[0] = gate.retry_query
                continue
            else:
                break  # failure

    out = generate_plan(state)  # LLM call
    return state
```

---

## Architectural Deviations & Rationale

### 1. **Function Organization** → **Class Methods**

**Original Proposal**: Standalone functions (`route()`, `clarify()`, `retrieve()`, `evidence_gate()`)

**Our Approach**: Methods within PlanNode class (`_route_request()`, `_handle_clarify()`)

**Rationale**:
- **Consistency**: All other phases (PREPARE, POSTRUN) use BaseNode methods, not standalone functions
- **Encapsulation**: PlanNode already has `self.llm`, `self.config`, `_invoke_structured_llm()` helpers
- **Testability**: Easier to mock individual methods than reconfigure standalone functions
- **LangGraph Integration**: Nodes must have `execute(state) -> dict` signature; helper methods naturally extend this

### 2. **Control Flow** → **LangGraph Graph Edges**

**Original Proposal**: Explicit `while` loops in `run_workflow()` orchestrator

**Our Approach**: Conditional edges in graph, state-driven routing

**Rationale**:
- **LangGraph Philosophy**: State machine handles transitions, not procedural loops
- **Checkpointing**: Explicit loops break checkpoint/resume (each loop iteration isn't a graph step)
- **Debuggability**: Graph visualization shows actual flow, not hidden in while loop
- **Interrupt Compatibility**: LangGraph `interrupt()` works with edges, not mid-function pauses

**Example Transformation**:
```python
# Original: Procedural loop
while state.retrieval_attempts < state.max_retrievals:
    retr = retrieve(...)
    gate = evidence_gate(...)
    if gate.outcome == "success":
        break

# Our approach: State-driven edges
def execute(state):
    if state.get("rag_step") == "retrieve":
        return self._retrieve_documents(state)
    elif state.get("rag_step") == "gate":
        return self._evaluate_evidence(state)
    # ... graph edges handle looping
```

### 3. **State Mutation** → **Update Dictionaries**

**Original Proposal**: Direct mutation (`state.retrieval_attempts += 1`)

**Our Approach**: Return partial update dicts, let reducers merge

**Rationale**:
- **LangGraph Best Practice**: Reducers (`add_messages`, `add_unique`) handle state merging
- **Race Condition Prevention**: Direct mutation can corrupt state during parallel tool execution
- **Cleaner Testing**: Assert on return values, not side effects

**Example**:
```python
# Original: Direct mutation
def advance_retrieval_counter(state):
    state.retrieval_attempts += 1
    return state

# Our approach: Return update dict
def execute(state):
    return {
        "retrieval_attempts": state.get("retrieval_attempts", 0) + 1,
        "ui_response": "Retrying retrieval..."
    }
```

### 4. **Interrupt Pattern** → **Existing phase_step Pattern**

**Original Proposal**: Custom interrupt handling for clarification and retrieval

**Our Approach**: Reuse `phase_step` field (already used for tool approval in PREPARE/POSTRUN)

**Rationale**:
- **Consistency**: All phases use same interrupt vocabulary (`await_approval`, `finalize`)
- **Proven Pattern**: Tool approval flow already works with `phase_step` + GateNode
- **Code Reuse**: GateNode `_get_options()` and `_route()` extend naturally

**States**:
- `None`: Normal computation (route, retrieve, etc.)
- `"await_clarification"`: **Interrupt mechanism only** - triggers GateNode interrupt, then clears back to None
- `"await_retrieval_approval"`: (Future) Show retrieved docs before using
- `"finalize"`: Trigger phase transition

**Important Distinction**:
- We DO use `phase_step = "await_clarification"` to trigger the interrupt
- We DO NOT use a `"post_clarify"` state that bypasses the router
- After interrupt resolves, `phase_step` returns to `None` → PlanNode routes again normally
- This is just an interrupt mechanism, not a state that changes control flow logic

### 5. **Evidence Storage** → **Deferred to Step 2+**

**Original Proposal**: Immediate SQL + pgvector setup with `EvidenceKey`, `EvidenceSummary`, `RawEvidence` tables

**Our Approach**: Implement in Step 2+ when RAG retrieval is added

**Rationale**:
- **YAGNI Principle**: Don't build database infrastructure until RAG pipeline exists
- **Incremental Testing**: Router + Clarify work without evidence storage
- **Design Evolution**: Seeing Step 1 tests may inform Step 2 storage schema

### 6. **Pydantic Models** → **Selective Adoption**

**Original Proposal**: 15+ models (`RAGProfile`, `EvidenceKey`, `EvidenceSummary`, `RetrievalRequest`, etc.)

**Our Approach**: Start with `RouterResult`, `ClarifyResult`; add others in Step 2+

**Rationale**:
- **Minimize Scope**: Step 1 only needs routing decisions and questions
- **Avoid Over-Engineering**: Schemas may evolve based on real usage
- **Clear Dependencies**: Each step introduces models it actually uses

---

## Enhanced Architecture Overview

### Enhanced PlanNode Flow

Using the original flowchart from `plan_RAG.md` (cleaner logical flow):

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
  F --"Failure/Fallback"--> G[\No enough references, ask the user to specify\]:::io

  %% --- Styling (optional) ---
  classDef io fill:#FFE8C6,stroke:#E07B00,stroke-width:1.5px,color:#1A1200;
  classDef cond fill:#FFD8E1,stroke:#E2546F,stroke-width:1.5px,color:#2B0B12;
  classDef node fill:#D9ECFF,stroke:#4A90E2,stroke-width:1.5px,color:#051427;
  classDef tool fill:#E6F7F0,stroke:#1E8E5A,stroke-width:1.5px,color:#05261A;
  classDef data fill:#F1F0FF,stroke:#6F63FF,stroke-width:1.5px,color:#100D33;
```

**Key Flow Insights**:
- After clarification (D), user provides new input → goes back to Router (B), **not** directly to Plan
- After RAG success (F→Success), goes back to Router (B) to re-evaluate with new context
- Router is the **central decision point**, always re-evaluating based on current context

### State Field Additions

**Existing AgentState fields** (unchanged):
- `phase`: Current workflow phase
- `global_messages`: Conversation history
- `local_messages`: Phase-local context
- `artifacts`: Generated files
- `plan`: Approved plan dictionary
- `workspace`: Working directory
- `phase_step`: Interrupt/finalization control
- `pending_assistant_msg`: Context for refinement

**New fields for RAG** (Step 1):
```python
# Routing state
last_router: Optional[Dict[str, Any]]  # Serialized RouterResult

# RAG loop control (prepare for Step 2+)
retrieval_attempts: int  # default: 0
max_retrievals: int  # default: 3

# Evidence context (Step 2+)
last_gate: Optional[Dict[str, Any]]  # Serialized GateResult
```

### New Schemas

**Step 1** (Immediate):
```python
class RouterResult(BaseModel):
    """LLM decision for routing user request."""
    decision: Literal["plan", "clarify", "query"]
    reasons: List[str] = Field(
        description="1-3 concise reasons for this routing decision"
    )
    queries: List[str] = Field(
        default=[],
        description="Proposed search queries (only populated when decision='query')"
    )

class ClarifyResult(BaseModel):
    """Clarifying questions for ambiguous user input."""
    questions: List[str] = Field(
        description="2-5 specific, actionable questions to resolve ambiguity",
        min_items=2,
        max_items=5
    )
    context: str = Field(
        description="Brief summary of what is unclear or missing (1-2 sentences)"
    )
```

**Step 2+** (Future):
```python
class RetrievalRequest(BaseModel):
    query: str
    top_k: int
    use_compression: bool = True

class EvidenceRecord(BaseModel):
    source_uri: str
    raw_text: str
    compressed_text: Optional[str]
    relevance_score: float
    is_relevant: bool
    reasons: List[str]

class GateResult(BaseModel):
    outcome: Literal["success", "retry", "failure"]
    curated_context: Optional[str]
    accepted: List[EvidenceRecord]
    retry_query: Optional[str]
    reasons: List[str]
```

---

## Step 0: Test Cleanup

### Rationale

The existing test files assume the old PlanNode behavior (single LLM call → plan). With routing logic, these tests will fail or give false positives. Clean slate ensures:
- **No false failures**: Old assertions don't match new behavior
- **Clear baselines**: New tests explicitly verify routing logic
- **Reduced confusion**: No mixing old and new test patterns

### Files to Remove

```bash
tests/test_real_llm_plan.py              # Assumes direct plan generation
tests/test_real_llm_prepare.py           # Covered by test_real_llm_prepare_db.py
tests/test_core_workflow_no_llm.py       # No-LLM tests won't work with routing
tests/test_fixed_llm_plan.py             # Fixed LLM responses incompatible with routing
tests/test_llm_connection_count.py       # LLM call counting will change with routing
tests/test_llm_connection.py             # Basic connection test, not phase-specific
tests/test_python_exec_tools.py          # Tool-specific, move to integration suite
tests/test_qeschema_pw_methods.py        # Schema tests, not workflow tests
```

### Files to Keep

```bash
tests/test_real_llm_plan_db.py           # SQLite persistence - update for routing
tests/test_real_llm_prepare_db.py        # PREPARE phase - unaffected by PlanNode changes
tests/test_real_llm_postrun_db.py        # POSTRUN phase - unaffected
tests/test_real_llm_prepare_supercell_defect.py  # Complex workflow test
tests/test_query_qe_outputs.py           # Database query tests
```

### Implementation

```bash
# Manual deletion or scripted
rm tests/test_real_llm_plan.py \
   tests/test_real_llm_prepare.py \
   tests/test_core_workflow_no_llm.py \
   tests/test_fixed_llm_plan.py \
   tests/test_llm_connection_count.py \
   tests/test_llm_connection.py \
   tests/test_python_exec_tools.py \
   tests/test_qeschema_pw_methods.py
```

---

## Step 1: Router and Clarify Implementation

### 1.1 Schema Definitions (`agent/schemas.py`)

**Location**: Add after `TransitionAdvice` (line ~104)

```python
class RouterResult(BaseModel):
    """LLM decision for routing user request to appropriate handling path.

    Used by PlanNode to determine whether to:
    - Generate plan directly (clear input)
    - Ask clarifying questions (ambiguous input)
    - Retrieve domain knowledge via RAG (needs external info)
    """
    decision: Literal["plan", "clarify", "query"] = Field(
        description=(
            "Routing decision:\n"
            "- 'plan': User intent is clear, sufficient details for plan generation\n"
            "- 'clarify': User input is ambiguous or missing critical information\n"
            "- 'query': Request requires looking up latest info, best practices, or examples"
        )
    )
    reasons: List[str] = Field(
        description="1-3 concise reasons justifying this routing decision",
        min_items=1,
        max_items=3
    )
    queries: List[str] = Field(
        default=[],
        description=(
            "Proposed search queries for RAG retrieval (only when decision='query'). "
            "Leave empty for 'plan' or 'clarify' decisions."
        )
    )


class ClarifyResult(BaseModel):
    """Clarifying questions to resolve ambiguous user input.

    Generated when RouterResult.decision == 'clarify'.
    Questions should be specific, actionable, and focused on information
    needed to generate a complete workflow plan.
    """
    questions: List[str] = Field(
        description=(
            "2-5 specific questions to resolve ambiguity. "
            "Focus on: calculation type, material/structure source, "
            "computational parameters, expected outputs. "
            "Avoid yes/no questions; make them actionable."
        ),
        min_items=2,
        max_items=5
    )
    context: str = Field(
        description=(
            "Brief summary of what is unclear or missing from user input (1-2 sentences). "
            "Helps user understand why clarification is needed."
        ),
        max_length=200
    )
```

**Rationale**:
- **Clear semantics**: Docstrings explain when each decision applies
- **Validation**: `min_items`/`max_items` enforce quality (2-5 questions, not 1 or 20)
- **Future-proof**: `queries` field prepared for Step 2 RAG implementation

### 1.2 State Extensions (`agent/state.py`)

**Location**: Add fields to `AgentState` class (after line ~112)

```python
class AgentState(TypedDict):
    # ... existing fields ...

    # Routing and RAG state (Step 1+)
    last_router: Optional[Dict[str, Any]]  # Serialized RouterResult for debugging
    retrieval_attempts: int  # Counter for RAG retry loop (Step 2+)
    max_retrievals: int  # Maximum retrieval attempts before fallback

    # Evidence state (Step 2+ placeholder)
    # last_gate: Optional[Dict[str, Any]]  # Serialized GateResult
```

**Update `create_initial_state()`** (line ~116):

```python
def create_initial_state(workspace: str = "./workspace") -> AgentState:
    """Create initial agent state with proper reducer-compatible types."""
    return AgentState(
        phase="PLAN",
        global_messages=[],
        artifacts=[],
        errors=[],
        local_messages=[],
        plan=None,
        workspace=workspace,
        user_input=None,
        ui_response=None,
        pending_global_message=None,
        pending_assistant_msg=None,
        phase_step=None,
        phase_proposed_calls=None,

        # New RAG fields
        last_router=None,
        retrieval_attempts=0,
        max_retrievals=3
    )
```

**Rationale**:
- **Serializable**: Dict storage works with LangGraph checkpointing (not Pydantic instances)
- **Default values**: `retrieval_attempts=0`, `max_retrievals=3` prepare for Step 2 loop control
- **Type hints**: Optional[Dict] makes it clear these can be None

### 1.3 PlanNode Refactor (`agent/nodes.py`)

**Strategy**:
1. Rename existing `execute()` internals to `_generate_plan_with_context()`
2. Replace `execute()` with routing logic
3. Add `_route_request()` and `_handle_clarify()` methods
4. Keep `_generate_or_refine_plan()` unchanged (core LLM call)

#### 1.3.1 New `execute()` Method

**Location**: Replace existing `execute()` in PlanNode (line ~773)

```python
def execute(self, state: AgentState) -> dict:
    """Enhanced plan generation with intelligent routing.

    Flow:
    1. Route user request (plan/clarify/query) - ALWAYS route first
    2. Handle routing decision:
       - plan: Generate plan directly
       - clarify: Ask questions, interrupt, then route again when user responds
       - query: RAG retrieval (Step 2+, currently falls back to plan)

    Key insight: After clarification or RAG, we ALWAYS route again (not directly to plan).
    The router re-evaluates context and decides the next step.
    """
    # Route the user request (central decision point)
    router_result = self._route_request(state)

    # Store routing decision for debugging/logging
    state_update = {
        "last_router": router_result.model_dump()
    }

    # Handle routing decision
    if router_result.decision == "clarify":
        # User input is ambiguous, ask questions
        clarify_update = self._handle_clarify(state, router_result)
        return {**state_update, **clarify_update}

    elif router_result.decision == "query":
        # Step 2+: RAG retrieval
        # For Step 1: Fall back to direct plan generation
        logger.info("[PLAN] Query decision received, but RAG not implemented. Falling back to direct planning.")
        plan_update = self._generate_plan_with_context(state)
        return {**state_update, **plan_update}

    else:  # decision == "plan"
        # Clear input, generate plan directly
        plan_update = self._generate_plan_with_context(state)
        return {**state_update, **plan_update}
```

**Critical Design Note**: No special `post_clarify` handling. After clarification:
1. User provides answers → added to `local_messages` by GateNode
2. PlanNode.execute() runs again
3. Routes again with updated context (this method)
4. Router decides "plan" (if answers are sufficient) or "clarify" (if still unclear)

#### 1.3.2 Router Method

**Location**: Add as new method in PlanNode (before `_generate_or_refine_plan()`)

```python
def _route_request(self, state: AgentState) -> RouterResult:
    """Route user request using LLM to decide plan/clarify/query.

    Args:
        state: Current agent state with user input in local_messages

    Returns:
        RouterResult with decision and reasons
    """
    # Build conversation with existing context
    conversation = self._build_conversation_with_context(
        state,
        state.get("global_messages", []),
        state.get("local_messages", [])
    )

    # Add routing instructions
    routing_prompt = self.config.get("routing_prompt", """
Analyze the user's request and decide on routing:

DECISION RULES:
- "plan": Request is clear with sufficient details (calculation type, material, structure source)
- "clarify": Request is ambiguous or missing critical information
- "query": Request mentions needing latest info, best practices, or examples (RAG retrieval)

EXAMPLES:
- "SCF calculation for bulk silicon using mp-149 from Materials Project" → plan (clear)
- "I want to do a calculation of MoS2" → clarify (missing: calc type, structure source)
- "What are the latest recommended k-point settings for 2D materials?" → query (need docs)

Provide 1-3 concise reasons for your decision.
""")

    conversation.append(SystemMessage(content=routing_prompt))

    # Invoke LLM with structured output
    router_result = self._invoke_structured_llm(
        RouterResult,
        conversation,
        context_info="(routing)"
    )

    logger.info(f"[PLAN] Router decision: {router_result.decision} - Reasons: {router_result.reasons}")

    return router_result
```

#### 1.3.3 Clarify Handler

**Location**: Add as new method in PlanNode (after `_route_request()`)

```python
def _handle_clarify(self, state: AgentState, router_result: RouterResult) -> dict:
    """Generate clarifying questions and prepare interrupt.

    Args:
        state: Current agent state
        router_result: Router decision (should have decision='clarify')

    Returns:
        State update dict with:
        - phase_step: "await_clarification" (triggers interrupt)
        - ui_response: Formatted questions for user
        - pending_assistant_msg: Context for post-clarification
    """
    # Build conversation
    conversation = self._build_conversation_with_context(
        state,
        state.get("global_messages", []),
        state.get("local_messages", [])
    )

    # Add clarification instructions
    clarify_prompt = self.config.get("clarify_prompt", """
The user's request needs clarification. Generate 2-5 specific questions focusing on:
- Type of calculation (scf, relax, bands, md, vc-relax, etc.)
- Material and structure source (Materials Project ID, local file path, or need to create)
- Computational parameters or constraints (k-points, cutoffs, spin, SOC, etc.)
- Expected outputs or analysis goals (band structure, DOS, forces, etc.)

Make questions concrete and actionable. Avoid yes/no questions.
Provide brief context explaining what is unclear.
""")

    conversation.append(SystemMessage(content=clarify_prompt))

    # Generate questions via LLM
    clarify_result = self._invoke_structured_llm(
        ClarifyResult,
        conversation,
        context_info="(clarify)"
    )

    logger.info(f"[PLAN] Generated {len(clarify_result.questions)} clarifying questions")

    # Format for UI display
    ui_response = self._format_clarify_questions(clarify_result, router_result)

    return {
        "phase_step": "await_clarification",
        "ui_response": ui_response,
        "pending_assistant_msg": AIMessage(
            content=f"Clarification context: {clarify_result.context}. Router reasons: {'; '.join(router_result.reasons)}"
        )
    }


def _format_clarify_questions(self, clarify_result: ClarifyResult, router_result: RouterResult) -> str:
    """Format clarifying questions for user display.

    Args:
        clarify_result: ClarifyResult with questions and context
        router_result: RouterResult with routing reasons

    Returns:
        Markdown-formatted string for CLI display
    """
    lines = []

    # Header explaining why clarification is needed
    lines.append("**Need More Information**")
    lines.append(f"\n{clarify_result.context}\n")

    # Show routing reasons
    if router_result.reasons:
        lines.append("**Routing Analysis:**")
        for reason in router_result.reasons:
            lines.append(f"  - {reason}")
        lines.append("")

    # List questions
    lines.append("**Please Clarify:**")
    for i, question in enumerate(clarify_result.questions, 1):
        lines.append(f"  {i}. {question}")

    lines.append("\n*Provide answers in your next message*")

    return "\n".join(lines)
```

#### 1.3.4 Rename Existing Method

**Location**: Rename `execute()` internals to new method (extract from line ~773-818)

```python
def _generate_plan_with_context(self, state: AgentState) -> dict:
    """Generate workflow plan from current context.

    This is the existing plan generation logic, renamed and extracted
    to support routing. Called after:
    - Direct routing (decision='plan')
    - Post-clarification (user answered questions)
    - RAG context added (Step 2+)

    Args:
        state: Current agent state with conversation history

    Returns:
        State update dict with plan, artifacts, ui_response
    """
    # Extract messages
    global_msgs = list(state.get("global_messages", []))
    local_msgs = list(state.get("local_messages", []))

    # Build conversation using shared helper
    conversation = self._build_conversation_with_context(
        state, global_msgs, local_msgs
    )

    # Generate or refine plan with conversation
    plan_analysis = self._generate_or_refine_plan(conversation)

    # Extract plan dict and add metadata
    plan = plan_analysis.plan.model_dump()
    plan["workspace"] = state["workspace"]
    plan["timestamp"] = datetime.datetime.now().isoformat()

    # Save plan to file
    plan_path = Path(state["workspace"]) / "plan.json"
    with open(plan_path, 'w') as f:
        json.dump(plan, f, indent=2)

    # Format UI response
    ui_response = self._format_plan_with_questions(plan_analysis)

    # Create assistant message for refinement context
    assistant_content = f"Generated workflow plan: {json.dumps(plan)}. Analysis: {plan_analysis.analysis}"

    if plan_analysis.questions:
        questions_list = [f"{i}. {q}" for i, q in enumerate(plan_analysis.questions, 1)]
        questions_text = f" Questions: {' '.join(questions_list)}"
        assistant_content += questions_text

    pending_assistant_msg = AIMessage(content=assistant_content)

    # Return state update with pending data for gate
    return {
        "plan": plan,
        "artifacts": [encode_artifact('plan', str(plan_path))],
        "ui_response": ui_response,
        "pending_assistant_msg": pending_assistant_msg,
        "phase_step": "finalize"  # Trigger phase transition
    }
```

**Note**: Keep `_generate_or_refine_plan()` and `_format_plan_with_questions()` unchanged - they work correctly.

### 1.4 GateNode Extensions (`agent/nodes.py`)

**Strategy**: Extend GateNode to handle `await_clarification` interrupt (similar to `await_approval`)

#### 1.4.1 Update `execute()` Method

**Location**: Modify GateNode.execute() (line ~615)

```python
def execute(self, state: AgentState) -> dict:
    """Handle interrupt and routing - unified for all phases."""
    current_phase = state.get("phase", "PLAN")
    phase_step = state.get("phase_step")

    # Check for clarification interrupt (PlanNode-specific)
    if phase_step == "await_clarification":
        interrupt_type = "clarification"
        next_phase = current_phase  # Stay in PLAN
    # Check for tool approval interrupt (generic for all phases)
    elif phase_step == "await_approval":
        interrupt_type = "tool_approval"
        next_phase = current_phase
    elif phase_step == "finalize":
        interrupt_type = "phase_transition"
        next_phase = self.PHASE_TRANSITIONS.get(current_phase, "END")
    else:
        # Everything else (None, etc.) - loop back to compute
        return {"phase": current_phase}

    # Extract UI response
    ui_response = state.get("ui_response", "")

    # Create interrupt structure
    user_response = interrupt({
        "type": interrupt_type,
        "current_phase": current_phase,
        "next_phase": next_phase or "END",
        "ui_response": ui_response,
        "options": self._get_options(interrupt_type, current_phase, next_phase or "END")
    })

    # Check if it's the interrupt Command or user response
    if not isinstance(user_response, dict):
        return user_response

    # Route based on interrupt type
    return self._route(user_response, state, interrupt_type, current_phase, next_phase or "END")
```

#### 1.4.2 Update `_get_options()` Method

**Location**: Modify GateNode._get_options() (line ~652)

```python
def _get_options(self, interrupt_type: str, current_phase: str, next_phase: str) -> dict:
    """Get interrupt-specific options."""
    if interrupt_type == "clarification":
        return {
            "enter": "Skip clarification (use assumptions)",
            "text": "Provide answers to questions",
            "q": "Quit"
        }
    elif interrupt_type == "tool_approval":
        return {
            "enter": "Approve and execute",
            "text": "Provide feedback to refine",
            "q": "More options"
        }
    elif current_phase == "ARCHIVE":
        return {
            "enter": "Complete archiving and exit",
            "q": "Cancel"
        }
    else:
        # Standard phase transition options
        return {
            "enter": f"Proceed to {next_phase}",
            "text": f"Provide feedback and refine in {current_phase}",
            "q": "More options"
        }
```

#### 1.4.3 Update `_route()` Method

**Location**: Modify GateNode._route() (line ~673) - add clarification handling before tool approval

```python
def _route(self, user_response: dict, state: AgentState, interrupt_type: str, current_phase: str, next_phase: str) -> dict:
    """Unified routing for all interrupts."""
    action = user_response.get("action", "proceed")

    # Handle clarification interrupt (PlanNode-specific)
    if interrupt_type == "clarification":
        if action == "proceed":
            # User pressed Enter - skip clarification, proceed with current context
            # Clear phase_step → PlanNode will route again with existing messages
            return {
                "phase": current_phase,
                "phase_step": None,  # Clear to allow re-routing
                # Don't clear local_messages - keep original user input for router
            }
        elif action == "refine":
            # User provided answers to questions
            # Add answers to local_messages, clear phase_step → PlanNode will route again
            feedback = user_response.get("feedback", "")
            return {
                "phase": current_phase,
                "phase_step": None,  # Clear to trigger re-routing (NOT "post_clarify")
                "local_messages": [HumanMessage(content=feedback)]
                # Note: This gets ADDED to existing local_messages via reducer
                # Router will see both original input and clarification answers
            }
        elif action == "quit":
            return {"phase": "END"}

    # ... existing tool approval and phase transition logic ...
```

**Key Change**: After clarification, we return `phase_step = None` (not `"post_clarify"`). This causes PlanNode.execute() to route again, allowing the router to re-evaluate with the new context.

### 1.5 Configuration Updates (`profiles/llm_config.yaml`)

**Location**: Add to `system_prompts` section

```yaml
system_prompts:
  # ... existing prompts ...

  # Routing prompt for PlanNode
  routing_prompt: |
    Analyze the user's request and decide on routing:

    DECISION RULES:
    - "plan": Request is clear with sufficient details (calculation type, material, structure source)
    - "clarify": Request is ambiguous or missing critical information
    - "query": Request mentions needing latest info, best practices, or examples

    EXAMPLES OF CLEAR INPUT (→ plan):
    - "SCF calculation for bulk silicon using mp-149 from Materials Project"
    - "Relax MoS2 monolayer structure from ./structures/MoS2.cif with PBE functional"
    - "Band structure calculation for GaAs along Γ-X-W-K-Γ path"

    EXAMPLES OF AMBIGUOUS INPUT (→ clarify):
    - "I want to do a calculation of MoS2" (missing: calc type, structure source)
    - "Calculate the band structure" (missing: material, structure, k-path)
    - "Run a DFT simulation" (missing: everything)

    EXAMPLES OF KNOWLEDGE QUERIES (→ query):
    - "What are the recommended k-point densities for 2D materials?"
    - "Show me example workflows for HSE06 band structure calculations"
    - "What pseudopotentials should I use for lanthanides?"

    Provide 1-3 concise reasons justifying your decision.

  # Clarification prompt for PlanNode
  clarify_prompt: |
    The user's request needs clarification. Generate 2-5 specific questions to resolve ambiguity.

    FOCUS AREAS:
    1. Calculation type (scf, relax, vc-relax, bands, nscf, md)
    2. Material and structure source:
       - Materials Project ID (e.g., "mp-149")
       - Local file path (e.g., "./MoS2.cif")
       - Need to create structure programmatically
    3. Computational parameters:
       - Exchange-correlation functional (PBE, LDA, HSE06)
       - Spin polarization / spin-orbit coupling
       - k-point sampling density
       - Energy cutoffs
    4. Expected outputs or analysis goals:
       - Band structure along specific path
       - Density of states (DOS)
       - Forces and stress for optimization
       - Charge density or potential

    QUESTION GUIDELINES:
    - Make questions concrete and actionable (not "Do you want X?" but "What X do you need?")
    - Avoid yes/no questions
    - Prioritize information critical for plan generation
    - Suggest defaults or examples in questions (e.g., "Which k-point spacing? (default: 0.03 Ang^-1)")

    Provide brief context (1-2 sentences) explaining what is unclear or missing from the request.
```

### 1.6 New Test File (`tests/test_plan_router_clarify.py`)

```python
#!/usr/bin/env python3
"""
Test for PlanNode routing and clarification flows.

This test verifies the enhanced PlanNode can:
1. Route clear inputs directly to plan generation (fast path)
2. Route ambiguous inputs to clarification flow (interactive path)
3. Handle clarification Q&A and proceed to plan generation

Dependencies: Real LLM (Gemini), SQLite persistence
"""

import pytest
import json
from pathlib import Path
from unittest.mock import patch

from cli.app import CLIApp


@pytest.fixture
def temp_workspace():
    """Create temporary workspace for testing."""
    workspace = Path("temp_workspace_router")
    workspace.mkdir(exist_ok=True)

    # Clean up
    db_file = workspace / "agent_state.db"
    if db_file.exists():
        db_file.unlink()

    session_log = workspace / "session.log"
    if session_log.exists():
        session_log.unlink()

    yield workspace

    print(f"✓ Test workspace preserved at: {workspace.absolute()}")


@pytest.mark.asyncio
async def test_plan_direct_route_clear_input(temp_workspace):
    """Test that clear input bypasses clarification and generates plan directly."""

    print("\n" + "="*60)
    print("Test Case 1: Direct Routing (Clear Input)")
    print("="*60)

    workspace = str(temp_workspace)
    session_id = "test_clear_input"
    db_path = str(temp_workspace / "agent_state.db")

    # Clear, unambiguous input
    user_input = "SCF calculation for bulk silicon using mp-149 from Materials Project with PBE functional"

    print(f"\nUser input: {user_input}")
    print("Expected: Direct route to plan generation (no clarification)")

    # Mock: Just quit after plan is generated
    with patch('rich.prompt.Prompt.ask', side_effect=["q"]):
        app = CLIApp(workspace, session_id, db_path=db_path)

        try:
            result = await app.process_turn(user_input=user_input)

            # Verify no clarification interrupt
            assert result.get("__interrupt__") is not None, "Should interrupt for phase transition"
            interrupt_data = result["__interrupt__"]

            # Should be phase transition, not clarification
            assert interrupt_data.get("type") != "clarification", "Should not ask for clarification"

            # Verify plan was generated
            plan_files = list(temp_workspace.glob("plan.json"))
            assert len(plan_files) == 1, "Plan should be generated"

            with open(plan_files[0], 'r') as f:
                plan = json.load(f)
                assert plan.get("materials"), "Plan should have materials"
                assert plan["materials"][0].get("material_id") == "mp-149", "Should use specified MP ID"

            print("✓ Clear input routed directly to plan generation")
            print("✓ No clarification interrupt triggered")
            print("✓ Plan generated successfully")

        finally:
            await app.agent_graph.aclose()

    print("\nTest Case 1: PASSED")


@pytest.mark.asyncio
async def test_plan_clarify_route_ambiguous_input(temp_workspace):
    """Test that ambiguous input triggers clarification flow."""

    print("\n" + "="*60)
    print("Test Case 2: Clarification Routing (Ambiguous Input)")
    print("="*60)

    workspace = str(temp_workspace / "case2")
    workspace_path = Path(workspace)
    workspace_path.mkdir(exist_ok=True)

    session_id = "test_ambiguous_input"
    db_path = str(workspace_path / "agent_state.db")

    # Ambiguous input (missing calculation type and structure source)
    user_input = "I want to do a calculation of MoS2"

    print(f"\nUser input: {user_input}")
    print("Expected: Clarification interrupt with 2-5 questions")

    # Phase 1: Initial input → clarification
    clarification_questions = None

    with patch('rich.prompt.Prompt.ask', side_effect=["q"]):  # Quit after seeing questions
        app = CLIApp(workspace, session_id, db_path=db_path)

        try:
            result = await app.process_turn(user_input=user_input)

            # Verify clarification interrupt
            assert result.get("__interrupt__") is not None, "Should interrupt for clarification"
            interrupt_data = result["__interrupt__"]

            assert interrupt_data.get("type") == "clarification", "Should ask for clarification"

            # Check UI response contains questions
            ui_response = result.get("response", "")
            assert "clarify" in ui_response.lower() or "question" in ui_response.lower(), \
                "UI should indicate clarification needed"

            print(f"✓ Clarification interrupt triggered")
            print(f"✓ UI response:\n{ui_response}\n")

            clarification_questions = ui_response

        finally:
            await app.agent_graph.aclose()

    # Phase 2: Answer questions → plan generation
    print("\nPhase 2: Answering clarification questions...")

    answers = (
        "1. SCF calculation to get ground state energy\n"
        "2. Use structure from Materials Project, ID mp-1018809\n"
        "3. PBE functional with spin-orbit coupling\n"
        "4. k-point spacing 0.03 Angstrom^-1"
    )

    with patch('rich.prompt.Prompt.ask', side_effect=[answers, "q"]):
        app = CLIApp(workspace, session_id, db_path=db_path)  # Same session

        try:
            result = await app.process_turn(user_input=answers)

            # Verify plan was generated after clarification
            plan_files = list(workspace_path.glob("plan.json"))
            assert len(plan_files) == 1, "Plan should be generated after clarification"

            with open(plan_files[0], 'r') as f:
                plan = json.load(f)
                assert plan.get("materials"), "Plan should have materials"

                # Verify plan used clarification answers
                material = plan["materials"][0]
                assert "mos2" in material["name"].lower(), "Should reference MoS2"
                assert material.get("material_id") == "mp-1018809", "Should use specified MP ID"

                # Check topology includes scf task
                tasks = plan.get("topology", {}).get("tasks", [])
                assert any("scf" in task["id"].lower() or task["engine"] == "pw.scf" for task in tasks), \
                    "Should include SCF task"

            print("✓ Clarification answers processed")
            print("✓ Plan generated with correct details")
            print(f"✓ Material: {material['name']}")
            print(f"✓ MP ID: {material.get('material_id')}")

        finally:
            await app.agent_graph.aclose()

    print("\nTest Case 2: PASSED")


@pytest.mark.asyncio
async def test_plan_skip_clarification(temp_workspace):
    """Test that user can skip clarification and proceed with assumptions."""

    print("\n" + "="*60)
    print("Test Case 3: Skip Clarification (Press Enter)")
    print("="*60)

    workspace = str(temp_workspace / "case3")
    workspace_path = Path(workspace)
    workspace_path.mkdir(exist_ok=True)

    session_id = "test_skip_clarification"
    db_path = str(workspace_path / "agent_state.db")

    user_input = "Calculate something for graphene"

    print(f"\nUser input: {user_input}")
    print("Expected: Clarification interrupt, then user presses Enter to skip")

    # Mock: Press Enter to skip clarification
    with patch('rich.prompt.Prompt.ask', side_effect=["", "q"]):  # Empty string = Enter
        app = CLIApp(workspace, session_id, db_path=db_path)

        try:
            result = await app.process_turn(user_input=user_input)

            # First interrupt should be clarification
            assert result.get("__interrupt__", {}).get("type") == "clarification"

            # Process skip (Enter key simulated by empty string)
            result = await app.process_turn(resume_data={"action": "proceed"})

            # Should generate plan with assumptions
            plan_files = list(workspace_path.glob("plan.json"))
            assert len(plan_files) == 1, "Plan should be generated despite skipping clarification"

            with open(plan_files[0], 'r') as f:
                plan = json.load(f)
                assert plan.get("materials"), "Plan should have materials"
                assert "graphene" in plan["materials"][0]["name"].lower(), "Should reference graphene"

            print("✓ Clarification skipped successfully")
            print("✓ Plan generated with assumptions")

        finally:
            await app.agent_graph.aclose()

    print("\nTest Case 3: PASSED")


if __name__ == "__main__":
    pytest.main([__file__, "-v", "-s"])
```

---

## Testing Strategy

### Unit Tests

**Target**: Individual methods in isolation

```python
# test_plan_node_unit.py (future)

def test_route_request_clear_input(mock_llm):
    """Test routing with clear input."""
    plan_node = PlanNode(llm=mock_llm)
    state = create_test_state(user_input="SCF for Si mp-149")

    router = plan_node._route_request(state)

    assert router.decision == "plan"
    assert len(router.reasons) > 0

def test_route_request_ambiguous_input(mock_llm):
    """Test routing with ambiguous input."""
    plan_node = PlanNode(llm=mock_llm)
    state = create_test_state(user_input="I want to calculate MoS2")

    router = plan_node._route_request(state)

    assert router.decision == "clarify"
    assert len(router.reasons) > 0

def test_handle_clarify_generates_questions(mock_llm):
    """Test clarification question generation."""
    plan_node = PlanNode(llm=mock_llm)
    state = create_test_state(user_input="Calculate something")
    router = RouterResult(decision="clarify", reasons=["Ambiguous"])

    result = plan_node._handle_clarify(state, router)

    assert result["phase_step"] == "await_clarification"
    assert "question" in result["ui_response"].lower()
```

### Integration Tests

**Target**: Full workflow with real LLM

- `test_plan_router_clarify.py` (defined above)
- Test cases:
  1. Clear input → Direct plan
  2. Ambiguous input → Clarify → Answer → Plan
  3. Skip clarification → Plan with assumptions

### Manual Testing

**CLI workflow**:

```bash
# Test 1: Clear input
python -m cli.main
> SCF calculation for bulk silicon using mp-149 from Materials Project

# Expected: Direct plan generation, no clarification

# Test 2: Ambiguous input
python -m cli.main
> I want to do a calculation of MoS2

# Expected: Clarification questions, then provide answers

# Test 3: Query decision (should fall back to plan in Step 1)
python -m cli.main
> What are the recommended k-point settings for 2D materials?

# Expected: Fallback to plan generation (RAG not implemented)
```

---

## Future Work: RAG Pipeline (Steps 2+)

### Step 2: RAG Retrieval Infrastructure

**Scope**: Implement query handling, document indexing, and retrieval

#### 2.1 RAGProfile Configuration

**Add to `agent/schemas.py`**:

```python
class RAGProfile(BaseModel):
    """Configuration for RAG retrieval pipeline."""
    reference_dir: str = Field(
        description="Local directory containing reference documents (PDFs, Markdown, etc.)"
    )
    reference_urls: List[HttpUrl] = Field(
        default=[],
        description="URLs to crawl for reference content"
    )
    chunk_size: int = Field(
        default=1000,
        description="Text chunk size for embedding"
    )
    chunk_overlap: int = Field(
        default=150,
        description="Overlap between chunks"
    )
    top_k: int = Field(
        default=8,
        description="Number of candidate chunks to retrieve"
    )
    compress_k: int = Field(
        default=6,
        description="Number of chunks after compression"
    )
    vectorstore: Literal["pgvector", "faiss", "chroma"] = Field(
        default="faiss",
        description="Vector store backend"
    )
```

**Add to `profiles/llm_config.yaml`**:

```yaml
rag:
  reference_dir: "./references"
  reference_urls:
    - "https://www.quantum-espresso.org/Doc/INPUT_PW.html"
  chunk_size: 1000
  chunk_overlap: 150
  top_k: 8
  compress_k: 6
  vectorstore: "faiss"
```

#### 2.2 Document Indexing

**Add to PlanNode** (`agent/nodes.py`):

```python
def _build_index(self, profile: RAGProfile):
    """Build vector store index from reference materials.

    Uses LangChain loaders and splitters:
    - DirectoryLoader for local files (PDF, Markdown, text)
    - WebBaseLoader for URLs
    - RecursiveCharacterTextSplitter for chunking
    - FAISS/Chroma/pgvector for vector storage

    Args:
        profile: RAG configuration

    Returns:
        Retriever instance (with optional compression)
    """
    from langchain_community.document_loaders import DirectoryLoader, WebBaseLoader
    from langchain.text_splitter import RecursiveCharacterTextSplitter
    from langchain_community.vectorstores import FAISS
    from langchain_community.embeddings import HuggingFaceEmbeddings

    # Load documents
    documents = []

    if Path(profile.reference_dir).exists():
        loader = DirectoryLoader(profile.reference_dir, glob="**/*")
        documents.extend(loader.load())

    if profile.reference_urls:
        web_loader = WebBaseLoader(profile.reference_urls)
        documents.extend(web_loader.load())

    if not documents:
        raise ValueError("No reference documents found")

    # Split into chunks
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=profile.chunk_size,
        chunk_overlap=profile.chunk_overlap
    )
    chunks = splitter.split_documents(documents)

    # Embed and index
    embeddings = HuggingFaceEmbeddings()
    vectorstore = FAISS.from_documents(chunks, embeddings)

    # Create retriever
    retriever = vectorstore.as_retriever(
        search_kwargs={"k": profile.top_k}
    )

    return retriever
```

#### 2.3 Retrieval Method

```python
def _retrieve_documents(self, state: AgentState, query: str) -> List[EvidenceRecord]:
    """Retrieve relevant documents for query.

    Args:
        state: Current agent state
        query: Search query from router

    Returns:
        List of EvidenceRecord with raw text and metadata
    """
    if not hasattr(self, '_retriever'):
        rag_config = self.config.get("rag", {})
        profile = RAGProfile(**rag_config)
        self._retriever = self._build_index(profile)

    # Retrieve candidate documents
    docs = self._retriever.get_relevant_documents(query)

    # Convert to EvidenceRecord format
    records = []
    for doc in docs:
        record = EvidenceRecord(
            source_uri=doc.metadata.get("source", "unknown"),
            raw_text=doc.page_content,
            relevance_score=doc.metadata.get("score", 0.0),
            is_relevant=True,  # Will be refined by evidence gate
            reasons=[]
        )
        records.append(record)

    return records
```

### Step 3: Evidence Gate

**Scope**: Relevance grading, reranking, and context compression

#### 3.1 Evidence Grading

```python
def _grade_evidence(self, state: AgentState, records: List[EvidenceRecord]) -> List[EvidenceRecord]:
    """Grade retrieved documents for relevance.

    Uses LLM to evaluate each document:
    - Is it relevant to the query?
    - What is the relevance score (0-1)?
    - Why is it relevant/irrelevant?

    Args:
        state: Current agent state
        records: Retrieved evidence records

    Returns:
        Graded and filtered evidence records
    """
    graded = []

    for record in records:
        # Build grading prompt
        conversation = [
            SystemMessage(content="Grade document relevance for workflow planning"),
            HumanMessage(content=f"Query: {state.get('user_input')}"),
            HumanMessage(content=f"Document: {record.raw_text[:1000]}")  # Truncate
        ]

        # LLM grading
        class GradeResult(BaseModel):
            is_relevant: bool
            relevance_score: float = Field(ge=0.0, le=1.0)
            reasons: List[str]

        grade = self._invoke_structured_llm(GradeResult, conversation)

        if grade.is_relevant:
            record.is_relevant = True
            record.relevance_score = grade.relevance_score
            record.reasons = grade.reasons
            graded.append(record)

    return graded
```

#### 3.2 Context Compression

```python
def _compress_context(self, state: AgentState, records: List[EvidenceRecord]) -> str:
    """Compress evidence records into curated context for plan generation.

    Uses LLM to:
    - Summarize key facts from each document
    - Identify relevant parameters or constraints
    - Format as compact briefing (300-600 tokens)
    - Add inline citations [#1], [#2], etc.

    Args:
        state: Current agent state
        records: Graded evidence records

    Returns:
        Compressed context string with citations
    """
    # Build context from top-ranked documents
    evidence_text = "\n\n".join([
        f"[Document {i+1}]\nSource: {rec.source_uri}\n{rec.raw_text}"
        for i, rec in enumerate(records[:6])  # Top 6 docs
    ])

    conversation = [
        SystemMessage(content=(
            "Summarize evidence for workflow planning. "
            "Extract facts, constraints, and parameter recommendations. "
            "Use inline citations [#1], [#2] to reference documents. "
            "Target length: 300-600 tokens."
        )),
        HumanMessage(content=evidence_text)
    ]

    curated_context = self._invoke_structured_llm(str, conversation)

    return curated_context
```

#### 3.3 Evidence Gate Flow

```python
def _evidence_gate(self, state: AgentState, records: List[EvidenceRecord]) -> GateResult:
    """Evaluate evidence quality and decide success/retry/failure.

    Args:
        state: Current agent state
        records: Retrieved evidence records

    Returns:
        GateResult with outcome and optional curated context or retry query
    """
    # Grade relevance
    graded = self._grade_evidence(state, records)

    # Check if we have sufficient quality evidence
    if not graded:
        if state["retrieval_attempts"] < state["max_retrievals"]:
            # Retry with rewritten query
            retry_query = self._rewrite_query(state)
            return GateResult(
                outcome="retry",
                retry_query=retry_query,
                reasons=["No relevant documents found"]
            )
        else:
            return GateResult(
                outcome="failure",
                reasons=["Exhausted retries, no quality evidence"]
            )

    # Compress and curate context
    curated_context = self._compress_context(state, graded)

    return GateResult(
        outcome="success",
        curated_context=curated_context,
        accepted=graded,
        reasons=["Sufficient evidence collected"]
    )
```

### Step 4: Evidence Storage

**Scope**: Database persistence for reusability and auditing

#### 4.1 Extend QEOutputStore Pattern

**Create** `mcp_tools/evidence_store.py`:

```python
"""Evidence storage for RAG retrieval tracking."""

import sqlite3
import json
from pathlib import Path
from typing import List, Optional
from datetime import datetime

class EvidenceStore:
    """Store and query retrieved evidence for RAG pipeline."""

    def __init__(self, db_path: Optional[str] = None):
        """Initialize evidence store.

        Args:
            db_path: Path to SQLite database (default: workspace/.store/evidence.db)
        """
        if db_path is None:
            workspace = os.environ.get('AGENT_WORKSPACE', './workspace')
            db_path = Path(workspace) / ".store" / "evidence.db"

        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)

        self._init_db()

    def _init_db(self):
        """Create tables if not exist."""
        with sqlite3.connect(self.db_path) as conn:
            conn.execute("""
                CREATE TABLE IF NOT EXISTS evidence_keys (
                    evidence_id TEXT PRIMARY KEY,
                    source_uri TEXT NOT NULL,
                    source_type TEXT NOT NULL,
                    doc_hash TEXT NOT NULL,
                    chunk_id TEXT NOT NULL,
                    retrieved_at TEXT NOT NULL,
                    retrieval_query TEXT NOT NULL,
                    retriever_score REAL
                )
            """)

            conn.execute("""
                CREATE TABLE IF NOT EXISTS evidence_summaries (
                    evidence_id TEXT PRIMARY KEY,
                    summary TEXT,
                    salient_entities TEXT,  -- JSON array
                    key_facts TEXT,  -- JSON array
                    quality_grade REAL,
                    relevance_grade REAL,
                    FOREIGN KEY (evidence_id) REFERENCES evidence_keys(evidence_id)
                )
            """)

            conn.execute("""
                CREATE TABLE IF NOT EXISTS evidence_raw (
                    evidence_id TEXT PRIMARY KEY,
                    raw_text TEXT NOT NULL,
                    compressed_text TEXT,
                    metadata TEXT,  -- JSON dict
                    FOREIGN KEY (evidence_id) REFERENCES evidence_keys(evidence_id)
                )
            """)

    def save_evidence(self, record: EvidenceRecord, query: str):
        """Save evidence record to database."""
        evidence_id = str(uuid4())
        timestamp = datetime.utcnow().isoformat()

        with sqlite3.connect(self.db_path) as conn:
            # Save key
            conn.execute("""
                INSERT INTO evidence_keys VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """, (
                evidence_id,
                record.source_uri,
                "web" if record.source_uri.startswith("http") else "local",
                hashlib.sha256(record.raw_text.encode()).hexdigest(),
                "",  # chunk_id
                timestamp,
                query,
                record.relevance_score
            ))

            # Save raw text
            conn.execute("""
                INSERT INTO evidence_raw VALUES (?, ?, ?, ?)
            """, (
                evidence_id,
                record.raw_text,
                record.compressed_text,
                json.dumps({})
            ))

    def query_evidence(self, filters: dict) -> List[dict]:
        """Query stored evidence with filters."""
        # Implementation for retrieval history queries
        pass
```

### Step 5: Integration Test

**Test file**: `tests/test_plan_rag_retrieval.py`

```python
@pytest.mark.asyncio
async def test_plan_query_route_with_rag(temp_workspace):
    """Test RAG retrieval flow with real reference document."""

    # Setup: Create reference directory with QE docs
    ref_dir = temp_workspace / "references"
    ref_dir.mkdir()

    # Download INPUT_PW.html
    # ... download logic ...

    # Configure RAG
    config = {
        "rag": {
            "reference_dir": str(ref_dir),
            "reference_urls": ["https://www.quantum-espresso.org/Doc/INPUT_PW.html"]
        }
    }

    # User input that should trigger query
    user_input = "What is the recommended k-point density for MoS2 monolayer calculations?"

    # Execute and verify RAG retrieval
    # ... test implementation ...
```

---

## Success Criteria

### Step 0 Checklist
- [ ] 8 old test files removed from `tests/` directory
- [ ] No test failures due to missing files

### Step 1 Checklist

**Schema**:
- [ ] `RouterResult` defined in `agent/schemas.py`
- [ ] `ClarifyResult` defined in `agent/schemas.py`
- [ ] Pydantic validation works (min/max items, field descriptions)

**State**:
- [ ] `last_router` field added to `AgentState`
- [ ] `retrieval_attempts`, `max_retrievals` fields added
- [ ] `create_initial_state()` initializes new fields

**PlanNode**:
- [ ] `execute()` implements routing logic
- [ ] `_route_request()` calls LLM and returns `RouterResult`
- [ ] `_handle_clarify()` generates questions and prepares interrupt
- [ ] `_generate_plan_with_context()` works (renamed from existing logic)
- [ ] `_format_clarify_questions()` formats UI display

**GateNode**:
- [ ] `execute()` handles `await_clarification` phase_step
- [ ] `_get_options()` returns clarification options
- [ ] `_route()` handles clarification actions (proceed, refine, quit)

**Configuration**:
- [ ] `routing_prompt` added to `llm_config.yaml`
- [ ] `clarify_prompt` added to `llm_config.yaml`

**Tests**:
- [ ] `test_plan_router_clarify.py` created
- [ ] Test case 1 passes (clear input → direct plan)
- [ ] Test case 2 passes (ambiguous input → clarify → plan)
- [ ] Test case 3 passes (skip clarification)

**Manual Testing**:
- [ ] CLI correctly routes clear inputs to plan
- [ ] CLI correctly routes ambiguous inputs to clarification
- [ ] Clarification Q&A flow works end-to-end
- [ ] Session log captures routing decisions

### Step 2+ Checklist (Future)
- [ ] RAG profile configuration
- [ ] Document indexing pipeline
- [ ] Retrieval method with embedding search
- [ ] Evidence gate with grading and compression
- [ ] Evidence database schema
- [ ] Query rewriting for retries
- [ ] Integration tests with real reference documents

---

## References

### Original Documents
- **plan_RAG.md**: Original RAG proposal with flowchart and schemas
- **CLAUDE.md**: Project architecture and development philosophy

### LangChain Documentation
- [RAG Tutorial](https://python.langchain.com/docs/tutorials/rag/)
- [Contextual Compression Retriever](https://python.langchain.com/docs/how_to/contextual_compression/)
- [MultiQueryRetriever](https://python.langchain.com/docs/how_to/MultiQueryRetriever/)

### LangGraph Patterns
- [Interrupt and Resume](https://langchain-ai.github.io/langgraph/how-tos/human_in_the_loop/wait-user-input/)
- [State Reducers](https://langchain-ai.github.io/langgraph/concepts/low_level/#reducers)
- [Conditional Edges](https://langchain-ai.github.io/langgraph/concepts/low_level/#conditional-edges)

### Implementation Examples
- **agent/nodes.py**: BaseNode pattern, tool approval flow
- **agent/state.py**: AgentState schema, reducers
- **tests/test_real_llm_plan_db.py**: SQLite persistence pattern

---

## Appendices

### A. Routing Decision Tree

```
User Input
    |
    v
_route_request()  ← ── ── ── ── ── ── ── ── ┐ (LOOP BACK)
    |                                        │
    +--> RouterResult.decision = "plan"     │
    |    └─> _generate_plan_with_context()  │
    |        └─> phase_step = "finalize"    │
    |            └─> END (phase transition)  │
    |                                        │
    +--> RouterResult.decision = "clarify"  │
    |    └─> _handle_clarify()              │
    |        └─> phase_step = "await_clarification"
    |            └─> GateNode interrupt      │
    |                |                       │
    |                +--> User provides answers
    |                |    └─> phase_step = None
    |                |        └─> ── ── ── ──┘ (ROUTE AGAIN)
    |                |
    |                +--> User presses Enter (skip)
    |                     └─> phase_step = None
    |                         └─> ── ── ── ──┘ (ROUTE AGAIN)
    |
    +--> RouterResult.decision = "query" (Step 2+)
         └─> _handle_query()
             └─> RAG retrieval loop
                 └─> _evidence_gate()
                     |
                     +--> GateResult.outcome = "success"
                     |    └─> Add curated_context to messages
                     |        └─> ── ── ── ──┘ (ROUTE AGAIN)
                     |
                     +--> GateResult.outcome = "retry"
                     |    └─> Increment retrieval_attempts
                     |        └─> Loop with rewritten query
                     |
                     +--> GateResult.outcome = "failure"
                          └─> Add failure notice to messages
                              └─> ── ── ── ──┘ (ROUTE AGAIN)
```

**Critical Insight**: The router is called **multiple times** during a single plan generation session:
1. Initial user input → route
2. After clarification answers → route again
3. After RAG success/failure → route again

This matches the original flowchart where clarification (D) and RAG success (F) loop back to Router (B).

### B. Message Flow Example

**Scenario**: Ambiguous input → Clarify → Answer → **Route Again** → Plan

```
1. User Input (local_messages)
   HumanMessage("I want to do a calculation of MoS2")

2. First Router Call
   RouterResult(decision="clarify", reasons=["Missing calculation type", "No structure source"])

3. Clarification Questions (ui_response, interrupt triggered)
   "Need More Information

   Your request is missing critical details.

   Please Clarify:
   1. What type of calculation? (scf, relax, bands, etc.)
   2. Where is the MoS2 structure from? (Materials Project ID or local file)
   3. What computational method? (PBE, LDA, HSE06?)
   4. What analysis do you need? (energy, band structure, DOS?)"

4. User Answers (added to local_messages by GateNode)
   HumanMessage("1. SCF calculation\n2. Materials Project mp-1018809\n3. PBE functional\n4. Just ground state energy")

   local_messages now contains BOTH original input AND answers

5. **Second Router Call** (after interrupt resolution)
   Router sees both messages, re-evaluates
   RouterResult(decision="plan", reasons=["Sufficient details provided", "Clear calc type and structure source"])

6. Plan Generation (with full context)
   global_messages + local_messages → LLM structured output → PlanAnalysis

7. Plan Output (ui_response)
   "Analysis: User requests single-point SCF calculation for MoS2 monolayer...
   Workflow: scf
   Materials: MoS2
   Confidence: 95%"
```

**Key Point**: The router is called **twice** in this scenario - once before clarification, once after. The second call sees all context and makes an informed decision.

### C. Configuration Template

**profiles/rag_config.yaml** (for Step 2+):

```yaml
rag:
  # Local reference directory (PDFs, Markdown, text files)
  reference_dir: "./references"

  # URLs to crawl for additional content
  reference_urls:
    - "https://www.quantum-espresso.org/Doc/INPUT_PW.html"
    - "https://github.com/QEF/q-e/wiki"

  # Chunking parameters
  chunk_size: 1000  # Characters per chunk
  chunk_overlap: 150  # Overlap to preserve context

  # Retrieval parameters
  top_k: 8  # Initial candidates from vector search
  compress_k: 6  # After compression

  # Vector store backend
  vectorstore: "faiss"  # Options: faiss, chroma, pgvector

  # Retry loop control
  max_retrievals: 3  # Maximum query-retrieval cycles

  # Quality thresholds
  min_relevance_score: 0.5  # Minimum to accept document
  min_documents: 2  # Minimum accepted docs to proceed
```

---

## Revision History

### Version 2.1 (Current)

**Key Corrections Based on Review**:

1. **Removed post-clarify bypass**: Original v2.0 had `phase_step = "post_clarify"` that directly called `_generate_plan_with_context()`, bypassing the router. **Corrected**: After clarification, we clear to `phase_step = None` and route again.

2. **Restored original flowchart**: v2.0 had an overly complex flowchart with implementation details. **Corrected**: Using original clean flowchart from plan_RAG.md that shows logical flow (clarification loops back to Router, not to Plan).

3. **Clarified interrupt mechanism**: v2.0 was unclear about `await_clarification` usage. **Corrected**: We DO use it as an interrupt trigger, but it doesn't change control flow - after interrupt, we route again normally.

4. **Simplified architecture section**: v2.0 duplicated CLAUDE.md content. **Corrected**: Minimal section referencing CLAUDE.md for full details.

**Design Principle Reinforced**: The router is the **single source of truth** for deciding next steps. All paths (clarification, RAG, direct input) go through the router for evaluation. No shortcuts or bypasses.

---

**Document Version**: 2.1
**Last Updated**: 2025-01-XX
**Status**: Step 0-1 Ready for Implementation (Router-Centric Design)
**Next Steps**: Execute Step 0 cleanup, then implement Step 1 routing/clarify logic
