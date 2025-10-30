"""
Pydantic schemas for structured LLM outputs.
"""
from typing import List, Optional, Literal
from pydantic import BaseModel, Field


class Materials(BaseModel):
    """Material specification for calculations."""
    name: str = Field(description="Material name (e.g. 'silicon', 'MoS2')")
    structure_from: Literal["materials_project", "from_file", "fallback"] = Field(
        description="Source of structure data: 'materials_project' (with material_id), 'from_file' (with structure_path), or 'fallback' (programmatic generation)"
    )
    structure_path: Optional[str] = Field(
        default=None,
        description="Path to structure file (if structure_from='from_file')"
    )
    material_id: Optional[str] = Field(
        default=None,
        description="Materials Project ID (if structure_from='materials_project')"
    )


class Task(BaseModel):
    """A single, generalized computational task."""
    id: str = Field(
        description="Unique task identifier (e.g., '1-relax', '2-scf', '3-bands')"
    )
    software: Literal["QuantumESPRESSO", "VASP", "LAMMPS"] = Field(
        description="Simulation package to use."
    )
    task_type: str = Field(
        description="Type of calculation (e.g., 'relax', 'scf', 'bands', 'md-nve', 'phonon')"
    )
    necessity: str = Field(
        description="Describe this task and how it contributes to the final target"
    )


class DeferredTask(BaseModel):
    """A deferred computational task with dependency tracking."""
    id: str = Field(
        description="Unique task identifier (e.g., '2-scf', '3-bands')"
    )
    depends_on: List[str] = Field(
        description="List of task IDs that must complete before this task can run"
    )
    necessity: str = Field(
        description="Describe this task and how it contributes to the final target"
    )


class ComputationalPlan(BaseModel):
    """
    A high-level computational plan defining the immediate next step
    and a blueprint for future tasks.
    """
    analysis: str = Field(
        description="Brief summary of the user's scientific goal and key constraints"
    )
    final_target: str = Field(
        description="One-sentence summary of the user's ultimate scientific objective for this project"
    )
    materials: List[Materials] = Field(
        description="List of material and structure specifications for the workflow"
    )
    immediate_task: Task = Field(
        description="The single, next calculation task to be prepared and executed."
    )
    deferred_tasks: List[DeferredTask] = Field(
        description="A list of all subsequent tasks that will be run in the future."
    )
    task_specifications: str = Field(
        description=(
            "A detailed, structured list (< 5000 chars) of ALL specific user requirements and "
            "derived parameters needed for the 'prepare' phase. This field is the "
            "'single source of truth' for input generation. It MUST capture every "
            "concrete detail from the user's request. "
        )
    )
    general_guidance: str = Field(
        description=(
            "Compact, high-level advice or *inferred* best practices for the calculation. (< 1000 chars)"
            "This guides the *setup* but does not list hard constraints. "
            "e.g. 'Use a time step of ~1 fs.' or 'Ensure k-point convergence.'"
        )
    )


class TransitionAdvice(BaseModel):
    """Deterministic routing signal for the graph"""
    suggested_phase: Literal["PLAN", "PREPARE", "STAY"] = Field(
        description="Phase to transition to now"
    )
    rationale: str = Field(
        description="<= 2 concise sentences grounded in observed results and the global objectives"
    )


class PhaseSummary(BaseModel):
    """Compact, deterministic handoff snapshot at a phase boundary.
    Avoids duplicating artifact bookkeeping (owned by tools / runtime)."""
    work_done: List[str] = Field(
        description=(
            "Free-form, concise lines (≤120 chars) describing what changed this phase. "
            "Prefer including task_id or phase tag, action, status, and key refs. "
            "One fact per line; 0–10 lines. Example: "
            "'rlx: inputs emitted; status=ok; refs=pp_map,structure'"
        )
    )
    notes: str = Field(
        description=("Optional remarks or uncertainties (e.g., 'kpath not chosen; need user input'). "
                     "Leave empty if not needed.")
    )


class RouterResult(BaseModel):
    """LLM decision for routing user request to appropriate handling path.

    Used by PlanNode to determine whether to:
    - Generate plan directly (clear input)
    - Ask clarifying questions (ambiguous input)
    - Retrieve domain knowledge via RAG (needs external info)
    """
    decision: Literal["generate_plan", "ask_user", "ask_references"] = Field(
        description=(
            "Routing decision:\n"
            "- 'generate_plan': User intent is clear, sufficient details for plan generation\n"
            "- 'ask_user': User input is ambiguous or missing critical information\n"
            "- 'ask_references': Request requires looking up latest info, best practices, or examples"
        )
    )

    reasons: List[str] = Field(
        description="1-3 concise reasons justifying this routing decision",
        min_length=1,
        max_length=3
    )

    immediate_query: Optional[str] = Field(
        default=None,
        description=(
            "The **single, most important query** to execute *now*. "
            "This field is **required** if decision='ask_references' and must be 'None' otherwise."
        )
    )

    deferred_queries: List[str] = Field(
        default=[],
        description=(
            "A list of *other* relevant follow-up questions to ask in the *future*, "
            "after 'immediate_query' is answered. Use this to break down complex "
            "information needs."
        )
    )


class ClarifyResult(BaseModel):
    """Clarifying questions to resolve ambiguous user input.

    Generated when RouterResult.decision == 'ask_user'.
    Questions should be specific, actionable, and focused on information
    needed to generate a complete workflow plan.
    """
    questions: List[str] = Field(
        description=(
            "1-5 specific questions to resolve ambiguity. "
            "Focus on: calculation type, material/structure source, "
            "computational parameters, expected outputs. "
            "Avoid yes/no questions; make them actionable."
        ),
        min_length=1,
        max_length=5
    )
    context: str = Field(
        description=(
            "Brief summary of what is unclear or missing from user input (1-2 sentences). "
            "Helps user understand why clarification is needed."
        )
    )


# Define constrained tool names (all possible tools across all phases)
ToolName = Literal[
    "python_exec_make_input", "read_files", "scan_pseudopotentials",
    "search_materials_project", "make_jobscript", "fs_taskspace",
    "python_exec_save_structure", "finish_phase"
]


class ActItem(BaseModel):
    """One tool call to execute in this batch (no params here)."""
    tool_name: ToolName = Field(description="Exact tool name to call")
    reason: Optional[str] = Field(
        default=None,
        description="≤12 words: why this tool is in the current safe batch"
    )
    evidence_ids: List[str] = Field(
        default=[],
        description="Evidence query IDs (query_id) supporting this tool call"
    )


class DeferredItem(BaseModel):
    """Tools intentionally deferred to later cycles and why."""
    tool_name: ToolName = Field(description="Exact tool name to defer")
    wait_for: List[str] = Field(
        description="Outputs or preconditions needed before this tool can run (e.g., 'structure', 'pp_map', 'inputs', 'taskspace')"
    )
    reason: Optional[str] = Field(
        default=None,
        description="≤12 words: why it's not safe/runnable in this batch"
    )
    evidence_ids: List[str] = Field(
        default=[],
        description="Evidence query IDs (query_id) supporting this tool call"
    )


class ToolSelectionReAct(BaseModel):
    """
    ReAct-style selection:
    - thought: deliberate reasoning
    - act: single tool to execute now (mandatory - use 'finish_phase' to end phase)
    - deferred: tools deliberately postponed with explicit dependencies
    """
    thought: str = Field(description="Deliberate reasoning: goal, current facts, next tool selection")
    act: ActItem = Field(description="Single tool to execute now (use 'finish_phase' when all tasks complete)")
    deferred: List[DeferredItem] = Field(default_factory=list, description="Tools to run later with reasons")


class ReflectionResult(BaseModel):
    """LLM reflection on tool execution failure.

    Generated when a tool call fails during execution.
    Analyzes the failure and proposes corrective action for retry.
    """
    failure_analysis: str = Field(
        description="Concise explanation of why the previous action failed"
    )
    correction_directive: str = Field(
        description="Brief guidance or a specific directive for the next action. This should be a high-level instruction."
    )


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
    summary_text: str = Field(description="LLM-generated one-line summary (<=120 chars)")
    raw_text: str = Field(description="Full chunk text")


class EvidenceSummary(BaseModel):
    """LLM-generated summary for RAG evidence."""

    collective_summary: str = Field(
        description="2-20 sentences synthesis across all chunks"
    )

    has_relevant_info: bool = Field(
        description="True if retrieved chunks contain information relevant to the query, False if all chunks are irrelevant"
    )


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