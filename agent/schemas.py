"""
Pydantic schemas for structured LLM outputs.
"""
from typing import List, Optional, Literal
from pydantic import BaseModel, Field, constr


# Define supported QE engines as Literal type
Engine = Literal["pw.scf", "pw.nscf", "pw.relax", "pw.vc-relax", "pw.bands", "pw.md"]


class MetaInfo(BaseModel):
    """Metadata for workflow identification and versioning."""
    id: str = Field(description="Unique identifier for this workflow (e.g. 'Si-exp-001')")
    version: int = Field(default=1, description="Version number")


class Resources(BaseModel):
    """Minimal HPC resource requirements for a task."""
    nodes: int = Field(default=1, description="Number of compute nodes")
    ntasks_per_node: int = Field(default=48, description="MPI tasks per node")
    time: str = Field(default="02:00:00", description="Wall time limit (HH:MM:SS or D-HH:MM:SS)")


class Task(BaseModel):
    """Individual calculation task within workflow topology."""
    id: str = Field(description="Unique task identifier (e.g. 'scf-mos2', 'rlx-1', 'bands-hse')")
    engine: Engine = Field(description="QE operation token in the form '<executable>.<calculation>' (e.g., pw.scf means use pw.x with calculation type 'scf)")
    depends_on: Optional[List[str]] = Field(
        default=None, 
        description="List of task IDs that must complete before this task can run"
    )
    resources: Resources = Field(
        default_factory=Resources,
        description="Computational requirements for this task"
    )


class Topology(BaseModel):
    """Workflow topology defining task dependencies and execution order."""
    tasks: List[Task] = Field(description="List of calculation tasks with unique IDs (e.g., tasks: [{id: 'rlx', engine: 'pw.x', depends_on: null}, {id: 'scf', engine: 'pw.x', depends_on: ['rlx']}, {id: 'nscf', engine: 'pw.x', depends_on: ['scf']}")


class Materials(BaseModel):
    """Material specification for calculations."""
    name: str = Field(description="Material name (e.g. 'silicon', 'MoS2')")
    structure_from: Literal["materials_project", "from_file", "fallback"] = Field(
        description="Source of structure data: 'materials_project' (download from MP), 'from_file' (read local file), 'fallback' (let LLM decide)"
    )
    structure_path: Optional[str] = Field(
        default=None,
        description="Path to structure file when structure_from='from_file' (e.g., 'structures/MoS2.cif')"
    )
    material_id: Optional[str] = Field(
        default=None,
        description="Materials Project ID when structure_from='materials_project' (e.g., 'mp-1018809')"
    )


class PPPath(BaseModel):
    """Pseudopotential directory specification."""
    path: str = Field(description="Path to directory containing pseudopotential files")
    description: str = Field(description="Brief description (e.g., 'soc', 'pbe', 'oncv')")


class WorkflowPlan(BaseModel):
    """Structured workflow plan controlling the entire agent lifecycle."""
    meta: MetaInfo = Field(description="Workflow metadata and identification")
    objectives: List[str] = Field(description="Crisp end-goals. One objective per list item.")
    topology: Topology = Field(description="Tasks topology for user's end goals")
    materials: List[Materials] = Field(description="List of material and structure specifications")
    pp_paths: Optional[List[PPPath]] = Field(
        default=None,
        description="List of pseudopotential directories with descriptions"
    )
    directives: str = Field(
        description="Compact free-text calculation guidance. Keep token-light (1–6 short lines). (e.g. 'Compare PBE vs LDA. Also run HSE06 (0.25 EXX). Turn SOC off. k_spacing <= 0.02 Ang-1. NBANDS ≈ 1.4x filled.')"
    )


class PlanAnalysis(BaseModel):
    """LLM analysis of user request for workflow plan extraction."""

    analysis: str = Field(description="Brief summary of the user's goal and the scientific/technical intent (2–4 sentences")
    plan: WorkflowPlan = Field(description="Extracted workflow plan")
    confidence: float = Field(
        ge=0.0, le=1.0,
        description="Confidence in the plan extraction (0-1)"
    )
    questions: Optional[List[str]] = Field(
        default=None,
        description="Clarifying questions if the request is ambiguous"
    )


class TransitionAdvice(BaseModel):
    """Deterministic routing signal for the graph"""
    suggested_phase: Literal["PLAN", "PREPARE", "POSTRUN", "ARCHIVE", "STAY"] = Field(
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
    upcoming_work: List[str] = Field(
        description=(
            "Free-form next steps (≤140 chars) to support pause/resume and user-owned submissions. "
            "May include deps, user actions, and success cues; order by execution; 0–7 lines. Example: "
            "'USER: submit rlx; then wait for pwscf.xml; proceed to SCF emit'"
        )
    )
    transition_advice: TransitionAdvice = Field(
        description="Routing decision and rationale for the next phase"
    )
    notes: constr(max_length=300) = Field(
        description=("Optional short remarks or uncertainties (e.g., 'kpath not chosen; need user input'). "
                     "Leave empty if not needed.")
    )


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
        min_length=1,
        max_length=3
    )

    immediate_query: Optional[str] = Field(
        default=None,
        description=(
            "The **single, most important query** to execute *now*. "
            "This field is **required** if decision='query' and must be 'None' otherwise."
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

    Generated when RouterResult.decision == 'clarify'.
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
    "make_input", "read_structure", "scan_pseudopotentials",
    "search_materials_project", "emit_single", "fs_taskspace",
    "python_exec_structure", "collect_xml_outputs",
    "query_qe_outputs", "python_exec_plot"
]


class ActItem(BaseModel):
    """One tool call to execute in this batch (no params here)."""
    tool_name: ToolName = Field(description="Exact tool name to call")
    reason: Optional[str] = Field(
        default=None,
        description="≤12 words: why this tool is in the current safe batch"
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


class ToolSelectionReAct(BaseModel):
    """
    ReAct-style selection:
    - thought: deliberate reasoning
    - act: the largest safe batch of tool calls to execute now (can run in parallel)
    - deferred: tools deliberately postponed with explicit dependencies
    """
    thought: str = Field(description="Deliberate reasoning: goal, current facts, safe-batch check")
    act: List[ActItem] = Field(default_factory=list, description="List of tools to run now (can execute in parallel)")
    deferred: List[DeferredItem] = Field(default_factory=list, description="Tools to run later with reasons")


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


class EvidenceSummaries(BaseModel):
    """LLM-generated summaries for RAG evidence."""

    per_chunk_summaries: List[str] = Field(
        description="One-line summary for each chunk (<=120 chars), in order"
    )

    collective_summary: str = Field(
        description="2-3 sentence synthesis across all chunks"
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