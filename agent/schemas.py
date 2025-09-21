"""
Pydantic schemas for structured LLM outputs.
"""
from typing import List, Optional, Literal
from pydantic import BaseModel, Field


# Define supported QE engines as Literal type
Engine = Literal["pw.x", "ph.x", "epw.x", "pp.x", "bands.x", "dos.x", "projwfc.x", "hp.x"]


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
    engine: Engine = Field(description="QE executable to use for this task")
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
    objectives: List[str] = Field(description="Crisp objectives that reflect the user's end goals; seperated by ';'")
    topology: Topology = Field(description="Tasks topology for user's end goals")
    materials: List[Materials] = Field(description="List of material and structure specifications")
    pp_paths: Optional[List[PPPath]] = Field(
        default=None,
        description="List of pseudopotential directories with descriptions"
    )
    directives: str = Field(
        description="Free-text instructions for calculations with minimal tokens (e.g. 'Compare PBE vs LDA. Also run HSE06 (0.25 EXX). Turn SOC off. k_spacing <= 0.02 Ang-1. NBANDS ≈ 1.4x filled.')"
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
    """Phase transition recommendation."""
    suggested_phase: Literal["PLAN", "PREPARE", "POSTRUN", "ARCHIVE", "STAY"] = Field(
        description="Bounded choices map cleanly to gate options"
    )
    rationale: str = Field(
        description="Brief explanation of transition recommendation"
    )


class PhaseSummary(BaseModel):
    """Structured summary for inter-phase consistency."""
    headline: str = Field(
        description="1 short line summarizing this phase outcome (<= 120 chars)"
    )
    new_artifacts: List[str] = Field(
        description="Up to 5 one-liners for outputs produced in this phase"
    )
    phase_status: str = Field(
        description="1-2 sentences on progress vs objectives"
    )
    upcoming_work: List[str] = Field(
        description="Up to 5 concrete next actions; include prerequisites and up to 3 blockers or unknowns"
    )
    transition_advice: TransitionAdvice = Field(
        description="Where to transition next with rationale"
    )