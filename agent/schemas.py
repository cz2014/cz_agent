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


class Task(BaseModel):
    """Individual calculation task within workflow topology."""
    id: str = Field(description="Unique task identifier (e.g. 'scf-mos2', 'rlx-1', 'bands-hse')")
    engine: Engine = Field(description="QE executable to use for this task")
    depends_on: Optional[List[str]] = Field(
        default=None, 
        description="List of task IDs that must complete before this task can run"
    )


class Topology(BaseModel):
    """Workflow topology defining task dependencies and execution order."""
    tasks: List[Task] = Field(description="List of calculation tasks with unique IDs (e.g., tasks: [{id: 'rlx', engine: 'pw.x', depends_on: null}, {id: 'scf', engine: 'pw.x', depends_on: ['rlx']}, {id: 'nscf', engine: 'pw.x', depends_on: ['scf']}")


class Resources(BaseModel):
    """HPC resource requirements and configuration."""
    nodes: int = Field(default=1, description="Number of compute nodes per task")
    ntasks_per_node: int = Field(default=48, description="Tasks per node")
    time: str = Field(default="02:00:00", description="Wall time limit")


class Materials(BaseModel):
    """Material specification for calculations."""
    name: str = Field(description="Material name (e.g. 'silicon', 'mos2_monolayer')")
    structure: str = Field(description="Structure file name (e.g. 'Si.cif', 'MoS2.vasp')")


class WorkflowPlan(BaseModel):
    """Structured workflow plan controlling the entire agent lifecycle."""
    meta: MetaInfo = Field(description="Workflow metadata and identification")
    objectives: List[str] = Field(description="Crisp objectives that reflect the user's end goals; seperated by ';'")
    topology: Topology = Field(description="Tasks topology for user's end goals")
    resources: Resources = Field(
        default_factory=Resources,
        description="HPC resource requirements"
    )
    materials: Materials = Field(description="Material and structure specifications")
    directives: str = Field(
        description="Compact Free-text instructions for calculations (e.g. 'Compare PBE vs LDA. Also run HSE06 (0.25 EXX). Turn SOC off. k_spacing <= 0.02 Ang-1. NBANDS ≈ 1.4x filled.')"
    )


class PlanAnalysis(BaseModel):
    """LLM analysis of user request for workflow plan extraction."""
    
    analysis: str = Field(description="Brief summary of the user’s goal and the scientific/technical intent (2–4 sentences")
    plan: WorkflowPlan = Field(description="Extracted workflow plan")
    confidence: float = Field(
        ge=0.0, le=1.0,
        description="Confidence in the plan extraction (0-1)"
    )
    questions: Optional[List[str]] = Field(
        default=None,
        description="Clarifying questions if the request is ambiguous"
    )