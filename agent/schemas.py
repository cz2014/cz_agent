"""
Pydantic schemas for structured LLM outputs.
"""
from typing import Dict, Any, List, Optional, Literal, Union
from pydantic import BaseModel, Field


class QEParameters(BaseModel):
    """Parameters for Quantum ESPRESSO calculations."""
    ecutwfc: float = Field(default=60.0, description="Kinetic energy cutoff in Ry")
    k_grid: List[int] = Field(default=[12, 12, 1], description="k-point grid")
    xc_functional: str = Field(default="pbe", description="Exchange-correlation functional")
    smearing: Optional[str] = Field(default=None, description="Smearing method")
    degauss: Optional[float] = Field(default=None, description="Smearing parameter")


class QEResources(BaseModel):
    """HPC resource requirements."""
    nodes: int = Field(default=1, description="Number of compute nodes")
    ntasks_per_node: int = Field(default=48, description="Tasks per node")
    time: str = Field(default="02:00:00", description="Wall time limit")
    partition: Optional[str] = Field(default=None, description="SLURM partition")
    account: Optional[str] = Field(default=None, description="SLURM account")


class QEPlan(BaseModel):
    """Structured plan for QE calculations extracted from user input."""
    
    user_request: str = Field(description="Original user request")
    task: Literal["scf", "relax", "nscf", "bands"] = Field(
        description="Type of QE calculation to perform"
    )
    structure: str = Field(
        description="Material structure identifier (e.g. 'mos2_monolayer', 'si_bulk')"
    )
    parameters: QEParameters = Field(
        default_factory=QEParameters,
        description="QE calculation parameters"
    )
    resources: QEResources = Field(
        default_factory=QEResources, 
        description="HPC resource requirements"
    )
    description: str = Field(
        description="Brief description of what this calculation will accomplish"
    )
    notes: Optional[str] = Field(
        default=None,
        description="Additional notes or considerations"
    )


class ToolCallProposal(BaseModel):
    """Structured tool call proposal."""
    tool: str = Field(description="Name of the tool to execute")
    args: Union[Dict[str, Any], str, List[str]] = Field(description="Arguments to pass to the tool (can be dict, string, or list)")
    justification: str = Field(description="Why this tool call is needed")


class PlanAnalysis(BaseModel):
    """LLM analysis of user request with tool proposals."""
    
    analysis: str = Field(description="Analysis of the user's computational request")
    plan: QEPlan = Field(description="Extracted calculation plan")
    tool_proposals: List[ToolCallProposal] = Field(
        description="Proposed tool calls to execute the plan"
    )
    confidence: float = Field(
        ge=0.0, le=1.0,
        description="Confidence in the plan extraction (0-1)"
    )
    questions: Optional[List[str]] = Field(
        default=None,
        description="Clarifying questions if the request is ambiguous"
    )