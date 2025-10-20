This is an excellent set of requirements. You are correct: moving to a more general, step-by-step (immediate/deferred) planning schema is far more flexible and robust.

Here are the revised Pydantic schemas and the new planner prompt, designed to be general-purpose and follow your immediate/deferred task logic.

-----

## 1\. Revised Pydantic Schemas

I've refactored your schemas significantly to meet all your requirements.

  * **Generalized `Task`**: No more `Engine` literal. It now uses `software` and `task_type` strings.
  * **Generalized `model_parameters`**: `pp_paths` is replaced with `model_parameters`, a list of strings.
  * **Immediate/Deferred Plan**: `WorkflowPlan` is now `ComputationalPlan`, which has `immediate_task` and `deferred_tasks` instead of a monolithic `topology`.
  * **Simplified**: `MetaInfo` and `Topology` are removed. The plan's "analysis" is a top-level field.

<!-- end list -->

```python
from typing import List, Literal, Optional
from pydantic import BaseModel, Field

# --- Retained Utility Schemas ---

class Resources(BaseModel):
    """Minimal HPC resource requirements for a task."""
    nodes: int = Field(default=1, description="Number of compute nodes")
    ntasks_per_node: int = Field(default=48, description="MPI tasks per node")
    time: str = Field(default="02:00:00", description="Wall time limit (HH:MM:SS or D-HH:MM:SS)")

class Materials(BaseModel):
    """Material specification for calculations."""
    name: str = Field(description="Material name (e.g. 'silicon', 'MoS2')")
    structure_from: Literal["materials_project", "from_file", "fallback"] = Field(
        description="Source of structure data: 'materials_project', 'from_file', 'fallback'"
    )
    structure_path: Optional[str] = Field(
        default=None,
        description="Path to structure file (if structure_from='from_file')"
    )
    material_id: Optional[str] = Field(
        default=None,
        description="Materials Project ID (if structure_from='materials_project')"
    )

# --- New Generalized Task Schema ---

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
    depends_on: List[str] = Field(
        default=[],
        description="List of task IDs that must complete before this task can run"
    )
    resources: Resources = Field(
        default_factory=Resources,
        description="Computational requirements for this task"
    )

# --- New Top-Level Plan Schema (Immediate/Deferred) ---

class ComputationalPlan(BaseModel):
    """
    A high-level computational plan defining the immediate next step 
    and a blueprint for future tasks.
    """
    analysis: str = Field(
        description="Brief summary of the user's scientific goal and key constraints"
    )
    materials: List[Materials] = Field(
        description="List of material and structure specifications for the workflow"
    )
    immediate_task: Task = Field(
        description="The single, next calculation task to be prepared and executed."
    )
    deferred_tasks: List[Task] = Field(
        description="A list of all subsequent tasks that will be run in the future."
    )
    model_parameters: List[str] = Field(
        default=[],
        description=(
            "List of required model potentials (e.g., 'Use SSSP PBE pseudopotentials', "
            "'Use EAM force field for Al-Cu', 'VASP PBE_54 PAW potentials')"
        )
    )
    directives: str = Field(
        description=(
            "Compact free-text guidance for calculation setup (1-6 short lines). "
            "e.g. 'Compare PBE vs LDA. Use 'gate = .TRUE.'. k_spacing <= 0.02 Ang-1.'"
        )
    )

```

-----

## 2\. Revised Planner Prompt

This prompt is now purely focused on *creating the plan*, assuming the router has already decided that planning is the correct action. It explicitly instructs the LLM on the new immediate/deferred logic.

```prompt
You are an expert computational planning agent. Your role is to analyze the user's request and the provided context (like RAG summaries) to create a high-level computational plan.

Your goal is to define the **next step** (`immediate_task`) and a **blueprint for the future** (`deferred_tasks`).

Based on the full conversation history, populate the fields of the `ComputationalPlan`:

1.  **analysis:** Briefly summarize the user's scientific goal and key constraints.
2.  **materials:** Define the material(s) to be studied and their structure source (e.g., from Materials Project, a local file).
3.  **immediate_task:** Define the *single* calculation task that needs to run *first*. 
    - Assign a clear `id` (e.g., '1-relax').
    - Specify the `software` (e.g., 'QuantumESPRESSO', 'VASP') and `task_type` (e.g., 'relax', 'scf').
    - This first task should have an empty `depends_on` list.
4.  **deferred_tasks:** Decompose the *rest* of the workflow into a list of subsequent tasks.
    - Each must have a unique `id`, `software`, and `task_type`.
    - Each must have a `depends_on` list pointing to the ID of its prerequisite(s) (e.g., `['1-relax']`).
5.  **model_parameters:** Specify the type of potentials required (e.g., "SSSP PBE pseudopotentials", "EAM force field for Al", "VASP PBE_54 PAW").
6.  **directives:** Record compact, free-text guidance for calculation setup (1-6 short lines). Examples: "Compare PBE vs LDA", "Use 'gate = .TRUE.' with zgate=0.5", "k_spacing <= 0.02 Ang-1".
```