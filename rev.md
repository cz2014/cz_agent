# Section A: Introduction of tool function design

Here are the final schema definitions, the design principles, and the Python tool definitions with detailed docstrings.

-----

## Final Pydantic Schemas

```python
from pydantic import BaseModel, Field
from typing import Literal, Dict, Any, List, Optional

class InputCard(BaseModel):
    """A single 'card' or named block of multi-line text data for an input file."""
    name: str = Field(
        ...,
        description="The exact name of the card/block (e.g., 'ATOMIC_POSITIONS', 'PAO.Basis', 'commands')."
    )
    option: Optional[str] = Field(
        None,
        description="An optional setting for the card (e.g., 'crystal' for QE, 'Monkhorst-Pack' for VASP)."
    )
    data: str = Field(
        ...,
        description="The multi-line, formatted text block for the card (e.g., coordinates, k-points, script commands)."
    )

class MakeInputSchema(BaseModel):
    """
    Generates all structured parameters for a single simulation input file.

    This tool's job is to translate the high-level plan into the specific,
    structured inputs required by the simulation software.
    """
    task_id: str = Field(
        ...,
        description="The unique ID of the task this input is for (e.g., '1-scf-gated')."
    )
    software: Literal["QuantumESPRESSO", "VASP", "LAMMPS"] = Field(
        ...,
        description="The simulation package this file is for. This choice dictates the required structure of namelists and cards."
    )
    namelists: Dict[str, Dict[str, Any]] = Field(
        default_factory=dict,
        description="Key-value parameters, nested by section. The structure is software-dependent."
    )
    cards: List[InputCard] = Field(
        default_factory=list,
        description="A list of all data 'cards' or blocks required by the input."
    )

class MakeJobscriptSchema(BaseModel):
    """
    Generates the text content for a job submission script (e.g., SLURM).
    
    You must infer all resource requirements (nodes, time, etc.) from the
    ComputationalPlan and create a complete, valid jobscript.
    """
    task_id: str = Field(
        ...,
        description="The unique ID of the task this jobscript is for (e.g., '1-scf-gated')."
    )
    filename: str = Field(
        "run.slurm",
        description="The name of the jobscript file to be written."
    )
    file_str: str = Field(
        ...,
        description="The complete, multi-line text content of the jobscript."
    )
```

-----

## Design Principles

Here’s why these tools are designed this way:

  * **`MakeInputSchema` (Structured):** This tool is designed to be **reliable**. Asking an LLM to generate a raw `file_str` for a complex Quantum ESPRESSO or Siesta input is **highly error-prone**. The LLM will make subtle syntax mistakes (like `gate = .T.` or forgetting a comma).

      * **Our Solution:** We make the LLM do what it's good at: **reasoning and structured data generation (JSON/dict)**. The `namelists` (for key-value pairs) and `cards` (for text blocks) format is a "structured hybrid" that is flexible enough for all simulation codes. This makes the LLM an *inference engine*, not a *template engine*. The (unseen) Python code will then safely build the final file, guaranteeing correct syntax.

  * **`MakeJobscriptSchema` (Unstructured):** This tool is designed for **simplicity**. Job scripts (like SLURM) are simple text and don't have complex, nested syntax.

      * **Our Solution:** Asking the LLM for the `file_str` is **safe and efficient here**. The LLM can easily generate a complete, multi-line script from the plan's resource requirements (nodes, time) and a run command. This avoids the need for a complex jobscript-building schema.

This hybrid approach uses a **structured schema for complex, high-risk tasks** (`make_input`) and an **unstructured schema for simple, low-risk tasks** (`make_jobscript`).

-----

## Python Tool Definitions

Here are the Python tool functions with their detailed docstrings.

````python
import json
from pydantic import BaseModel, Field
from typing import Literal, Dict, Any, List, Optional

# --- (Schema classes from above go here) ---

def make_input(
    task_id: str,
    software: Literal["QuantumESPRESSO", "VASP", "LAMMPS"],
    namelists: Dict[str, Dict[str, Any]] = {},
    cards: List[InputCard] = []
) -> str:
    """
    Generates the structured parameters (namelists and cards) for a simulation input file.

    This function does NOT write the file. It returns a JSON string 
    representing the structured input, which is then processed and 
    written to a file by a separate, internal tool.

    You must infer ALL parameters from the ComputationalPlan and directives,
    structuring them into 'namelists' (for key-value settings) and 
    'cards' (for multi-line data blocks).

    Args:
        task_id: The unique ID of the task (e.g., '1-scf-gated').
        software: The simulation package this file is for.
        namelists: Key-value parameters, nested by section.
        cards: A list of all data 'cards' or blocks.

    Returns:
        A JSON string confirming the structured parameters were received.

    ---
    ### Example 1: QuantumESPRESSO
    
    - `namelists` hold the `&CONTROL`, `&SYSTEM`, etc.
    - `cards` hold `ATOMIC_POSITIONS`, `K_POINTS`, etc.

    ```json
    {
      "task_id": "1-scf-qe",
      "software": "QuantumESPRESSO",
      "namelists": {
        "CONTROL": {
          "calculation": "scf",
          "prefix": "mos2",
          "restart_mode": "from_scratch"
        },
        "SYSTEM": {
          "ibrav": 0,
          "nat": 3,
          "ntyp": 2,
          "ecutwfc": 60,
          "gate": true,
          "zgate": 0.75
        }
      },
      "cards": [
        {
          "name": "ATOMIC_POSITIONS",
          "option": "crystal",
          "data": "Mo   0.333   0.666   0.500\nS    0.333   0.666   0.621\nS    0.333   0.666   0.379"
        },
        {
          "name": "K_POINTS",
          "option": "automatic",
          "data": "12 12 1 0 0 0"
        }
      ]
    }
    ```

    ---
    ### Example 2: VASP

    - `namelists` holds all INCAR tags under a single "INCAR" key.
    - `cards` are used to represent the KPOINTS and POSCAR files.

    ```json
    {
      "task_id": "1-scf-vasp",
      "software": "VASP",
      "namelists": {
        "INCAR": {
          "SYSTEM": "MoS2",
          "ENCUT": 450,
          "ISMEAR": 0,
          "SIGMA": 0.05
        }
      },
      "cards": [
        {
          "name": "KPOINTS",
          "option": "Monkhorst-Pack",
          "data": "Automatic mesh\n0\nMonkhorst-Pack\n12 12 1\n0 0 0"
        }
      ]
    }
    ```
    
    ---
    ### Example 3: LAMMPS

    - `namelists` holds simulation variables under a "variables" key.
    - `cards` holds the main script commands under a "commands" key.

    ```json
    {
      "task_id": "1-md-lammps",
      "software": "LAMMPS",
      "namelists": {
        "variables": {
          "temp": 300,
          "press": 1.0,
          "timestep": 0.001
        }
      },
      "cards": [
        {
          "name": "commands",
          "option": null,
          "data": "units           metal\nneighbor        2.0 bin\nneigh_modify    delay 10\n\n# setup potential\npair_style      eam/alloy\npair_coeff      * * Al-Cu.eam.alloy Al Cu\n\n# run\nfix             1 all npt temp ${temp} ${temp} 0.5 iso ${press} ${press} 5.0\nrun             10000"
        }
      ]
    }
    ```
    """
    # In a real implementation, this function would dispatch
    # to a specific rendering engine (e.g., Jinja2) based on
    # the 'software' argument to build the final file string.
    #
    # For now, it just confirms receipt of the structured data.
    
    output_data = {
        "task_id": task_id,
        "software": software,
        "namelists_received": list(namelists.keys()),
        "cards_received": [card.name for card in cards]
    }
    return json.dumps(output_data, indent=2)


def make_jobscript(
    task_id: str,
    filename: str,
    file_str: str
) -> str:
    """
    Generates the complete, multi-line text content for a job submission script.

    This function does NOT write the file. It returns a JSON string 
    confirming the jobscript text was received. A separate, internal
    tool handles the file writing.

    You must infer all resource requirements (nodes, time, partitions)
    from the ComputationalPlan's 'resources' field and create a
    complete, valid jobscript in the `file_str` argument.

    Args:
        task_id: The unique ID of the task (e.g., '1-scf-gated').
        filename: The name of the jobscript file (e.g., 'run.slurm').
        file_str: The complete, multi-line text content of the jobscript.

    Returns:
        A JSON string confirming the jobscript was received.

    ---
    ### Example: SLURM Jobscript

    ```json
    {
      "task_id": "1-scf-gated",
      "filename": "run_qe.slurm",
      "file_str": "#!/bin/bash\n#SBATCH --job-name=qe-scf\n#SBATCH --nodes=1\n#SBATCH --ntasks-per-node=128\n#SBATCH --time=01:30:00\n#SBATCH --partition=compute\n\n# Load modules\nmodule load qe/7.2-cpu\n\n# Run the calculation\necho \"Running QE SCF...\"\nsrun pw.x -in scf.in > scf.out\necho \"Done.\"\n"
    }
    ```
    """
    # In a real implementation, this function would just
    # pass the filename and file_str to a file-writing tool.
    
    output_data = {
        "task_id": task_id,
        "filename": filename,
        "file_bytes": len(file_str.encode('utf-8'))
    }
    return json.dumps(output_data, indent=2)
````

# Section B: Real implementation

```python
import json
import os
from pathlib import Path
from typing import Literal, Dict, Any, List, Optional, Union

# --- Helper Classes (assumed from prompt) ---
# These are the Pydantic models the LLM uses for its tool call.
# The Python functions below will accept these arguments.

class InputCard:
    """A single 'card' or named block of multi-line text data for an input file."""
    name: str
    option: Optional[str] = None
    data: str

    # A simple constructor to allow dicts to be passed in from the tool call
    def __init__(self, name: str, data: str, option: Optional[str] = None):
        self.name = name
        self.option = option
        self.data = data

# --- Helper Rendering Functions ---
# These functions are internal to your agent's code.
# They are responsible for the actual file formatting.

def _render_qe_input(
    namelists: Dict[str, Dict[str, Any]], 
    cards: List[InputCard]
) -> str:
    """Renders a Quantum ESPRESSO input file string."""
    content = []
    
    # 1. Render Namelists
    for name, params in namelists.items():
        content.append(f"&{name.upper()}")
        for key, val in params.items():
            if isinstance(val, bool):
                val_str = f".{str(val).lower()}."  # .true. / .false.
            elif isinstance(val, str):
                val_str = f"'{val}'"  # 'string_value'
            else:
                val_str = str(val)  # numbers
            content.append(f"  {key} = {val_str}")
        content.append("/")
        content.append("")  # Newline for readability
    
    # 2. Render Cards
    for card in cards:
        card_name = card.name.upper()
        card_option = f" {{{card.option}}}" if card.option else ""
        content.append(f"{card_name}{card_option}")
        content.append(card.data)
        content.append("")  # Newline for readability
        
    return "\n".join(content)

def _render_vasp_incar(namelists: Dict[str, Dict[str, Any]]) -> str:
    """Renders a VASP INCAR file string."""
    content = ["# Generated by Agent"]
    # Assumes all params are in a single "INCAR" key
    if "INCAR" in namelists:
        for key, val in namelists["INCAR"].items():
            content.append(f"{key.upper()} = {val}")
    return "\n".join(content)

def _render_vasp_kpoints(cards: List[InputCard]) -> str:
    """Renders a VASP KPOINTS file string from the first card."""
    if not cards:
        return "# KPOINTS file generation failed: No card provided."
    # Assumes the first card is the KPOINTS data
    card = cards[0]
    content = [f"# {card.name} (option: {card.option or 'None'})"]
    content.append(card.data)
    return "\n".join(content)

def _render_vasp_poscar(cards: List[InputCard]) -> str:
    """Renders a VASP POSCAR file string from the first card."""
    if not cards:
        return "# POSCAR file generation failed: No card provided."
    # Assumes the first card is the POSCAR data
    card = cards[0]
    content = [f"# {card.name} (option: {card.option or 'None'})"]
    content.append(card.data)
    return "\n".join(content)

def _render_lammps_input(
    namelists: Dict[str, Dict[str, Any]], 
    cards: List[InputCard]
) -> str:
    """Renders a LAMMPS input script string."""
    content = ["# Generated by Agent"]
    
    # 1. Render Variables
    if "variables" in namelists:
        for key, val in namelists["variables"].items():
            content.append(f"variable {key} equal {val}")
        content.append("")
        
    # 2. Render Commands
    for card in cards:
        if card.name.lower() == "commands":
            content.append(f"# --- {card.name} ---")
            content.append(card.data)
            content.append("")
            
    return "\n".join(content)

# --- Real Tool Implementation ---

def make_input(
    task_id: str,
    software: Literal["QuantumESPRESSO", "VASP", "LAMMPS"],
    filename: str,
    namelists: Dict[str, Dict[str, Any]] = {},
    cards: List[Dict] = [],  # Tool call passes dicts
    taskspace: str = "."
) -> str:
    
    # Convert dicts from tool call into InputCard objects
    card_objects = [InputCard(**card) for card in cards]
    file_content = ""
    
    # Dispatch to the correct rendering function
    try:
        if software == "QuantumESPRESSO":
            file_content = _render_qe_input(namelists, card_objects)
        
        elif software == "VASP":
            if "INCAR" in filename.upper():
                file_content = _render_vasp_incar(namelists)
            elif "KPOINTS" in filename.upper():
                file_content = _render_vasp_kpoints(card_objects)
            elif "POSCAR" in filename.upper() or "CONTCAR" in filename.upper():
                file_content = _render_vasp_poscar(card_objects)
            else:
                raise ValueError(f"Unknown VASP file type: {filename}")
        
        elif software == "LAMMPS":
            file_content = _render_lammps_input(namelists, card_objects)
            
        else:
            raise NotImplementedError(f"Software '{software}' is not supported.")

        # --- File Writing ---
        # The "real implementation" writes the file.
        output_path = Path(taskspace) / filename
        os.makedirs(output_path.parent, exist_ok=True)
        
        with open(output_path, "w", encoding="utf-8") as f:
            f.write(file_content)
            
        result = {
            "status": "success",
            "task_id": task_id,
            "software": software,
            "filename": filename,
            "path": str(output_path.resolve())
        }
        
    except Exception as e:
        result = {
            "status": "error",
            "task_id": task_id,
            "software": software,
            "error": str(e)
        }
        
    return json.dumps(result, indent=2)


def make_jobscript(
    task_id: str,
    filename: str,
    file_str: str,
    taskspace: str = "."
) -> str:
    
    try:
        # --- File Writing ---
        # This function directly writes the provided string.
        output_path = Path(taskspace) / filename
        os.makedirs(output_path.parent, exist_ok=True)
        
        with open(output_path, "w", encoding="utf-8") as f:
            f.write(file_str)
            
        # Make the script executable
        os.chmod(output_path, 0o755)

        result = {
            "status": "success",
            "task_id": task_id,
            "filename": filename,
            "path": str(output_path.resolve())
        }
        
    except Exception as e:
        result = {
            "status": "error",
            "task_id": task_id,
            "filename": filename,
            "error": str(e)
        }
        
    return json.dumps(result, indent=2)
```

# Section C: Issues in above plan

In general, we should replace the current tool function "make_input" and "emit_single", and replace them by above defined two functoins. However, there are several issues we need to revise based on above code:

1. we should stick to current return format in "ResultEnvelope" like below, and do not return the generated file contain like above. Below is an example our return format:
```python
        return ResultEnvelope(
            ok=True,
            data={
                "file_path": str(script_path),
                "file_type": "slurm_script",
                "summary": f"Wrote SLURM script {script_path.name}"
            },
            **_envelope_base
        )
```
2. We should stick to our "resolve_path, validate_workspace_path" functions to resolve and ensure generated file is in our workspace. 