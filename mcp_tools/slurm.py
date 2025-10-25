"""
SLURM job script generation tool.

Design: Unstructured approach where LLM generates complete script text.
This is safe for simple SLURM scripts which lack complex nested syntax.
"""
import os
from pydantic import BaseModel, Field

from .core import ResultEnvelope, resolve_path, validate_workspace_path


class MakeJobscriptSchema(BaseModel):
    """Schema for job submission script generation."""
    task_id: str = Field(..., description="The unique ID of the task this jobscript is for.")
    filename: str = Field("run.slurm", description="The name of the jobscript file to be written.")
    file_str: str = Field(..., description="The complete, multi-line text content of the jobscript.")
    base_path: str = Field(".", description="The base directory (taskspace) to write the script into.")


def make_jobscript(jobscript_data: MakeJobscriptSchema) -> ResultEnvelope:
    """
    Generates the complete, multi-line text content for a job submission script.

    This function writes a job submission script (e.g., SLURM) to the specified path.
    The LLM is responsible for generating the complete script text including all
    SLURM directives, module loading, environment setup, and execution commands.

    Default resource recommendations:
    - nodes: 1 (single node for most QE calculations)
    - ntasks-per-node: 48-128 (adjust based on HPC partition, typical range)
    - time: 02:00:00 (2 hours default; increase for large systems or complex calculations)
    - partition: consult HPC documentation (e.g., 'compute', 'skx', 'skx-dev', 'spr')

    You must create a complete, valid jobscript in the `file_str` argument.

    Args:
        jobscript_data: MakeJobscriptSchema containing task_id, filename, file_str, base_path

    Returns:
        ResultEnvelope confirming the jobscript was written

    ---
    ### Example: SLURM Jobscript

    ```python
    MakeJobscriptSchema(
        task_id="1-scf-gated",
        filename="run_qe.slurm",
        file_str='''#!/bin/bash
#SBATCH --job-name=qe-scf
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=128
#SBATCH --time=01:30:00
#SBATCH --partition=compute

# Load modules
module load qe/7.2-cpu

# Run the calculation
echo "Running QE SCF..."
srun pw.x -in scf.in > scf.out
echo "Done."
'''
    )
    ```
    """
    _envelope_base = {"provenance": {"tool": "slurm.make_jobscript", "version": "2.0"}}

    try:
        # Validate base_path is within workspace
        resolved_base = resolve_path(jobscript_data.base_path)
        valid, error = validate_workspace_path(str(resolved_base), "base_path")
        if not valid:
            return ResultEnvelope(ok=False, errors=[error or "Base path validation failed"], **_envelope_base)

        # Write the jobscript file
        resolved_base.mkdir(parents=True, exist_ok=True)
        file_path = resolved_base / jobscript_data.filename

        with open(file_path, "w") as f:
            f.write(jobscript_data.file_str)

        # Make script executable
        os.chmod(file_path, 0o755)

        return ResultEnvelope(
            ok=True,
            data={
                "file_path": str(file_path),
                "file_type": "slurm_script",
                "summary": f"Wrote jobscript for task {jobscript_data.task_id} to {file_path.name}"
            },
            **_envelope_base
        )

    except Exception as e:
        return ResultEnvelope(
            ok=False,
            errors=[f"Error writing jobscript to {jobscript_data.base_path}: {str(e)}"],
            **_envelope_base
        )
