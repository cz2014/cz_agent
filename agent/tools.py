"""
Ultra-simplified tools for LangGraph nodes.

Uses LangChain's @tool decorator directly on MCP functions for maximum simplicity
and follows the project philosophy of "always prefer built-in functionality".
"""
from typing import List
from langchain_core.tools import tool

# Import MCP functions
from mcp_tools.io import make_input, read_files, scan_pseudopotentials, search_materials_project
from mcp_tools.slurm import make_jobscript
from mcp_tools.core import fs_taskspace, ResultEnvelope
from mcp_tools.python_exec import python_exec_save_structure, python_exec_make_input


# Pseudo-tool for phase completion signaling
def finish_phase() -> dict:
    """Explicitly ends the current phase when all tasks are completed.

    Use this tool when:
    - All required tools have been executed
    - No more work is needed in this phase
    - Ready to transition to the next phase

    Returns:
        ResultEnvelope indicating phase completion
    """
    return ResultEnvelope(
        ok=True,
        data={"action": "finalize_phase"},
        provenance={"tool": "finish_phase", "purpose": "signal phase completion"}
    ).model_dump()


# Create tools using @tool decorator - preserves all original functionality
input_tool = tool(make_input)  # Keep for internal use
files_tool = tool(read_files)
pp_scan_tool = tool(scan_pseudopotentials)
mp_search_tool = tool(search_materials_project)
jobscript_tool = tool(make_jobscript)
taskspace_tool = tool(fs_taskspace)
python_save_structure_tool = tool(python_exec_save_structure)
python_make_input_tool = tool(python_exec_make_input)  # New primary input generation tool
finish_phase_tool = tool(finish_phase)


# Phase-specific tool groups for workflow nodes
TOOLS_BY_PHASE = {
    "plan": [],  # No tools needed for planning phase
    "prepare": [python_make_input_tool, files_tool, pp_scan_tool, mp_search_tool, jobscript_tool, taskspace_tool, python_save_structure_tool, finish_phase_tool],
}


def get_tools_for_phase(phase: str) -> List:
    """
    Get tools for a specific workflow phase.

    Args:
        phase: Workflow phase ("plan", "prepare")

    Returns:
        List of LangChain tools for the specified phase
    """
    return TOOLS_BY_PHASE.get(phase.lower(), [])
