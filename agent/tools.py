"""
Ultra-simplified tools for LangGraph nodes.

Uses LangChain's @tool decorator directly on MCP functions for maximum simplicity
and follows the project philosophy of "always prefer built-in functionality".
"""
from typing import List
from langchain_core.tools import tool

# Import MCP functions
from mcp_tools.io import make_input, collect_xml_outputs, query_qe_outputs, read_structure, scan_pseudopotentials, search_materials_project
from mcp_tools.slurm import make_jobscript
from mcp_tools.core import fs_taskspace
from mcp_tools.python_exec import python_exec_structure, python_exec_plot


# Create tools using @tool decorator - preserves all original functionality
input_tool = tool(make_input)
collect_tool = tool(collect_xml_outputs)
query_tool = tool(query_qe_outputs)
structure_tool = tool(read_structure)
pp_scan_tool = tool(scan_pseudopotentials)
mp_search_tool = tool(search_materials_project)
jobscript_tool = tool(make_jobscript)
taskspace_tool = tool(fs_taskspace)
python_structure_tool = tool(python_exec_structure)
python_plot_tool = tool(python_exec_plot)


# Phase-specific tool groups for workflow nodes
TOOLS_BY_PHASE = {
    "plan": [],  # No tools needed for planning phase
    "prepare": [input_tool, structure_tool, pp_scan_tool, mp_search_tool, jobscript_tool, taskspace_tool, python_structure_tool],
    "postrun": [collect_tool, query_tool, python_plot_tool],
    "archive": [taskspace_tool],
}


def get_tools_for_phase(phase: str) -> List:
    """
    Get tools for a specific workflow phase.

    Args:
        phase: Workflow phase ("plan", "prepare", "postrun", "archive")

    Returns:
        List of LangChain tools for the specified phase
    """
    return TOOLS_BY_PHASE.get(phase.lower(), [])
