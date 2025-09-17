"""
Ultra-simplified tools for LangGraph nodes.

Uses LangChain's @tool decorator directly on MCP functions for maximum simplicity
and follows the project philosophy of "always prefer built-in functionality".
"""
from typing import List
from langchain_core.tools import tool

# Import MCP functions
from mcp_tools.qe import make_input, collect, read_structure, scan_pseudopotentials, search_materials_project
from mcp_tools.slurm import emit_single
from mcp_tools.core import fs_taskspace
from mcp_tools.viz import plot


# Create tools using @tool decorator - preserves all original functionality
qe_input_tool = tool(make_input)
qe_collect_tool = tool(collect)
qe_structure_tool = tool(read_structure)
pp_scan_tool = tool(scan_pseudopotentials)
mp_search_tool = tool(search_materials_project)
slurm_tool = tool(emit_single)
taskspace_tool = tool(fs_taskspace)
viz_tool = tool(plot)


# Phase-specific tool groups for workflow nodes
TOOLS_BY_PHASE = {
    "plan": [],  # No tools needed for planning phase
    "prepare": [qe_input_tool, qe_structure_tool, pp_scan_tool, mp_search_tool, slurm_tool, taskspace_tool],  # PP scanning and MP search in PREPARE
    "postrun": [qe_collect_tool, viz_tool],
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


def get_all_tools() -> List:
    """Get all available tools."""
    return [qe_input_tool, qe_collect_tool, qe_structure_tool, pp_scan_tool, mp_search_tool, slurm_tool, taskspace_tool, viz_tool]


# For backward compatibility during transition
def get_tools_for_node(node_name: str) -> List:
    """Alias for get_tools_for_phase to maintain compatibility."""
    # Node names are already lowercase and match phase names
    return get_tools_for_phase(node_name)