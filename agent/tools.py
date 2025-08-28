"""
Ultra-simplified tools for LangGraph nodes.

Uses LangChain's @tool decorator directly on MCP functions for maximum simplicity
and follows the project philosophy of "always prefer built-in functionality".
"""
from typing import List
from langchain_core.tools import tool

# Import MCP functions
from mcp_tools.qe import make_input, collect
from mcp_tools.slurm import emit_single
from mcp_tools.core import fs_workspace
from mcp_tools.viz import plot


# Create tools using @tool decorator - preserves all original functionality
qe_input_tool = tool(make_input)
qe_collect_tool = tool(collect)
slurm_tool = tool(emit_single)
workspace_tool = tool(fs_workspace)
viz_tool = tool(plot)


# Phase-specific tool groups for workflow nodes
TOOLS_BY_PHASE = {
    "PLAN": [qe_input_tool, slurm_tool, workspace_tool],
    "PREPARE": [qe_input_tool, slurm_tool, workspace_tool], 
    "POSTRUN": [qe_collect_tool, viz_tool, workspace_tool],
    "ARCHIVE": [workspace_tool],
}


def get_tools_for_phase(phase: str) -> List:
    """
    Get tools for a specific workflow phase.
    
    Args:
        phase: Workflow phase ("PLAN", "PREPARE", "POSTRUN", "ARCHIVE")
        
    Returns:
        List of LangChain tools for the specified phase
    """
    return TOOLS_BY_PHASE.get(phase.upper(), [])


def get_all_tools() -> List:
    """Get all available tools."""
    return [qe_input_tool, qe_collect_tool, slurm_tool, workspace_tool, viz_tool]


# For backward compatibility during transition
def get_tools_for_node(node_name: str) -> List:
    """Alias for get_tools_for_phase to maintain compatibility."""
    # Map node names to phases
    node_to_phase = {
        "plan": "PLAN",
        "prepare": "PREPARE", 
        "postrun": "POSTRUN",
        "archive": "ARCHIVE",
    }
    phase = node_to_phase.get(node_name.lower(), node_name.upper())
    return get_tools_for_phase(phase)