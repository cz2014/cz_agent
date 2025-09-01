"""
Formatting utilities for agent output display.

This module contains presentation helpers that format data structures
for user display, separated from core workflow logic in nodes.py.
"""

from typing import Dict, Any


def format_plan_summary(plan: Dict[str, Any]) -> str:
    """Format workflow plan for display."""
    meta = plan.get('meta', {})
    response = f"• **Workflow ID:** {meta.get('id', 'unknown')}\n"
    response += f"• **Version:** {meta.get('version', 1)}\n"
    
    # Objectives
    objectives = plan.get('objectives', [])
    if objectives:
        response += f"• **Objectives:**\n"
        for obj in objectives:
            response += f"  - {obj}\n"
    
    # Topology with unique task IDs
    topology = plan.get('topology', {})
    tasks = topology.get('tasks', [])
    if tasks:
        response += f"• **Tasks:**\n"
        for task in tasks:
            deps = task.get('depends_on', [])
            deps_str = f" (depends on: {', '.join(deps)})" if deps else " (initial)"
            response += f"  - {task.get('id')}: {task.get('engine')}{deps_str}\n"
    
    # Materials
    materials = plan.get('materials', {})
    response += f"• **Material:** {materials.get('name', 'unknown')} ({materials.get('structure', 'unknown')})\n"
    
    # Resources
    resources = plan.get('resources', {})
    response += f"• **Resources:**\n"
    response += f"  - Queue: {resources.get('queue', 'normal')}\n"
    response += f"  - Max parallel: {resources.get('max_parallel', 1)}\n"
    response += f"  - Nodes: {resources.get('nodes', 1)}\n"
    response += f"  - Tasks/node: {resources.get('ntasks_per_node', 48)}\n"
    response += f"  - Time: {resources.get('time', '02:00:00')}\n"
    
    # Directives (properly indented for multiline)
    directives = plan.get('directives', '')
    if directives:
        response += f"• **Directives:**\n"
        for line in directives.split('\n'):
            response += f"  {line}\n"
    
    return response


def format_results(results: Dict[str, Any]) -> str:
    """Format parsing results for display."""
    if not results:
        return "No calculation results found."
    
    response = "**Calculation Results:**\n\n"
    
    for filename, data in results.items():
        response += f"**{filename}:**\n"
        if data.get("converged"):
            response += "  ✓ Converged\n"
        else:
            response += "  ✗ Not converged\n"
        
        if data.get("final_energy"):
            response += f"  • Energy: {data['final_energy']:.6f} Ry\n"
        
        if data.get("iterations"):
            response += f"  • SCF iterations: {data['iterations']}\n"
        
        if data.get("errors"):
            response += f"  • Errors: {', '.join(data['errors'])}\n"
        
        response += "\n"
    
    return response