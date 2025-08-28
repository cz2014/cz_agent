"""
Formatting utilities for agent output display.

This module contains presentation helpers that format data structures
for user display, separated from core workflow logic in nodes.py.
"""

from typing import Dict, Any


def format_plan_summary(plan: Dict[str, Any]) -> str:
    """Format plan for display without approval prompt."""
    response = f"• **Task:** {plan.get('task', 'unknown')}\n"
    response += f"• **Structure:** {plan.get('structure', 'unknown')}\n"
    
    params = plan.get('parameters', {})
    response += f"• **Parameters:**\n"
    response += f"  - ecutwfc: {params.get('ecutwfc', 60)} Ry\n"
    response += f"  - k-grid: {params.get('k_grid', [12, 12, 1])}\n"
    response += f"  - xc_functional: {params.get('xc_functional', 'pbe')}\n"
    
    resources = plan.get('resources', {})
    response += f"• **Resources:**\n"
    response += f"  - nodes: {resources.get('nodes', 1)}\n"
    response += f"  - tasks per node: {resources.get('ntasks_per_node', 48)}\n"
    response += f"  - time limit: {resources.get('time', '02:00:00')}\n"
    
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