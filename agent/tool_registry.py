"""
Tool registry and dispatch system for MCP tools.
"""
from typing import Dict, Any, Callable, List, Optional
import asyncio

from mcp_tools.core import safe_call, fs_workspace, ResultEnvelope
from mcp_tools.qe import make_input, collect
from mcp_tools.slurm import emit_single
from mcp_tools.viz import plot
from user_tools import discover, apply as apply_user_tool, list_tools
from .errors import ToolExecutionError


class ToolRegistry:
    """Registry for all available tools."""
    
    def __init__(self):
        self.tools: Dict[str, Callable] = {}
        self._register_builtin_tools()
    
    def _register_builtin_tools(self):
        """Register all built-in MCP tools."""
        # Core tools
        self.tools["core.safe_call"] = safe_call
        self.tools["core.fs_workspace"] = fs_workspace
        
        # QE tools
        self.tools["qe.make_input"] = make_input
        self.tools["qe.collect"] = collect
        
        # SLURM tools
        self.tools["slurm.emit_single"] = emit_single
        
        # Visualization tools
        self.tools["viz.plot"] = plot
        
        # User tools
        self.tools["usertools.discover"] = discover
        self.tools["usertools.apply"] = apply_user_tool
        self.tools["usertools.list"] = list_tools
    
    def register_tool(self, name: str, func: Callable):
        """Register a custom tool."""
        self.tools[name] = func
    
    def get_tool(self, name: str) -> Optional[Callable]:
        """Get tool by name."""
        return self.tools.get(name)
    
    def list_available_tools(self) -> List[str]:
        """List all available tool names."""
        return list(self.tools.keys())
    
    def call_tool(self, name: str, **kwargs) -> ResultEnvelope:
        """Call a tool with given parameters."""
        tool = self.get_tool(name)
        if not tool:
            return ResultEnvelope(
                ok=False,
                errors=[f"Unknown tool: {name}"],
                provenance={"tool": "registry.call_tool", "requested_tool": name}
            )
        
        try:
            # Use safe_call wrapper for all tool executions
            return safe_call(tool, **kwargs)
        except Exception as e:
            return ResultEnvelope(
                ok=False,
                errors=[f"Tool execution failed: {str(e)}"],
                provenance={"tool": "registry.call_tool", "requested_tool": name}
            )


# Global tool registry instance
_registry = None


def get_tool_registry() -> ToolRegistry:
    """Get global tool registry instance."""
    global _registry
    if _registry is None:
        _registry = ToolRegistry()
    return _registry


def execute_tool_chain(operations: List[Dict[str, Any]]) -> List[ResultEnvelope]:
    """
    Execute a chain of tool operations.
    
    Args:
        operations: List of operations, each with 'tool' and 'params' keys
    
    Returns:
        List of ResultEnvelopes for each operation
    """
    registry = get_tool_registry()
    results = []
    
    for operation in operations:
        tool_name = operation.get("tool")
        params = operation.get("params", {})
        
        if not tool_name:
            results.append(ResultEnvelope(
                ok=False,
                errors=["Missing tool name in operation"],
                provenance={"tool": "execute_tool_chain"}
            ))
            continue
        
        result = registry.call_tool(tool_name, **params)
        results.append(result)
        
        # Stop chain if tool fails and no continue_on_error flag
        if not result.ok and not operation.get("continue_on_error", False):
            break
    
    return results


class ToolDispatcher:
    """Dispatch tools based on intent and context."""
    
    def __init__(self, registry: Optional[ToolRegistry] = None):
        self.registry = registry or get_tool_registry()
    
    def setup_workspace(self, workspace_path: str) -> ResultEnvelope:
        """Setup workspace with standard directory structure."""
        return self.registry.call_tool("core.fs_workspace", root=workspace_path)
    
    def generate_qe_input(
        self,
        task: str,
        structure: str,
        params: Optional[Dict[str, Any]] = None,
        workspace: str = "./"
    ) -> ResultEnvelope:
        """Generate QE input file."""
        return self.registry.call_tool(
            "qe.make_input",
            task=task,
            structure=structure,
            params=params,
            workspace=workspace
        )
    
    def generate_slurm_script(
        self,
        profile: Dict[str, Any],
        commands: Optional[List[str]] = None,
        resources: Optional[Dict[str, Any]] = None,
        save_path: str = "scripts/run_all.sbatch"
    ) -> ResultEnvelope:
        """Generate SLURM batch script."""
        return self.registry.call_tool(
            "slurm.emit_single",
            commands=commands or [],
            profile=profile,
            resources=resources,
            save_path=save_path
        )
    
    def parse_qe_outputs(self, workdir_or_files) -> ResultEnvelope:
        """Parse QE output files."""
        return self.registry.call_tool("qe.collect", workdir_or_files=workdir_or_files)
    
    def create_plot(
        self,
        data,
        kind: str,
        save_path: str,
        title: Optional[str] = None,
        **kwargs
    ) -> ResultEnvelope:
        """Create visualization plot."""
        return self.registry.call_tool(
            "viz.plot",
            series=data,
            kind=kind,
            save_path=save_path,
            title=title,
            **kwargs
        )
    
    def discover_user_tools(self, directory: str = "user_tools") -> ResultEnvelope:
        """Discover user-defined tools."""
        return self.registry.call_tool("usertools.discover", directory=directory)
    
