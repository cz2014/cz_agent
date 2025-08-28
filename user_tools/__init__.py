"""
User tools discovery and application system.
"""
import os
import inspect
import importlib.util
from pathlib import Path
from typing import Dict, List, Any, Callable, Optional

from mcp_tools.core import ResultEnvelope


class UserToolRegistry:
    """Registry for user-defined tools."""
    
    def __init__(self):
        self.tools: Dict[str, Dict[str, Any]] = {}
    
    def register_tool(self, name: str, func: Callable, info: Dict[str, Any]):
        """Register a user tool with its metadata."""
        self.tools[name] = {
            "function": func,
            "info": info,
            "module": func.__module__,
            "file": inspect.getfile(func) if hasattr(func, "__module__") else None
        }
    
    def get_tool(self, name: str) -> Optional[Dict[str, Any]]:
        """Get tool by name."""
        return self.tools.get(name)
    
    def list_tools(self) -> List[str]:
        """List all registered tool names."""
        return list(self.tools.keys())
    
    def get_tool_info(self, name: str) -> Optional[Dict[str, Any]]:
        """Get tool information by name."""
        tool = self.tools.get(name)
        return tool["info"] if tool else None


# Global registry
_registry = UserToolRegistry()


def parse_docstring(docstring: str) -> Dict[str, Any]:
    """
    Parse tool docstring for Purpose, Inputs, Outputs, Example sections.
    
    Expected format:
    '''
    Purpose: Brief description of what this tool does
    Inputs: 
        - param1: description
        - param2: description
    Outputs:
        - result1: description
    Example:
        payload = {"param1": "value"}
        result = tool_function(payload)
    '''
    """
    if not docstring:
        return {}
    
    sections = {}
    current_section = None
    current_content = []
    
    lines = docstring.strip().split('\n')
    for line in lines:
        line = line.strip()
        
        # Check for section headers
        if line.lower().startswith('purpose:'):
            if current_section:
                sections[current_section] = '\n'.join(current_content).strip()
            current_section = 'purpose'
            current_content = [line[8:].strip()]  # Remove 'Purpose:'
        elif line.lower().startswith('inputs:'):
            if current_section:
                sections[current_section] = '\n'.join(current_content).strip()
            current_section = 'inputs'
            current_content = []
        elif line.lower().startswith('outputs:'):
            if current_section:
                sections[current_section] = '\n'.join(current_content).strip()
            current_section = 'outputs'
            current_content = []
        elif line.lower().startswith('example:'):
            if current_section:
                sections[current_section] = '\n'.join(current_content).strip()
            current_section = 'example'
            current_content = []
        else:
            if current_section:
                current_content.append(line)
    
    # Add the last section
    if current_section:
        sections[current_section] = '\n'.join(current_content).strip()
    
    return sections


def scan_user_tools(directory: str) -> List[Dict[str, Any]]:
    """Scan directory for Python files with properly documented user tools."""
    tools_found = []
    tools_dir = Path(directory)
    
    if not tools_dir.exists():
        return tools_found
    
    for py_file in tools_dir.glob("*.py"):
        if py_file.name.startswith("__"):
            continue  # Skip __init__.py, __pycache__, etc.
        
        try:
            # Load module dynamically
            spec = importlib.util.spec_from_file_location(py_file.stem, py_file)
            if spec and spec.loader:
                module = importlib.util.module_from_spec(spec)
                spec.loader.exec_module(module)
                
                # Find functions with proper docstrings
                for name, obj in inspect.getmembers(module, inspect.isfunction):
                    if obj.__module__ == module.__name__:  # Only functions defined in this module
                        docstring = inspect.getdoc(obj)
                        if docstring:
                            parsed = parse_docstring(docstring)
                            if 'purpose' in parsed:  # Must have at least Purpose section
                                tools_found.append({
                                    "name": name,
                                    "function": obj,
                                    "file": str(py_file),
                                    "module": module.__name__,
                                    "info": parsed
                                })
        
        except Exception as e:
            # Skip files that can't be imported
            print(f"Warning: Could not import {py_file}: {e}")
            continue
    
    return tools_found


def discover(directory: str = "user_tools") -> ResultEnvelope:
    """
    Discover user tools in the specified directory.
    
    Args:
        directory: Directory to scan for user tool Python files
    
    Returns:
        ResultEnvelope with discovered tools information
    """
    try:
        tools_found = scan_user_tools(directory)
        
        # Register all found tools
        registered = []
        for tool in tools_found:
            tool_name = f"user.{tool['name']}"
            _registry.register_tool(tool_name, tool['function'], tool['info'])
            registered.append(tool_name)
        
        return ResultEnvelope(
            ok=True,
            data={
                "tools_found": len(tools_found),
                "registered": registered,
                "directory": directory
            },
            provenance={"tool": "usertools.discover", "version": "1.0"}
        )
        
    except Exception as e:
        return ResultEnvelope(
            ok=False,
            errors=[f"Tool discovery failed: {str(e)}"],
            provenance={"tool": "usertools.discover", "version": "1.0"}
        )


def apply(name: str, payload: Dict[str, Any]) -> ResultEnvelope:
    """
    Apply/invoke a registered user tool.
    
    Args:
        name: Tool name (e.g., "user.stress_diag_sum")
        payload: Input parameters for the tool
    
    Returns:
        ResultEnvelope with tool result
    """
    try:
        tool = _registry.get_tool(name)
        if not tool:
            return ResultEnvelope(
                ok=False,
                errors=[f"Unknown tool: {name}"],
                provenance={"tool": "usertools.apply", "version": "1.0"}
            )
        
        # Call the user function
        func = tool["function"]
        result = func(payload)
        
        # Wrap result in ResultEnvelope if it's not already
        if isinstance(result, ResultEnvelope):
            return result
        else:
            return ResultEnvelope(
                ok=True,
                data=result,
                provenance={
                    "tool": "usertools.apply",
                    "user_tool": name,
                    "version": "1.0"
                }
            )
        
    except Exception as e:
        return ResultEnvelope(
            ok=False,
            errors=[f"Tool execution failed: {str(e)}"],
            provenance={
                "tool": "usertools.apply",
                "user_tool": name,
                "version": "1.0"
            }
        )


def list_tools() -> ResultEnvelope:
    """List all registered user tools."""
    try:
        tools_info = {}
        for name in _registry.list_tools():
            tools_info[name] = _registry.get_tool_info(name)
        
        return ResultEnvelope(
            ok=True,
            data={
                "count": len(tools_info),
                "tools": tools_info
            },
            provenance={"tool": "usertools.list_tools", "version": "1.0"}
        )
        
    except Exception as e:
        return ResultEnvelope(
            ok=False,
            errors=[f"Failed to list tools: {str(e)}"],
            provenance={"tool": "usertools.list_tools", "version": "1.0"}
        )