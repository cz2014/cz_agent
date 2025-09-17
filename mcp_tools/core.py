"""
Core MCP tools: fs_taskspace and ResultEnvelope.
"""
import os
import traceback
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
from pydantic import BaseModel, Field


def resolve_path(file_path: str) -> Path:
    """Resolve path relative to AGENT_WORKSPACE if relative, otherwise use as-is."""
    path = Path(file_path)
    if not path.is_absolute():
        workspace = os.environ.get('AGENT_WORKSPACE', '.')
        path = Path(workspace) / path
    return path


class ResultEnvelope(BaseModel):
    """Standard result envelope using Pydantic for automatic serialization."""
    ok: bool = True
    data: Dict[str, Any] = Field(default_factory=dict)
    warnings: List[str] = Field(default_factory=list)
    errors: List[str] = Field(default_factory=list)
    provenance: Dict[str, Any] = Field(default_factory=dict)


def validate_workspace_path(path: str, path_type: str = "path") -> Tuple[bool, Optional[str]]:
    """
    Validate that a path is within the AGENT_WORKSPACE.
    
    Args:
        path: Path to validate
        path_type: Description for error messages (e.g., "save_path", "taskspace")
    
    Returns:
        Tuple of (is_valid, error_message)
    """
    workspace = os.environ.get('AGENT_WORKSPACE')
    if not workspace:
        return False, "AGENT_WORKSPACE environment variable not set"
    
    try:
        workspace_path = Path(workspace).resolve()
        target_path = Path(path).resolve()
        
        # Check if target is within workspace
        target_path.relative_to(workspace_path)
        return True, None
    except ValueError:
        return False, f"{path_type} '{path}' is outside workspace '{workspace}'"


def ensure_dict(value: Any, param_name: str = "parameter") -> Any:
    """
    Ensure a value is a dict, converting from string if necessary.
    Handles both dict literals and keyword argument format.

    Args:
        value: Value that should be a dict (could be string representation)
        param_name: Name of parameter for error messages

    Returns:
        The value as a dict, or None if cannot parse, or original value if not a string
    """
    if not isinstance(value, str):
        return value

    import ast
    stripped = value.strip()

    # Handle empty or None-like strings
    if not stripped or stripped.lower() in ('none', 'null'):
        return None

    # Try as Python dict literal first
    try:
        parsed = ast.literal_eval(stripped)
        if isinstance(parsed, dict):
            return parsed
        # If it parsed but isn't a dict (e.g., a list), return None
        return None
    except (ValueError, SyntaxError):
        pass

    # Try as keyword arguments to dict() constructor
    # Example: "prefix='MoS2', ecutwfc=60" -> dict(prefix='MoS2', ecutwfc=60)
    try:
        # Use exec with dict available in namespace
        namespace = {"__builtins__": {"dict": dict}}
        exec(f"result = dict({stripped})", namespace)
        return namespace.get('result')
    except:
        # If all parsing fails, return None for graceful fallback
        return None


def fs_taskspace(task_id: str) -> ResultEnvelope:
    """
    Creates a subdirectory for organizing task-specific files.
    Always creates subdirectory under AGENT_WORKSPACE.
    If exactly one supported task, do NOT call this function!
    
    Args:
        task_id: Required subdirectory name for task organization
    
    Returns:
        ResultEnvelope with created directory path
    """
    try:
        # Get workspace from environment
        workspace = os.environ.get('AGENT_WORKSPACE')
        if not workspace:
            error_msg = "AGENT_WORKSPACE environment variable not set"
        else:
            # Create target path
            workspace_path = Path(workspace).resolve()
            target_path = workspace_path / task_id
            
            # Validate path is within workspace
            valid, error = validate_workspace_path(str(target_path), "task directory")
            if not valid:
                error_msg = error or "Path validation failed"
            else:
                # Create target directory
                target_path.mkdir(parents=True, exist_ok=True)
                
                return ResultEnvelope(
                    ok=True,
                    data={
                        "path": str(target_path),
                        "summary": f"Created taskspace '{task_id}'"
                    },
                    provenance={"tool": "fs_taskspace", "version": "1.0"}
                )
        
        # Single error return for all validation failures
        return ResultEnvelope(
            ok=False,
            errors=[error_msg],
            provenance={"tool": "fs_taskspace", "version": "1.0"}
        )
        
    except Exception as e:
        error_msg = f"Failed to setup taskspace: {str(e)}"
        return ResultEnvelope(
            ok=False,
            errors=[error_msg],
            provenance={
                "tool": "fs_taskspace",
                "version": "1.0",
                "traceback": traceback.format_exc()
            }
        )