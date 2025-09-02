"""
Core MCP tools: fs_taskspace and ResultEnvelope.
"""
import os
import traceback
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
from pydantic import BaseModel, Field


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



def fs_taskspace(task_id: str) -> ResultEnvelope:
    """
    Creates a subdirectory for organizing task-specific files.
    Always creates subdirectory under AGENT_WORKSPACE.
    
    Args:
        task_id: Required subdirectory name for task organization
    
    Returns:
        ResultEnvelope with created directory path
    """
    try:
        # Get workspace from environment
        workspace = os.environ.get('AGENT_WORKSPACE')
        if not workspace:
            return ResultEnvelope(
                ok=False,
                errors=["AGENT_WORKSPACE environment variable not set"],
                provenance={"tool": "fs_taskspace", "version": "1.0"}
            )
        
        # Create target path
        workspace_path = Path(workspace).resolve()
        target_path = workspace_path / task_id
        
        # Validate path is within workspace
        valid, error = validate_workspace_path(str(target_path), "task directory")
        if not valid:
            return ResultEnvelope(
                ok=False,
                errors=[error or "Path validation failed"],
                provenance={"tool": "fs_taskspace", "version": "1.0"}
            )
        
        created = []
        existing = []
        
        # Create target directory if it doesn't exist
        if not target_path.exists():
            target_path.mkdir(parents=True, exist_ok=True)
            created.append(str(target_path))
        else:
            existing.append(str(target_path))
        
        taskspace_info = {
            "path": str(target_path),
            "task_id": task_id,
            "created": created,
            "existing": existing
        }
        
        return ResultEnvelope(
            ok=True,
            data=taskspace_info,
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