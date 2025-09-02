"""
Core MCP tools: fs_taskspace and ResultEnvelope.
"""
import os
import traceback
from pathlib import Path
from typing import Any, Dict, List, Optional
from pydantic import BaseModel, Field


class ResultEnvelope(BaseModel):
    """Standard result envelope using Pydantic for automatic serialization."""
    ok: bool = True
    data: Dict[str, Any] = Field(default_factory=dict)
    warnings: List[str] = Field(default_factory=list)
    errors: List[str] = Field(default_factory=list)
    provenance: Dict[str, Any] = Field(default_factory=dict)



def fs_taskspace(root: str, task_id: Optional[str] = None) -> ResultEnvelope:
    """
    Creates a directory for organizing task-specific files.
    The LLM decides when and how to use this tool.
    
    Args:
        root: Base directory path (typically the taskspace root)
        task_id: Optional subdirectory name for task organization
    
    Returns:
        ResultEnvelope with created directory path
    """
    try:
        root_path = Path(root).resolve()
        
        # Determine target directory
        if task_id:
            target_path = root_path / task_id
        else:
            target_path = root_path
        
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