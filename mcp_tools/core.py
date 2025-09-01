"""
Core MCP tools: safe_call and fs_workspace.
"""
import os
import traceback
from pathlib import Path
from typing import Any, Dict, List, Optional, Callable


class ResultEnvelope:
    """Standard result envelope for all MCP tools."""
    
    def __init__(
        self,
        ok: bool = True,
        data: Any = None,
        warnings: Optional[List[str]] = None,
        errors: Optional[List[str]] = None,
        provenance: Optional[Dict[str, Any]] = None
    ):
        self.ok = ok
        self.data = data
        self.warnings = warnings or []
        self.errors = errors or []
        self.provenance = provenance or {}
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            "ok": self.ok,
            "data": self.data,
            "warnings": self.warnings,
            "errors": self.errors,
            "provenance": self.provenance
        }


def safe_call(fn: Callable, **kwargs) -> ResultEnvelope:
    """
    Wraps any function call and returns a ResultEnvelope.
    Exceptions are caught and returned as errors in the envelope.
    
    Args:
        fn: Function to call
        **kwargs: Arguments to pass to the function
    
    Returns:
        ResultEnvelope with result or error information
    """
    try:
        result = fn(**kwargs)
        return ResultEnvelope(
            ok=True,
            data=result,
            provenance={"function": fn.__name__, "module": fn.__module__}
        )
    except Exception as e:
        error_msg = f"{type(e).__name__}: {str(e)}"
        return ResultEnvelope(
            ok=False,
            errors=[error_msg],
            data=None,
            provenance={
                "function": fn.__name__,
                "module": fn.__module__,
                "traceback": traceback.format_exc()
            }
        )


def fs_taskspace(root: str, task_id: Optional[str] = None) -> ResultEnvelope:
    """
    Creates a directory for organizing task-specific files.
    The LLM decides when and how to use this tool.
    
    Args:
        root: Base directory path (typically the workspace root)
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