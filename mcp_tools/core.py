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


def fs_workspace(root: str) -> ResultEnvelope:
    """
    Ensures canonical workspace layout with required subdirectories.
    Creates directories if they don't exist.
    
    Args:
        root: Root directory path for the workspace
    
    Returns:
        ResultEnvelope with workspace information
    """
    try:
        root_path = Path(root).resolve()
        
        # Standard subdirectories
        subdirs = ["inputs", "outputs", "scripts", "figures", "manifests"]
        created = []
        existing = []
        
        # Create root directory if it doesn't exist
        if not root_path.exists():
            root_path.mkdir(parents=True, exist_ok=True)
            created.append(str(root_path))
        else:
            existing.append(str(root_path))
        
        # Create subdirectories
        for subdir in subdirs:
            subdir_path = root_path / subdir
            if not subdir_path.exists():
                subdir_path.mkdir(parents=True, exist_ok=True)
                created.append(str(subdir_path))
            else:
                existing.append(str(subdir_path))
        
        workspace_info = {
            "root": str(root_path),
            "subdirectories": {subdir: str(root_path / subdir) for subdir in subdirs},
            "created": created,
            "existing": existing
        }
        
        return ResultEnvelope(
            ok=True,
            data=workspace_info,
            provenance={"tool": "fs_workspace", "version": "1.0"}
        )
        
    except Exception as e:
        error_msg = f"Failed to setup workspace: {str(e)}"
        return ResultEnvelope(
            ok=False,
            errors=[error_msg],
            provenance={
                "tool": "fs_workspace",
                "version": "1.0",
                "traceback": traceback.format_exc()
            }
        )