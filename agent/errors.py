"""
Typed error handling for the agent system.
"""
from typing import List, Optional, Dict, Any
from enum import Enum


class ErrorType(Enum):
    """Types of errors that can occur in the agent system."""
    VALIDATION = "validation"
    TOOL_EXECUTION = "tool_execution"
    STATE_MANAGEMENT = "state_management"
    WORKFLOW = "workflow"


class AgentError(Exception):
    """Base exception for agent-related errors."""
    
    def __init__(
        self,
        message: str,
        error_type: ErrorType = ErrorType.WORKFLOW,
        details: Optional[Dict[str, Any]] = None,
        suggestions: Optional[List[str]] = None
    ):
        super().__init__(message)
        self.message = message
        self.error_type = error_type
        self.details = details or {}
        self.suggestions = suggestions or []
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert error to dictionary for serialization."""
        return {
            "message": self.message,
            "error_type": self.error_type.value,
            "details": self.details,
            "suggestions": self.suggestions
        }


class ValidationError(AgentError):
    """Error in input validation or data format."""
    
    def __init__(self, message: str, field: Optional[str] = None, **kwargs):
        super().__init__(message, ErrorType.VALIDATION, **kwargs)
        if field:
            self.details["field"] = field


class ToolExecutionError(AgentError):
    """Error during tool execution."""
    
    def __init__(self, message: str, tool_name: Optional[str] = None, **kwargs):
        super().__init__(message, ErrorType.TOOL_EXECUTION, **kwargs)
        if tool_name:
            self.details["tool_name"] = tool_name


class StateError(AgentError):
    """Error in state management."""
    
    def __init__(self, message: str, phase: Optional[str] = None, **kwargs):
        super().__init__(message, ErrorType.STATE_MANAGEMENT, **kwargs)
        if phase:
            self.details["phase"] = phase