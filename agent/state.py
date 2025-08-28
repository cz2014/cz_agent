"""
LangGraph state definition for the agent system.
"""
from typing import Dict, List, Optional, Any, Literal, Sequence, Annotated
from typing_extensions import TypedDict
from langchain_core.messages import BaseMessage
from langgraph.graph.message import add_messages

from .errors import AgentError


def add_unique(existing: list, new: list) -> list:
    """Add items avoiding duplicates while preserving order.
    
    This reducer is essential for scientific computing where duplicate
    artifact paths or error messages would clutter the workflow state.
    """
    if not existing:
        return new if new else []
    if not new:
        return existing
    
    seen = set(existing)
    return existing + [x for x in new if x not in seen]


class AgentState(TypedDict):
    """
    State schema for the LangGraph agent.
    This defines the complete state that flows through the graph.
    
    Uses LangGraph reducers for intelligent state merging:
    - messages: Built-in add_messages handles deduplication and ordering
    - artifacts: Custom add_unique prevents duplicate file paths
    - errors: Custom add_unique prevents duplicate error messages
    """
    # Current phase in the workflow
    phase: Literal["PLAN", "PREPARE", "POSTRUN", "ARCHIVE"]
    
    # Message history for LLM context (with built-in reducer)
    messages: Annotated[Sequence[BaseMessage], add_messages]
    
    # Generated artifacts with deduplication (custom reducer)
    artifacts: Annotated[List[str], add_unique]
    
    # Accumulated errors with deduplication (custom reducer)  
    errors: Annotated[List[str], add_unique]
    
    # Approved plan from PLAN phase
    plan: Optional[Dict[str, Any]]
    
    # Working directory path
    workspace: str
    
    # Context and metadata
    context: Dict[str, Any]
    
    # LLM provider being used
    llm_provider: str
    
    # Additional fields for workflow management
    user_input: Optional[str]
    needs_approval: bool
    last_tool_result: Optional[Dict[str, Any]]
    session_id: Optional[str]
    
    # Tool calling workflow fields
    tool_proposals: Optional[List[Dict[str, Any]]]
    tool_results: Optional[List[Dict[str, Any]]]
    last_response: Optional[str]



def create_initial_state(
    workspace: str = "./workspace",
    llm_provider: str = "gemini",
    session_id: Optional[str] = None
) -> AgentState:
    """Create initial agent state with proper reducer-compatible types."""
    return AgentState(
        phase="PLAN",
        messages=[],  # Will be handled by add_messages reducer
        artifacts=[],  # Will be handled by add_unique reducer
        errors=[],  # Will be handled by add_unique reducer
        plan=None,
        workspace=workspace,
        context={},
        llm_provider=llm_provider,
        user_input=None,
        needs_approval=True,
        last_tool_result=None,
        session_id=session_id,
        tool_proposals=None,
        tool_results=None,
        last_response=None
    )


def validate_state(state: AgentState) -> List[AgentError]:
    """Validate agent state and return any errors found."""
    errors = []
    
    # Check required fields
    if not state.get("workspace"):
        from .errors import ValidationError
        errors.append(ValidationError("Workspace path is required", field="workspace"))
    
    if not state.get("phase"):
        from .errors import ValidationError
        errors.append(ValidationError("Phase is required", field="phase"))
    
    # Validate phase value
    valid_phases = ["PLAN", "PREPARE", "POSTRUN", "ARCHIVE"]
    if state.get("phase") not in valid_phases:
        from .errors import ValidationError
        errors.append(ValidationError(
            f"Invalid phase: {state.get('phase')}. Must be one of {valid_phases}",
            field="phase"
        ))
    
    # Validate messages list
    if not isinstance(state.get("messages", []), list):
        from .errors import ValidationError
        errors.append(ValidationError("Messages must be a list", field="messages"))
    
    return errors