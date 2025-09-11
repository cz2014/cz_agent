"""
LangGraph state definition for the agent system.
"""
from typing import Dict, List, Optional, Any, Literal, Sequence, Annotated, Union
from typing_extensions import TypedDict
from langchain_core.messages import BaseMessage
from langgraph.graph.message import add_messages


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
    - global_messages: Built-in add_messages handles deduplication and ordering
    - artifacts: Custom add_unique prevents duplicate file paths
    - errors: Custom add_unique prevents duplicate error messages
    """
    # Current phase in the workflow
    phase: Literal["PLAN", "PREPARE", "POSTRUN", "ARCHIVE"]
    
    # Message history for LLM context (with built-in reducer)
    global_messages: Annotated[Sequence[BaseMessage], add_messages]
    
    # Generated artifacts with deduplication (custom reducer)
    artifacts: Annotated[List[str], add_unique]
    
    # Accumulated errors with deduplication (custom reducer)  
    errors: Annotated[List[str], add_unique]
    
    # Approved plan from PLAN phase
    plan: Optional[Dict[str, Any]]
    
    # Working directory path
    workspace: str
    
    # Additional fields for workflow management
    user_input: Optional[str]
    
    # UI response for CLI display
    ui_response: Optional[str]
    
    # Local conversation for current phase
    local_messages: Annotated[Sequence[BaseMessage], add_messages]
    
    # Pending data for gate nodes to pass between compute and interrupt
    pending_global_message: Optional[str]
    pending_assistant_msg: Optional[BaseMessage]
    
    # PREPARE sub-flow control
    prepare_step: Union[Literal['await_approval', 'finalize'], None]
    prepare_proposed_calls: Optional[List[dict]]  # Store raw tool_calls from LLM



def create_initial_state(
    workspace: str = "./workspace"
) -> AgentState:
    """Create initial agent state with proper reducer-compatible types."""
    return AgentState(
        phase="PLAN",
        global_messages=[],  # Will be handled by add_messages reducer
        artifacts=[],  # Will be handled by add_unique reducer
        errors=[],  # Will be handled by add_unique reducer
        local_messages=[],  # Will be handled by add_messages reducer
        plan=None,
        workspace=workspace,
        user_input=None,
        ui_response=None,
        pending_global_message=None,
        pending_assistant_msg=None,
        prepare_step=None,
        prepare_proposed_calls=None
    )


