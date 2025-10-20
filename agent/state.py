"""
LangGraph state definition for the agent system.
"""
from typing import Dict, List, Optional, Any, Literal, Sequence, Annotated, Union, Tuple
from typing_extensions import TypedDict
from langchain_core.messages import BaseMessage
from langgraph.graph.message import add_messages


# Artifact Encoding Strategy:
# We encode artifacts as "type|path" strings instead of using objects/dicts
# to avoid unhashable type errors during checkpoint/resume cycles.
# Strings are primitive types that survive all serialization formats
# and work perfectly with the add_unique reducer for deduplication.
def encode_artifact(type: str, path: str) -> str:
    """Encode artifact as type|path string.
    
    Args:
        type: Artifact type (qe_input, slurm_script, plot, plan, file)
        path: File path
        
    Returns:
        Encoded string in format 'type|path'
    """
    # Escape pipes in path if present
    if "|" in path:
        path = path.replace("|", "||")
    # Validate type
    if type not in ["qe_input", "slurm_script", "plot", "plan", "file"]:
        type = "file"
    return f"{type}|{path}"


def decode_artifact(artifact: str) -> Tuple[str, str]:
    """Decode artifact string to (type, path) tuple.
    
    Args:
        artifact: Encoded artifact string
        
    Returns:
        Tuple of (type, path)
    """
    if "|" not in artifact:
        # Fallback for plain path
        return ("file", artifact)
    parts = artifact.split("|", 1)  # Split on first | only
    if len(parts) != 2:
        return ("file", artifact)
    type_, path = parts[0], parts[1]
    # Unescape double pipes
    path = path.replace("||", "|")
    return (type_, path)


def add_unique(existing: list, new: list) -> list:
    """Add items avoiding duplicates with clearing support.

    Simple reducer for error messages and artifact lists.

    Special behavior:
    - If new == ["__CLEAR__"], return empty list (clears the field)
    - Otherwise, add unique items as before

    This avoids using RemoveMessage for non-message fields.
    """
    # Check for clear sentinel
    if new == ["__CLEAR__"]:
        return []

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
    
    # Generated artifacts with deduplication (simple strings: "type|path")
    artifacts: Annotated[List[str], add_unique]

    # Local artifacts for current phase (cleared at phase transitions)
    local_artifacts: Annotated[List[str], add_unique]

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

    # Generic phase sub-flow control (for all phases)
    phase_step: Union[Literal['await_approval', 'await_evidence_review', 'finalize'], None]
    phase_proposed_calls: Optional[List[dict]]  # Store raw tool_calls from LLM

    # RAG routing state (Step 1+)
    retrieval_attempts: int  # Counter for RAG retry loop (Step 2+)



def create_initial_state(
    workspace: str = "./workspace"
) -> AgentState:
    """Create initial agent state with proper reducer-compatible types."""
    return AgentState(
        phase="PLAN",
        global_messages=[],  # Will be handled by add_messages reducer
        artifacts=[],  # Will be handled by add_unique reducer
        local_artifacts=[],  # Will be handled by add_unique reducer
        errors=[],  # Will be handled by add_unique reducer
        local_messages=[],  # Will be handled by add_messages reducer
        plan=None,
        workspace=workspace,
        user_input=None,
        ui_response=None,
        phase_step=None,
        phase_proposed_calls=None,

        # New RAG fields
        retrieval_attempts=0
    )


