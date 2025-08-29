"""
LangGraph state machine definition for the cz_agent workflow.
"""
from typing import Dict, Any, List, Optional
from langgraph.graph import StateGraph, END
from langgraph.checkpoint.memory import MemorySaver
from langchain_core.messages import HumanMessage

from .state import AgentState
from .nodes import PlanNode, PrepareNode, PostrunNode, ArchiveNode
from .llm_factory import get_llm, load_config


class AgentGraph:
    """Main LangGraph state machine for the agent workflow."""
    
    def __init__(self, llm_provider: str = "gemini", config_path: Optional[str] = None, llm=None, enable_debug_stream: bool = False):
        """Initialize graph with dependency injection support.
        
        Args:
            llm_provider: Provider name (gemini, deepseek, local)
            config_path: Path to config file
            llm: Optional pre-built LLM for testing (dependency injection)
            enable_debug_stream: Whether to enable debug streaming (default: False for performance)
        """
        self.llm_provider = llm_provider
        self.config_path = config_path or "profiles/llm_config.yaml"
        self.enable_debug_stream = enable_debug_stream
        
        # Load config once and cache it
        self.config = load_config(self.config_path)
        
        # Use injected LLM (for testing) or create via factory
        self.llm = llm or get_llm(llm_provider, self.config_path)
        
        if not self.llm:
            raise ValueError(f"Failed to initialize LLM for provider: {llm_provider}")
        
        # Initialize all nodes with shared LLM and config
        # Nodes are now lightweight - no I/O or side effects
        self.plan_node = PlanNode(llm=self.llm, config=self.config)
        self.prepare_node = PrepareNode(llm=self.llm, config=self.config)
        self.postrun_node = PostrunNode(llm=self.llm, config=self.config)
        self.archive_node = ArchiveNode(llm=self.llm, config=self.config)
        
        # Build the graph
        self.graph = self._build_graph()
        
        # Add persistent memory for checkpointing
        try:
            from langgraph.checkpoint.sqlite import SqliteSaver
            self.checkpointer = SqliteSaver.from_conn_string("agent_state.db")
        except ImportError:
            # Fallback to in-memory checkpointer
            print("Warning: SQLite checkpointer not available, using memory")
            self.checkpointer = MemorySaver()
        
        self.compiled_graph = self.graph.compile(checkpointer=self.checkpointer)
    
    def _build_graph(self) -> StateGraph:
        """Build the LangGraph state machine."""
        # Create the graph
        workflow = StateGraph(AgentState)
        
        # Add nodes
        workflow.add_node("plan", self.plan_node.execute)
        workflow.add_node("prepare", self.prepare_node.execute)
        workflow.add_node("postrun", self.postrun_node.execute)
        workflow.add_node("archive", self.archive_node.execute)
        
        # Define entry point
        workflow.set_entry_point("plan")
        
        # Add conditional edges based on user intent and state
        workflow.add_conditional_edges(
            "plan",
            self._route_from_plan,
            {
                "prepare": "prepare",
                "postrun": "postrun",
                "archive": "archive",
                "stay": "plan",
                "end": END
            }
        )
        
        workflow.add_conditional_edges(
            "prepare",
            self._route_from_prepare,
            {
                "postrun": "postrun",
                "plan": "plan",
                "archive": "archive",
                "stay": "prepare",
                "end": END
            }
        )
        
        workflow.add_conditional_edges(
            "postrun",
            self._route_from_postrun,
            {
                "plan": "plan",
                "prepare": "prepare",
                "archive": "archive",
                "stay": "postrun",
                "end": END
            }
        )
        
        workflow.add_conditional_edges(
            "archive",
            self._route_from_archive,
            {
                "plan": "plan",
                "end": END
            }
        )
        
        return workflow
    
    def _route_from_plan(self, state: AgentState) -> str:
        """Determine next step from PLAN phase."""
        # The node itself handles approval via interrupts
        # Router just follows the phase set by the node
        phase = state.get("phase", "PLAN")
        
        if phase == "PREPARE":
            return "prepare"
        elif phase == "ARCHIVE":
            return "archive"
        elif phase == "POSTRUN":
            return "postrun"
        else:
            return "stay"  # Stay in PLAN by default
    
    
    def _route_from_prepare(self, state: AgentState) -> str:
        """Determine next step from PREPARE phase."""
        # The node itself handles HPC wait via interrupts
        # Router just follows the phase set by the node
        phase = state.get("phase", "PREPARE")
        
        if phase == "POSTRUN":
            return "postrun"
        elif phase == "PLAN":
            return "plan"
        elif phase == "ARCHIVE":
            return "archive"
        else:
            return "stay"  # Stay in PREPARE by default
    
    def _route_from_postrun(self, state: AgentState) -> str:
        """Determine next step from POSTRUN phase."""
        user_input = state.get("user_input", "").lower()
        
        if "plan" in user_input or "new" in user_input:
            return "plan"
        elif "prepare" in user_input or "generate" in user_input or "more" in user_input:
            return "prepare"
        elif "archive" in user_input or "done" in user_input or "finish" in user_input:
            return "archive"
        elif "end" in user_input or "quit" in user_input:
            return "end"
        
        # Default: stay in postrun for iterative analysis
        return "stay"
    
    def _route_from_archive(self, state: AgentState) -> str:
        """Determine next step from ARCHIVE phase."""
        user_input = state.get("user_input", "").lower()
        
        if "plan" in user_input or "new" in user_input or "start" in user_input:
            return "plan"
        
        # Default: end after archive
        return "end"
    
    async def process_user_input(
        self,
        user_input: str,
        session_id: str = "default",
        workspace: str = "./workspace"
    ) -> Dict[str, Any]:
        """
        Process user input through the graph workflow.
        
        Args:
            user_input: User message/command
            session_id: Session ID for checkpointing
            workspace: Workspace directory
            
        Returns:
            Response from the workflow
        """
        # Setup logging to capture debug stream
        import logging
        import asyncio
        from pathlib import Path
        
        log_path = Path(workspace) / "session.log"
        log_path.parent.mkdir(parents=True, exist_ok=True)
        
        # Configure logging to always include file handler
        # Check if our specific file handler already exists to avoid duplicates
        root_logger = logging.getLogger()
        file_handler_exists = any(
            isinstance(handler, logging.FileHandler) and 
            getattr(handler, 'baseFilename', None) == str(log_path.resolve())
            for handler in root_logger.handlers
        )
        
        if not file_handler_exists:
            # Add file handler to existing logging setup
            file_handler = logging.FileHandler(log_path, mode='a')
            file_handler.setLevel(logging.INFO)
            file_handler.setFormatter(logging.Formatter('%(asctime)s - %(message)s'))
            root_logger.addHandler(file_handler)
            root_logger.setLevel(min(root_logger.level, logging.INFO))
        
        logger = logging.getLogger("langgraph.execution")
        logger.info(f"=== User Input: {user_input} ===")
        
        try:
            # Get current state or create initial state
            config = {"configurable": {"thread_id": session_id}}
            
            try:
                current_state = self.compiled_graph.get_state(config)
                if current_state.values:
                    state = current_state.values
                else:
                    # Create initial state
                    from .state import create_initial_state
                    state = create_initial_state(workspace, self.llm_provider, session_id)
            except Exception:
                # Create initial state if no existing state
                from .state import create_initial_state
                state = create_initial_state(workspace, self.llm_provider, session_id)
            
            # Update state with user input and add proper message
            state["user_input"] = user_input
            
            # Use reducer-friendly state update for messages
            updated_state = {
                **state,
                "messages": [HumanMessage(content=user_input)]  # Reducer will merge
            }
            
            # Choose execution mode: debug stream OR direct invocation (not both)
            if self.enable_debug_stream:
                # Run with debug logging (slower but with detailed logs)
                async for chunk in self.compiled_graph.astream(updated_state, config, stream_mode="debug"):
                    logger.info(f"Debug: {chunk}")
                # Get the actual final state after debug streaming completes
                final_state = self.compiled_graph.get_state(config).values or {}
                result = final_state
            else:
                # Run without debug overhead (faster)
                result = await self.compiled_graph.ainvoke(updated_state, config)
            
            return {
                "response": result.get("last_response", "Processing..."),
                "phase": result.get("phase"),
                "artifacts": result.get("artifacts", []),
                "errors": result.get("errors", []),
                "__interrupt__": result.get("__interrupt__", None)  # Include interrupts
            }
            
        except Exception as e:
            return {
                "response": f"Error processing request: {str(e)}",
                "phase": state.get("phase", "UNKNOWN"),
                "artifacts": [],
                "errors": [str(e)],
                "__interrupt__": None
            }
    
    def get_state(self, session_id: str = "default") -> Optional[AgentState]:
        """Get current state for a session."""
        try:
            config = {"configurable": {"thread_id": session_id}}
            current_state = self.compiled_graph.get_state(config)
            return current_state.values if current_state.values else None
        except Exception:
            return None
    
    async def resume_from_interrupt(self, resume_data: dict, session_id: str = "default") -> Dict[str, Any]:
        """Resume graph execution from an interrupt with provided data."""
        try:
            config = {"configurable": {"thread_id": session_id}}
            from langgraph.types import Command
            
            # Resume with the provided data
            result = await self.compiled_graph.ainvoke(Command(resume=resume_data), config)
            
            return {
                "response": result.get("last_response", "Resumed processing..."),
                "phase": result.get("phase"),
                "artifacts": result.get("artifacts", []),
                "errors": result.get("errors", []),
                "__interrupt__": result.get("__interrupt__", None)
            }
            
        except Exception as e:
            return {
                "response": f"Error resuming from interrupt: {str(e)}",
                "phase": "UNKNOWN",
                "artifacts": [],
                "errors": [str(e)],
                "__interrupt__": None
            }
    



def create_agent_graph(
    llm_provider: str = "gemini",
    config_path: Optional[str] = None,
    llm=None,
    enable_debug_stream: bool = False
) -> AgentGraph:
    """Create and configure the agent graph with dependency injection support.
    
    Args:
        llm_provider: Provider name (gemini, deepseek, local)
        config_path: Path to config file
        llm: Optional pre-built LLM for testing
        enable_debug_stream: Whether to enable debug streaming
        
    Returns:
        Configured AgentGraph instance
    """
    return AgentGraph(llm_provider, config_path, llm, enable_debug_stream)