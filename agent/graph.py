"""
LangGraph state machine definition for the cz_agent workflow.
"""
import logging
from typing import Dict, Any, List, Optional, Union
from pathlib import Path
from langgraph.graph import StateGraph, END
from langgraph.checkpoint.memory import MemorySaver
from langchain_core.messages import HumanMessage, BaseMessage
from langchain_core.callbacks import BaseCallbackHandler
from langchain_core.outputs import LLMResult

from .state import AgentState
from .nodes import (
    PlanNode, PrepareNode, 
    PostrunNode, ArchiveNode,
    GateNode  # Single universal gate class
)
from .llm_factory import get_llm, load_config, resolve_config_path


class SessionFileCallbackHandler(BaseCallbackHandler):
    """Custom callback handler to log raw LLM inputs/outputs to session.log file."""
    
    def __init__(self, log_path: Path):
        """Initialize with session.log file path."""
        super().__init__()
        self.log_path = log_path

        # Create workspace-specific logger for LLM I/O (child of workspace logger)
        # Inherits FileHandler from parent (cz_agent.{workspace_name})
        self.logger = logging.getLogger(f"cz_agent.{log_path.parent.name}.llm_io")
        self.logger.setLevel(logging.INFO)
        # Note: No file handler needed - inherits from parent logger
    
    def on_llm_start(
        self, 
        serialized: Dict[str, Any], 
        prompts: List[str], 
        **kwargs: Any
    ) -> None:
        """Log raw LLM input prompts."""
        self.logger.info("[CALLBACK] === LLM INPUT START ===")
        self.logger.info(f"[CALLBACK] Model: {serialized.get('name', 'unknown')}")
        for i, prompt in enumerate(prompts):
            self.logger.info(f"[CALLBACK] Prompt {i+1}: {prompt}")
        self.logger.info("[CALLBACK] === LLM INPUT END ===")
    
    def on_chat_model_start(
        self,
        serialized: Dict[str, Any],
        messages: List[List[BaseMessage]],
        **kwargs: Any
    ) -> None:
        """Log raw chat model input messages."""
        self.logger.info("[CALLBACK] === CHAT MODEL INPUT START ===")
        self.logger.info(f"[CALLBACK] Model: {serialized.get('name', 'unknown')}")
        for i, message_list in enumerate(messages):
            self.logger.info(f"[CALLBACK] Message batch {i+1}:")
            for j, message in enumerate(message_list):
                self.logger.info(f"[CALLBACK]   Message {j+1} [{message.__class__.__name__}]: {message.content}")
        self.logger.info("[CALLBACK] === CHAT MODEL INPUT END ===")
    
    def on_llm_end(self, response: LLMResult, **kwargs: Any) -> None:
        """Log raw LLM output responses."""
        self.logger.info("[CALLBACK] === LLM OUTPUT START ===")
        for i, generation in enumerate(response.generations):
            self.logger.info(f"[CALLBACK] Generation {i+1}:")
            for j, gen in enumerate(generation):
                self.logger.info(f"[CALLBACK]   Text {j+1}: {gen.text}")
        if response.llm_output:
            self.logger.info(f"[CALLBACK] LLM Output: {response.llm_output}")
        self.logger.info("[CALLBACK] === LLM OUTPUT END ===")
    
    def on_llm_error(
        self, 
        error: Exception, 
        **kwargs: Any
    ) -> None:
        """Log LLM errors."""
        self.logger.error(f"[CALLBACK] === LLM ERROR === {str(error)}")
    
    def on_tool_start(
        self,
        serialized: Dict[str, Any],
        input_str: str,
        **kwargs: Any
    ) -> None:
        """Log tool invocation start."""
        self.logger.info("[CALLBACK] === TOOL START ===")
        self.logger.info(f"[CALLBACK] Tool: {serialized.get('name', 'unknown')}")
        self.logger.info(f"[CALLBACK] Input: {input_str}")
        self.logger.info("[CALLBACK] === TOOL START END ===")

    def on_tool_end(
        self,
        output: Any,
        **kwargs: Any
    ) -> None:
        """Log tool execution result."""
        import json
        
        self.logger.info("[CALLBACK] === TOOL OUTPUT ===")
        
        # Handle different output formats
        if hasattr(output, 'content'):
            # It's a ToolMessage from LangGraph
            self.logger.info(f"[CALLBACK] Tool: {getattr(output, 'name', 'unknown')}")
            
            # Content should now be automatically serialized by LangGraph
            try:
                content = output.content
                if isinstance(content, str):
                    # Parse JSON string to pretty print
                    parsed = json.loads(content)
                    self.logger.info(f"[CALLBACK] Output: {json.dumps(parsed, indent=2)}")
                elif isinstance(content, dict):
                    # Already a dict from Pydantic serialization
                    self.logger.info(f"[CALLBACK] Output: {json.dumps(content, indent=2)}")
                else:
                    self.logger.info(f"[CALLBACK] Output: {content}")
            except Exception:
                self.logger.info(f"[CALLBACK] Output: {output.content}")
        else:
            self.logger.info(f"[CALLBACK] Output: {output}")
        
        self.logger.info("[CALLBACK] === TOOL OUTPUT END ===")
    
    def on_tool_error(
        self,
        error: Union[Exception, KeyboardInterrupt],
        **kwargs: Any
    ) -> None:
        """Log tool execution errors including validation failures."""
        self.logger.info("[CALLBACK] === TOOL ERROR ===")
        self.logger.info(f"[CALLBACK] Error Type: {type(error).__name__}")
        self.logger.info(f"[CALLBACK] Error Message: {str(error)}")
        self.logger.info("[CALLBACK] === TOOL ERROR END ===")


class AgentGraph:
    """Main LangGraph state machine for the agent workflow."""
    
    def __init__(self, llm_provider: str = "gemini", config_path: Optional[str] = None, llm=None,
                 db_path: str = "./agent_state.db"):
        """Initialize graph with dependency injection support.
        
        Args:
            llm_provider: Provider name (gemini, deepseek, local)
            config_path: Path to config file
            llm: Optional pre-built LLM for testing (dependency injection)
        """
        self.llm_provider = llm_provider
        self.config_path = config_path or resolve_config_path("llm_config.yaml")

        # Load config once and cache it
        self.config = load_config(self.config_path)

        # Load plugin definitions once for PREPARE and POSTRUN phases
        try:
            with open(resolve_config_path("plugins.yaml"), 'r') as f:
                self.config['plugins_yaml'] = f.read()
        except (FileNotFoundError, IOError):
            self.config['plugins_yaml'] = ""

        # Use injected LLM (for testing) or create via factory
        self.llm = llm or get_llm(llm_provider, self.config_path)
        
        if not self.llm:
            raise ValueError(f"Failed to initialize LLM for provider: {llm_provider}")
        
        # Initialize session callback handler
        self.session_callback_handler = None

        # Store workspace name (will be set during _setup_environment)
        self.workspace_name = "default"

        # Initialize nodes with default workspace_name (will be updated later)
        self.plan_node = PlanNode(llm=self.llm, config=self.config, workspace_name=self.workspace_name)
        self.prepare_node = PrepareNode(llm=self.llm, config=self.config, workspace_name=self.workspace_name)
        self.postrun_node = PostrunNode(llm=self.llm, config=self.config, workspace_name=self.workspace_name)
        self.archive_node = ArchiveNode(llm=self.llm, config=self.config, workspace_name=self.workspace_name)

        # Initialize single universal gate node with LLM and config
        self.gate_node = GateNode(llm=self.llm, config=self.config, workspace_name=self.workspace_name)
        
        # Build the graph
        self.graph = self._build_graph()

        # Setup checkpointer based on db_path
        from contextlib import AsyncExitStack
        self._checkpoint_stack = AsyncExitStack()
        self.compiled_graph = None

        if db_path == "in_memory":
            # User explicitly wants memory-only
            from langgraph.checkpoint.memory import MemorySaver
            self.checkpointer = MemorySaver()
            self._checkpointer_ctx = None
            self.compiled_graph = self.graph.compile(checkpointer=self.checkpointer)
        else:
            # Use AsyncSqliteSaver - let it fail if not available
            from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver
            self._checkpointer_ctx = AsyncSqliteSaver.from_conn_string(db_path)
            self.checkpointer = None  # Will be set when context entered
    
    def _build_graph(self) -> StateGraph:
        """Build the LangGraph state machine."""
        # Create the graph
        workflow = StateGraph(AgentState)
        
        # Add all compute/gate node pairs
        workflow.add_node("plan_compute", self.plan_node.execute)
        workflow.add_node("plan_gate", self.gate_node.execute)
        
        workflow.add_node("prepare_compute", self.prepare_node.execute)
        workflow.add_node("prepare_gate", self.gate_node.execute)
        
        workflow.add_node("postrun_compute", self.postrun_node.execute)
        workflow.add_node("postrun_gate", self.gate_node.execute)
        
        workflow.add_node("archive_compute", self.archive_node.execute)
        workflow.add_node("archive_gate", self.gate_node.execute)
        
        # Define entry point - start with plan compute
        workflow.set_entry_point("plan_compute")
        
        # Add unconditional edges (compute always goes to gate)
        workflow.add_edge("plan_compute", "plan_gate")
        workflow.add_edge("prepare_compute", "prepare_gate")
        workflow.add_edge("postrun_compute", "postrun_gate")
        workflow.add_edge("archive_compute", "archive_gate")
        
        # Conditional edges from plan_gate
        workflow.add_conditional_edges(
            "plan_gate",
            self._route_from_plan_gate,
            {
                "plan_compute": "plan_compute",      # Refine
                "prepare_compute": "prepare_compute", # Proceed  
                "end": END                            # Quit
            }
        )
        
        # Conditional edges from prepare_gate
        workflow.add_conditional_edges(
            "prepare_gate",
            self._route_from_prepare_gate,
            {
                "prepare_compute": "prepare_compute",   # Refine
                "postrun_compute": "postrun_compute",   # Proceed
                "plan_compute": "plan_compute",         # Return to plan
                "end": END                              # Quit
            }
        )
        
        # Conditional edges from postrun_gate
        workflow.add_conditional_edges(
            "postrun_gate",
            self._route_from_postrun_gate,
            {
                "postrun_compute": "postrun_compute",   # Refine
                "archive_compute": "archive_compute",   # Proceed
                "plan_compute": "plan_compute",         # Return to plan
                "end": END                              # Quit
            }
        )
        
        # Conditional edges from archive_gate
        workflow.add_conditional_edges(
            "archive_gate",
            self._route_from_archive_gate,
            {
                "archive_compute": "archive_compute",   # Refine (rare)
                "plan_compute": "plan_compute",         # Return to plan
                "end": END                              # Complete
            }
        )
        
        return workflow
    
    def _route_from_plan_gate(self, state: AgentState) -> str:
        """Route from plan gate based on phase."""
        phase = state.get("phase", "PLAN")
        
        if phase == "PREPARE":
            return "prepare_compute"
        elif phase == "END":
            return "end"
        else:
            # phase == "PLAN" means refine
            return "plan_compute"
    
    def _route_from_prepare_gate(self, state: AgentState) -> str:
        """Route from prepare gate based on phase."""
        phase = state.get("phase", "PREPARE")
        
        if phase == "POSTRUN":
            return "postrun_compute"
        elif phase == "PLAN":
            return "plan_compute"
        elif phase == "END":
            return "end"
        else:
            # phase == "PREPARE" means refine
            return "prepare_compute"
    
    def _route_from_postrun_gate(self, state: AgentState) -> str:
        """Route from postrun gate based on phase."""
        phase = state.get("phase", "POSTRUN")
        
        if phase == "ARCHIVE":
            return "archive_compute"
        elif phase == "PLAN":
            return "plan_compute"
        elif phase == "END":
            return "end"
        else:
            # phase == "POSTRUN" means refine
            return "postrun_compute"
    
    def _route_from_archive_gate(self, state: AgentState) -> str:
        """Route from archive gate based on phase."""
        phase = state.get("phase", "ARCHIVE")
        
        if phase == "PLAN":
            return "plan_compute"
        elif phase == "END":
            return "end"
        else:
            # phase == "ARCHIVE" means refine (rare)
            return "archive_compute"

    async def _ensure_compiled(self):
        """Lazily compile graph with async checkpointer if needed."""
        if self.compiled_graph:
            return

        if self._checkpointer_ctx:
            # Enter async context and get the actual checkpointer
            self.checkpointer = await self._checkpoint_stack.enter_async_context(
                self._checkpointer_ctx
            )
        elif self.checkpointer is None:
            # Should not happen, but safety fallback
            from langgraph.checkpoint.memory import MemorySaver
            self.checkpointer = MemorySaver()

        self.compiled_graph = self.graph.compile(checkpointer=self.checkpointer)

    async def aclose(self):
        """Close async resources cleanly."""
        await self._checkpoint_stack.aclose()


    def _setup_environment(self, workspace: str) -> None:
        """Setup workspace and logging - used by both initial and resume paths."""
        import os
        import logging
        from pathlib import Path

        # Ensure AGENT_WORKSPACE is set for this workspace
        if not os.environ.get('AGENT_WORKSPACE'):
            os.environ['AGENT_WORKSPACE'] = str(Path(workspace).resolve())

        log_path = Path(workspace) / "session.log"
        log_path.parent.mkdir(parents=True, exist_ok=True)

        # Extract workspace name for logger namespacing
        workspace_name = log_path.parent.name

        # Update workspace_name for all nodes (enables workspace-aware logging)
        if self.workspace_name != workspace_name:
            self.workspace_name = workspace_name
            self.plan_node.workspace_name = workspace_name
            self.prepare_node.workspace_name = workspace_name
            self.postrun_node.workspace_name = workspace_name
            self.archive_node.workspace_name = workspace_name
            self.gate_node.workspace_name = workspace_name

        # Setup session callback handler for LLM I/O logging if not already set
        if self.session_callback_handler is None:
            # Always append to existing log (never truncate)
            # Tests and users can manually delete if they want a fresh log
            self.session_callback_handler = SessionFileCallbackHandler(log_path)

        # Configure logging to always include file handler for other events
        # Use workspace-specific logger (not global root) to prevent handler accumulation
        root_logger = logging.getLogger(f"cz_agent.{workspace_name}")
        file_handler_exists = any(
            isinstance(handler, logging.FileHandler) and
            getattr(handler, 'baseFilename', None) == str(log_path.resolve())
            for handler in root_logger.handlers
        )

        if not file_handler_exists:
            # Add file handler to workspace-specific logger
            file_handler = logging.FileHandler(log_path, mode='a')
            file_handler.setLevel(logging.INFO)
            file_handler.setFormatter(logging.Formatter('%(asctime)s - %(message)s'))
            root_logger.addHandler(file_handler)
            root_logger.setLevel(logging.INFO)
            # Prevent propagation to global root logger to avoid duplicate entries
            root_logger.propagate = False

    async def process_turn(
        self,
        session_id: str = "default",
        workspace: str = "./workspace",
        user_input: str = None,
        resume_data: dict = None
    ) -> Dict[str, Any]:
        """Process a turn of conversation - either initial input or resume.

        Args:
            session_id: Session ID for checkpointing
            workspace: Workspace directory
            user_input: Initial user input (if starting fresh)
            resume_data: Resume data (if resuming from interrupt)

        Returns:
            Response dictionary with phase, artifacts, errors, etc.
        """
        # Validate exactly one input type is provided
        if (user_input is None) == (resume_data is None):
            raise ValueError("Exactly one of user_input or resume_data must be provided")

        # Ensure graph is compiled with async checkpointer
        await self._ensure_compiled()

        # Setup workspace and logging for both paths
        self._setup_environment(workspace)
        # Build config with callbacks
        config = {"configurable": {"thread_id": session_id}}
        if self.session_callback_handler is not None:
            config["callbacks"] = [self.session_callback_handler]

        import logging
        logger = logging.getLogger(f"cz_agent.{self.workspace_name}.session")

        try:

            if resume_data:
                # Resume path
                action = resume_data.get('action', 'unknown')
                if action == 'refine' and resume_data.get('feedback'):
                    logger.info(f"[USER] === REFINE: {resume_data['feedback']} ===")
                else:
                    logger.info(f"[USER] === RESUME: {action} ===")
                from langgraph.types import Command
                result = await self.compiled_graph.ainvoke(
                    Command(resume=resume_data), config
                )
            else:
                # Initial input path
                logger.info(f"[USER] === INPUT: {user_input} ===")

                # Get or create state
                from .state import create_initial_state
                current_state = await self.compiled_graph.aget_state(config)
                state = current_state.values if current_state.values else create_initial_state(workspace)

                # Update with user input
                state["user_input"] = user_input
                updated_state = {
                    **state,
                    "local_messages": [HumanMessage(content=user_input)]
                }

                result = await self.compiled_graph.ainvoke(updated_state, config)
            # Return result as-is (already properly formatted)
            return {
                "response": result.get("ui_response", "Processing..."),
                "phase": result.get("phase"),
                "artifacts": result.get("artifacts", []),
                "errors": result.get("errors", []),
                "__interrupt__": result.get("__interrupt__", None)
            }

        except Exception as e:
            return {
                "response": f"Error: {str(e)}",
                "phase": "UNKNOWN",
                "artifacts": [],
                "errors": [str(e)],
                "__interrupt__": None
            }


    async def get_state(self, session_id: str = "default") -> Optional[AgentState]:
        """Get current state for a session."""
        try:
            config = {"configurable": {"thread_id": session_id}}
            current_state = await self.compiled_graph.aget_state(config)
            return current_state.values if current_state.values else None
        except Exception:
            return None
    



def create_agent_graph(
    llm_provider: str = "gemini",
    config_path: Optional[str] = None,
    llm=None,
    db_path: str = "./agent_state.db"
) -> AgentGraph:
    """Create and configure the agent graph with dependency injection support.

    Args:
        llm_provider: Provider name (gemini, deepseek, local)
        config_path: Path to config file
        llm: Optional pre-built LLM for testing
        db_path: Database path for checkpoints (use 'in_memory' for RAM-only)

    Returns:
        Configured AgentGraph instance
    """
    return AgentGraph(llm_provider, config_path, llm, db_path)