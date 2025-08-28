"""
LangGraph state machine definition for the cz_agent workflow.
"""
from typing import Dict, Any, List, Optional
from langgraph.graph import StateGraph, END
from langgraph.checkpoint.memory import MemorySaver
from langchain_core.messages import HumanMessage

from .state import AgentState
from .nodes import PlanNode, PrepareNode, PostrunNode, ArchiveNode
from .errors import StateError, AgentError


class AgentGraph:
    """Main LangGraph state machine for the agent workflow."""
    
    def __init__(self, llm_provider: str = "gemini", config_path: Optional[str] = None):
        self.llm_provider = llm_provider
        self.config_path = config_path
        
        # Initialize nodes
        self.plan_node = PlanNode(llm_provider, config_path)
        self.prepare_node = PrepareNode(llm_provider, config_path)
        self.postrun_node = PostrunNode(llm_provider, config_path)
        self.archive_node = ArchiveNode(llm_provider, config_path)
        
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
        # Check for explicit user transition request
        user_input = state.get("user_input", "").lower()
        
        if "archive" in user_input or "quit" in user_input or "exit" in user_input:
            return "archive"
        elif "postrun" in user_input or "parse" in user_input or "analyze" in user_input:
            return "postrun"
        elif self._is_plan_approved(state) or "approve" in user_input or "generate" in user_input:
            return "prepare"
        elif "end" in user_input or "done" in user_input:
            return "end"
        
        # Stay in plan if approval is still needed
        if state.get("needs_approval", True):
            return "stay"
        
        # Default: move to prepare if approved
        return "prepare" if self._is_plan_approved(state) else "stay"
    
    def _is_plan_approved(self, state: AgentState) -> bool:
        """Check if current plan is approved."""
        return state.get("plan") is not None and not state.get("needs_approval", True)
    
    def _route_from_prepare(self, state: AgentState) -> str:
        """Determine next step from PREPARE phase."""
        user_input = state.get("user_input", "").lower()
        
        if "plan" in user_input or "change" in user_input or "modify" in user_input:
            return "plan"
        elif "archive" in user_input or "quit" in user_input:
            return "archive"
        elif "postrun" in user_input or "parse" in user_input or "results" in user_input:
            return "postrun"
        elif "end" in user_input or "done" in user_input:
            return "end"
        
        # Default: stay in prepare unless user indicates otherwise
        return "stay"
    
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
            
            # Process through the graph (streaming supported via astream method)
            result = await self.compiled_graph.ainvoke(updated_state, config)
            
            return {
                "response": result.get("last_response", "Processing..."),
                "phase": result.get("phase"),
                "artifacts": result.get("artifacts", []),
                "errors": result.get("errors", []),
                "needs_approval": result.get("needs_approval", False)
            }
            
        except Exception as e:
            return {
                "response": f"Error processing request: {str(e)}",
                "phase": state.get("phase", "UNKNOWN"),
                "artifacts": [],
                "errors": [str(e)],
                "needs_approval": False
            }
    
    def get_state(self, session_id: str = "default") -> Optional[AgentState]:
        """Get current state for a session."""
        try:
            config = {"configurable": {"thread_id": session_id}}
            current_state = self.compiled_graph.get_state(config)
            return current_state.values if current_state.values else None
        except Exception:
            return None
    
    async def stream_user_input(
        self,
        user_input: str,
        session_id: str = "default",
        workspace: str = "./workspace"
    ):
        """Stream user input processing for real-time updates."""
        try:
            # Get current state or create initial state
            config = {"configurable": {"thread_id": session_id}}
            
            try:
                current_state = self.compiled_graph.get_state(config)
                if current_state.values:
                    state = current_state.values
                else:
                    from .state import create_initial_state
                    state = create_initial_state(workspace, self.llm_provider, session_id)
            except Exception:
                from .state import create_initial_state
                state = create_initial_state(workspace, self.llm_provider, session_id)
            
            # Update state with user input and add proper message
            state["user_input"] = user_input
            
            updated_state = {
                **state,
                "messages": [HumanMessage(content=user_input)]
            }
            
            # Stream through the graph
            async for chunk in self.compiled_graph.astream(updated_state, config):
                yield chunk
                
        except Exception as e:
            yield {"error": str(e)}



def create_agent_graph(
    llm_provider: str = "gemini",
    config_path: Optional[str] = None
) -> AgentGraph:
    """Create and configure the agent graph."""
    return AgentGraph(llm_provider, config_path)