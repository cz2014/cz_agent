"""
LangGraph nodes for each phase of the workflow.
"""
import json
import datetime
import logging
from typing import Dict, Any, Optional, List
from pathlib import Path
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langgraph.types import interrupt, Command

from .state import AgentState
from .formatters import format_plan_summary
from .tools import get_tools_for_phase
from .schemas import QEPlan, PlanAnalysis

# Import MCP functions directly
from mcp_tools.core import fs_workspace

# Module logger
logger = logging.getLogger("cz_agent.nodes")



class BaseNode:
    """Base class for workflow nodes with dependency injection."""
    
    def __init__(self, node_name: str = "base", llm=None, config: Optional[Dict[str, Any]] = None):
        """Initialize node with injected dependencies.
        
        Args:
            node_name: Name of this node/phase
            llm: Pre-built LLM instance (shared across nodes)
            config: Pre-loaded configuration dict
        """
        self.node_name = node_name
        self.llm = llm  # Injected, not created here
        self.config = config or {}
        
        # Get tools for this phase (lightweight operation, no I/O)
        self.tools = get_tools_for_phase(node_name)
        
        # Don't bind tools yet - do it lazily via property
        self._llm_with_tools = None
    
    @property
    def llm_with_tools(self):
        """Lazy binding of tools to LLM.
        
        This is a cheap operation that wraps the existing LLM,
        not creating a new client. Done on first access only.
        """
        if self._llm_with_tools is None and self.llm:
            if self.tools:
                self._llm_with_tools = self.llm.bind_tools(self.tools)
            else:
                self._llm_with_tools = self.llm
        return self._llm_with_tools
    
    def _get_system_prompt(self) -> str:
        """Get system prompt from injected config."""
        prompts = self.config.get("system_prompts", {})
        phase_key = f"{self.node_name}_phase"
        return prompts.get(phase_key, f"You are a helpful assistant in the {self.node_name.upper()} phase.")
    
    def execute(self, state: AgentState) -> dict:
        """Execute the node logic. Returns partial state updates."""
        raise NotImplementedError
    
    
    def _build_error_update(self, error: str, response: str) -> dict:
        """Build state update for error handling without adding to messages."""
        return {
            "errors": [error],
            # Removed messages to prevent conversation growth
            "last_response": response
        }
    
    def _invoke_structured_llm(self, schema, messages, context_info=""):
        """Helper to invoke LLM with structured output and capture parsing errors."""
        try:
            # Use include_raw=True to capture both parsed and raw output
            structured_llm = self.llm.with_structured_output(schema, include_raw=True)
            result = structured_llm.invoke(messages)
            
            # Log raw response to session.log for debugging
            llm_logger = logging.getLogger("cz_agent.llm_io")
            if isinstance(result, dict) and "raw" in result:
                llm_logger.info("=== LLM RAW (structured) ===")
                raw_content = result.get("raw")
                
                # For AIMessage-like objects, log content, tool_calls, and additional_kwargs
                if raw_content is not None and hasattr(raw_content, "content"):
                    llm_logger.info(f"Content: {raw_content.content}")
                    
                    # Log tool calls if present (main structured output mechanism)
                    if hasattr(raw_content, "tool_calls") and raw_content.tool_calls:
                        llm_logger.info(f"Tool calls: {raw_content.tool_calls}")
                    
                    # Log additional_kwargs (may contain function_call for some providers)
                    if hasattr(raw_content, "additional_kwargs") and raw_content.additional_kwargs:
                        llm_logger.info(f"Additional kwargs: {raw_content.additional_kwargs}")
                    
                    # If both content and tool_calls are empty/None, indicate this
                    if (not raw_content.content and 
                        (not hasattr(raw_content, "tool_calls") or not raw_content.tool_calls) and
                        (not hasattr(raw_content, "additional_kwargs") or not raw_content.additional_kwargs)):
                        llm_logger.info("Note: Content, tool_calls, and additional_kwargs are all empty")
                        
                elif isinstance(raw_content, (dict, list, str)):
                    llm_logger.info(f"Raw: {raw_content}")
                elif raw_content is None:
                    llm_logger.info("Raw: None (empty response)")
                else:
                    llm_logger.info(f"Raw (repr): {repr(raw_content)}")
                
                # Log parsed result if available
                parsed_result = result.get("parsed")
                if parsed_result:
                    llm_logger.info("=== LLM PARSED (structured) ===")
                    if hasattr(parsed_result, "model_dump_json"):
                        llm_logger.info(parsed_result.model_dump_json())
                    else:
                        llm_logger.info(f"Parsed: {parsed_result}")
                
                # Log parsing error if present (before raising)
                if result.get("parsing_error"):
                    llm_logger.error(f"=== LLM PARSING ERROR (structured) ===")
                    llm_logger.error(f"Parsing error: {result.get('parsing_error')}")
            
            # Check if we got a dict with raw/parsed/parsing_error structure
            if isinstance(result, dict) and "raw" in result:
                if result.get("parsing_error"):
                    logger.error(f"Structured output parsing failed {context_info}: {result.get('parsing_error')}")
                    logger.debug(f"Raw output that failed to parse: {result.get('raw')}")
                    raise ValueError(f"Failed to parse LLM output: {result.get('parsing_error')}")
                return result.get("parsed")
            
            # Direct result (no parsing error info available)
            return result
        except Exception as e:
            logger.exception(f"Structured LLM invocation failed {context_info}")
            raise


class PlanNode(BaseNode):
    """PLAN phase: intake, plan proposal, and approval."""
    
    def __init__(self, llm=None, config: Optional[Dict[str, Any]] = None):
        super().__init__("plan", llm, config)
    
    def execute(self, state: AgentState) -> dict:
        """Execute planning phase with interrupt-based approval."""
        # Setup workspace if needed
        workspace_result = fs_workspace(state["workspace"])
        if not workspace_result.ok:
            error_msg = f"Workspace setup failed: {workspace_result.errors}"
            return {"phase": "PLAN", **self._build_error_update(error_msg, "Failed to setup workspace. Please check the path and permissions.")}
        
        # Get conversation messages for refinement loop
        messages = list(state.get("messages", []))
        user_input = state.get("user_input", "")
        
        # User message already added by graph.py at entry point - no need to add again
        
        # Refinement loop with interrupt (with iteration limit from config to prevent infinite LLM calls)
        max_refinements = self.config.get("request", {}).get("max_refinements", 1)
        refinement_count = 0
        
        while refinement_count < max_refinements:
            refinement_count += 1
            
            # Generate or refine plan (this can raise errors now)
            plan, tool_proposals = self._generate_or_refine_plan(state, messages)
            
            # Save plan to file
            plan_path = Path(state["workspace"]) / "manifests" / "plan.json"
            plan_path.parent.mkdir(parents=True, exist_ok=True)
            with open(plan_path, 'w') as f:
                json.dump(plan, f, indent=2)
            
            # Interrupt for user review
            try:
                user_response = interrupt({
                    "type": "plan_review",
                    "plan": plan,
                    "tool_proposals": tool_proposals
                })
                
                # Handle user response
                if user_response["action"] == "approve":
                    break  # Exit refinement loop
                else:
                    # Add refinement feedback to conversation
                    messages.append(HumanMessage(content=user_response["feedback"]))
                    
            except Exception as interrupt_error:
                # Handle interrupt failure (e.g., in test environment)
                break
        
        # If we've exhausted refinement attempts, proceed with last plan
        if refinement_count >= max_refinements:
            pass
        
        # Plan approved - signal transition to PREPARE
        response_text = "Plan approved! Generating inputs and SLURM script..."
        return {
            "phase": "PREPARE",
            "plan": plan,
            "messages": messages + [AIMessage(content=response_text)],
            "tool_proposals": tool_proposals,
            "artifacts": [str(plan_path)],
            "last_response": response_text
        }
    
    def _generate_or_refine_plan(self, state: AgentState, messages: List) -> tuple[dict, list]:
        """Generate initial plan or refine existing plan based on messages."""
        try:
            if self.llm is None:
                raise RuntimeError("LLM not available for plan generation")
            
            # Build system prompt
            system_prompt = self._get_system_prompt()
            conversation = [SystemMessage(content=system_prompt)] + messages
            
            # Use helper for structured output with error handling
            plan_analysis = self._invoke_structured_llm(
                PlanAnalysis, 
                conversation,
                context_info=f"(phase=PLAN, provider={state.get('llm_provider')})"
            )
            
            # Convert to dict format for state storage
            plan = plan_analysis.plan.model_dump()
            plan["workspace"] = state["workspace"]
            plan["timestamp"] = datetime.datetime.now().isoformat()
            
            # Convert tool proposals
            tool_proposals = [
                {"name": proposal.tool, "args": proposal.args}
                for proposal in plan_analysis.tool_proposals
            ]
            
            return plan, tool_proposals
            
        except Exception as e:
            # Helper method already logged the exception details
            raise RuntimeError(f"LLM plan generation failed") from e
    
    
    
    
    
    

class PrepareNode(BaseNode):
    """PREPARE phase: generate inputs and SLURM script."""
    
    def __init__(self, llm=None, config: Optional[Dict[str, Any]] = None):
        super().__init__("prepare", llm, config)
        # Initialize ToolNode lazily
        self._tool_node = None
    
    @property
    def tool_node(self):
        """Lazy creation of ToolNode."""
        if self._tool_node is None:
            try:
                from langgraph.prebuilt import ToolNode
                # Use self.tools instead of calling get_tools_for_phase again
                self._tool_node = ToolNode(self.tools) if self.tools else None
            except ImportError:
                pass
        return self._tool_node
    
    def execute(self, state: AgentState) -> dict:
        """Execute preparation phase using LLM-driven tool calls."""
        # Base update with phase
        updates = {"phase": "PREPARE"}
        
        # Check if we have an approved plan
        plan = state.get("plan")
        if not plan:
            response_text = "No approved plan found. Please go back to planning phase."
            return {
                **updates,
                "messages": [AIMessage(content=response_text)],
                "last_response": response_text
            }
        
        # Display plan and last response at start of PREPARE phase
        plan_display = format_plan_summary(plan)
        display_text = f"**Approved Plan:**\n{plan_display}\n\n"
        
        if state.get("last_response"):
            display_text += f"**LLM Analysis:** {state['last_response']}\n\n"
        
        display_text += "Generating QE inputs and SLURM script...\n"
        
        # Use LLM to determine what tools to execute
        messages = state.get("messages", [])
        
        # Create a message to the LLM about executing the plan
        system_msg = SystemMessage(
            content=self._get_system_prompt()
        )
        plan_msg = HumanMessage(
            content=f"Execute this plan: {plan.get('description', 'Generate QE inputs and SLURM script')}"
        )
        
        # Implement tool loop pattern: model → tools → model until no more tool calls
        if self.llm_with_tools is not None and self.tool_node is not None:
            return self._execute_tool_loop(updates, state, plan, system_msg, plan_msg, messages)
        else:
            # LLM not available, fail fast
            raise RuntimeError("LLM and tools are required for PrepareNode execution")
    
    def _execute_tool_loop(self, updates: dict, state: AgentState, plan: Dict[str, Any], 
                          system_msg: SystemMessage, plan_msg: HumanMessage, 
                          messages: List[Any]) -> dict:
        """Execute model-tools loop until no more tool calls are needed."""
        try:
            # Initialize conversation with system and plan messages
            conversation = [system_msg, plan_msg]
            if messages:
                conversation.extend(messages[-3:])  # Add last 3 messages for context
            
            all_artifacts = []
            total_tool_calls = 0
            max_iterations = self.config.get("request", {}).get("max_retries", 5)  # Use config max_retries
            
            for iteration in range(max_iterations):
                # Invoke LLM
                response = self.llm_with_tools.invoke(conversation)
                conversation.append(response)
                
                # Check if LLM wants to call tools
                if hasattr(response, 'tool_calls') and getattr(response, 'tool_calls', None):
                    tool_calls = getattr(response, 'tool_calls', [])
                    total_tool_calls += len(tool_calls)
                    
                    # Execute tools using ToolNode
                    tool_state = {"messages": [response]}
                    tool_result = self.tool_node.invoke(tool_state)
                    
                    # Add tool results to conversation
                    tool_messages = tool_result.get("messages", [])
                    conversation.extend(tool_messages)
                    
                    # Extract artifacts from this iteration
                    iteration_artifacts = self._extract_artifacts_from_messages(tool_messages)
                    all_artifacts.extend(iteration_artifacts)
                    
                else:
                    # No more tool calls, we're done
                    break
            
            # After tool execution completes, interrupt for HPC submission
            script_path = None
            for artifact in all_artifacts:
                if 'sbatch' in artifact or 'script' in artifact.lower():
                    script_path = artifact
                    break
            
            if not script_path:
                script_path = f"{state['workspace']}/scripts/run_all.sbatch"
            
            # Interrupt for HPC wait
            user_response = interrupt({
                "type": "await_hpc",
                "script_path": script_path,
                "outputs_dir": f"{state['workspace']}/outputs",
                "message": f"Submit job: sbatch {script_path}"
            })
            
            # After resume, signal transition to POSTRUN
            # Return clean summary instead of full conversation
            summary_msg = f"Generated {len(all_artifacts)} files for QE calculations"
            return {
                "phase": "POSTRUN",
                "messages": [AIMessage(content=summary_msg)],  # Summary for global state
                "artifacts": list(set(all_artifacts)),  # Remove duplicates
                "last_response": "Ready to analyze results!"  # User-facing response for CLI
            }
            
        except Exception as e:
            raise RuntimeError(f"Tool loop execution failed: {str(e)}") from e
    
    def _extract_artifacts_from_messages(self, messages: List[Any]) -> List[str]:
        """Extract artifact paths from tool result messages."""
        artifacts = []
        for msg in messages:
            if hasattr(msg, 'content') and isinstance(msg.content, str):
                # Look for common file patterns in tool results
                content = msg.content
                if '.in' in content or '.sbatch' in content or 'input' in content or 'script' in content:
                    # This is a simple heuristic - in practice you'd parse the actual tool results
                    if 'input' in content.lower():
                        artifacts.append(f"inputs/calculation.in")
                    if 'script' in content.lower() or '.sbatch' in content:
                        artifacts.append(f"scripts/run_all.sbatch")
        return list(set(artifacts))  # Remove duplicates
    
    
    
    
    
    


class PostrunNode(BaseNode):
    """POSTRUN phase: parse outputs and analyze results."""
    
    def __init__(self, llm=None, config: Optional[Dict[str, Any]] = None):
        super().__init__("postrun", llm, config)
        # Initialize ToolNode lazily
        self._tool_node = None
    
    @property
    def tool_node(self):
        """Lazy creation of ToolNode."""
        if self._tool_node is None:
            try:
                from langgraph.prebuilt import ToolNode
                # Use self.tools instead of calling get_tools_for_phase again
                self._tool_node = ToolNode(self.tools) if self.tools else None
            except ImportError:
                pass
        return self._tool_node
    
    def execute(self, state: AgentState) -> dict:
        """Execute postrun analysis phase using LLM-driven tool calls."""
        # Base update with phase
        updates = {"phase": "POSTRUN"}
        
        # Check for output files
        outputs_dir = Path(state["workspace"]) / "outputs"
        if not outputs_dir.exists():
            response_text = "No outputs directory found. Please run calculations first."
            return {
                **updates,
                "messages": [AIMessage(content=response_text)],
                "last_response": response_text
            }
        
        # Use LLM to determine what tools to execute for analysis
        messages = state.get("messages", [])
        
        # Create a message to the LLM about analyzing results
        system_msg = SystemMessage(
            content=self._get_system_prompt()
        )
        analysis_msg = HumanMessage(
            content=f"Analyze the calculation results in workspace: {state['workspace']}/outputs"
        )
        
        # Implement tool loop pattern: model → tools → model until no more tool calls
        if self.llm_with_tools is not None and self.tool_node is not None:
            return self._execute_tool_loop(updates, state, system_msg, analysis_msg, messages)
        else:
            # LLM not available, fail fast
            raise RuntimeError("LLM and tools are required for PostrunNode execution")
    
    def _execute_tool_loop(self, updates: dict, state: AgentState, 
                          system_msg: SystemMessage, analysis_msg: HumanMessage, 
                          messages: List[Any]) -> dict:
        """Execute model-tools loop until no more tool calls are needed."""
        try:
            # Initialize conversation with system and analysis messages
            conversation = [system_msg, analysis_msg]
            if messages:
                conversation.extend(messages[-3:])  # Add last 3 messages for context
            
            all_artifacts = []
            total_tool_calls = 0
            max_iterations = self.config.get("request", {}).get("max_retries", 5)  # Use config max_retries
            
            for iteration in range(max_iterations):
                # Invoke LLM
                response = self.llm_with_tools.invoke(conversation)
                conversation.append(response)
                
                # Check if LLM wants to call tools
                if hasattr(response, 'tool_calls') and getattr(response, 'tool_calls', None):
                    tool_calls = getattr(response, 'tool_calls', [])
                    total_tool_calls += len(tool_calls)
                    
                    # Execute tools using ToolNode
                    tool_state = {"messages": [response]}
                    tool_result = self.tool_node.invoke(tool_state)
                    
                    # Add tool results to conversation
                    tool_messages = tool_result.get("messages", [])
                    conversation.extend(tool_messages)
                    
                    # Extract artifacts from this iteration
                    iteration_artifacts = self._extract_artifacts_from_messages(tool_messages)
                    all_artifacts.extend(iteration_artifacts)
                    
                else:
                    # No more tool calls, we're done
                    break
            
            # Build final response with clean summary instead of full conversation
            summary_msg = f"Analyzed {len(all_artifacts)} results and generated visualizations"
            return {
                **updates,
                "messages": [AIMessage(content=summary_msg)],  # Summary for global state
                "artifacts": list(set(all_artifacts)),  # Remove duplicates
                "last_response": "Analysis complete!"  # User-facing response for CLI
            }
            
        except Exception as e:
            raise RuntimeError(f"Tool loop execution failed: {str(e)}") from e
    
    def _extract_artifacts_from_messages(self, messages: List[Any]) -> List[str]:
        """Extract artifact paths from tool result messages."""
        artifacts = []
        for msg in messages:
            if hasattr(msg, 'content') and isinstance(msg.content, str):
                # Look for common file patterns in tool results
                content = msg.content
                if '.png' in content or '.pdf' in content or 'plot' in content or 'figure' in content:
                    # This is a heuristic for visualization artifacts
                    if 'figure' in content.lower() or 'plot' in content.lower():
                        artifacts.append(f"figures/analysis_plot.png")
        return list(set(artifacts))  # Remove duplicates
    



class ArchiveNode(BaseNode):
    """ARCHIVE phase: cleanup and finalization."""
    
    def __init__(self, llm=None, config: Optional[Dict[str, Any]] = None):
        super().__init__("archive", llm, config)
        # Initialize ToolNode lazily  
        self._tool_node = None
    
    @property
    def tool_node(self):
        """Lazy creation of ToolNode."""
        if self._tool_node is None:
            try:
                from langgraph.prebuilt import ToolNode
                # Use self.tools instead of calling get_tools_for_phase again
                self._tool_node = ToolNode(self.tools) if self.tools else None
            except ImportError:
                pass
        return self._tool_node
    
    def execute(self, state: AgentState) -> dict:
        """Execute archive/cleanup phase using LLM-driven report generation."""
        # Base update with phase
        updates = {"phase": "ARCHIVE"}
        
        # Use LLM to generate comprehensive session report
        messages = state.get("messages", [])
        
        # Create a message to the LLM about generating report
        system_msg = SystemMessage(
            content=self._get_system_prompt()
        )
        report_msg = HumanMessage(
            content=f"Generate a comprehensive session report for workspace: {state.get('workspace', 'unknown')}. "
                   f"Artifacts: {state.get('artifacts', [])}. Errors: {state.get('errors', [])}. "
                   f"Previous phase: {state.get('phase', 'unknown')}"
        )
        
        # Implement tool loop pattern: model → tools → model until no more tool calls
        if self.llm_with_tools is not None and self.tool_node is not None:
            return self._execute_tool_loop(updates, state, system_msg, report_msg, messages)
        else:
            # LLM not available, fail fast
            raise RuntimeError("LLM and tools are required for ArchiveNode execution")
    
    def _execute_tool_loop(self, updates: dict, state: AgentState, 
                          system_msg: SystemMessage, report_msg: HumanMessage, 
                          messages: List[Any]) -> dict:
        """Execute model-tools loop until no more tool calls are needed."""
        try:
            # Initialize conversation with system and report messages
            conversation = [system_msg, report_msg]
            if messages:
                conversation.extend(messages[-3:])  # Add last 3 messages for context
            
            all_artifacts = []
            total_tool_calls = 0
            max_iterations = self.config.get("request", {}).get("max_retries", 3)  # Use config max_retries
            
            for iteration in range(max_iterations):
                # Invoke LLM
                response = self.llm_with_tools.invoke(conversation)
                conversation.append(response)
                
                # Check if LLM wants to call tools
                if hasattr(response, 'tool_calls') and getattr(response, 'tool_calls', None):
                    tool_calls = getattr(response, 'tool_calls', [])
                    total_tool_calls += len(tool_calls)
                    
                    # Execute tools using ToolNode
                    tool_state = {"messages": [response]}
                    tool_result = self.tool_node.invoke(tool_state)
                    
                    # Add tool results to conversation
                    tool_messages = tool_result.get("messages", [])
                    conversation.extend(tool_messages)
                    
                    # Extract artifacts from this iteration
                    iteration_artifacts = self._extract_artifacts_from_messages(tool_messages)
                    all_artifacts.extend(iteration_artifacts)
                    
                else:
                    # No more tool calls, we're done
                    break
            
            # Build final response with clean summary instead of full conversation
            return {
                **updates,
                "messages": [AIMessage(content="Archived calculation results and cleaned workspace")],  # Summary for global state
                "artifacts": list(set(all_artifacts)),  # Remove duplicates
                "last_response": "Session archived with comprehensive report!"  # User-facing response for CLI
            }
            
        except Exception as e:
            raise RuntimeError(f"Tool loop execution failed: {str(e)}") from e
    
    def _extract_artifacts_from_messages(self, messages: List[Any]) -> List[str]:
        """Extract artifact paths from tool result messages."""
        artifacts = []
        for msg in messages:
            if hasattr(msg, 'content') and isinstance(msg.content, str):
                # Look for common file patterns in tool results
                content = msg.content
                if 'report' in content.lower() or 'summary' in content.lower():
                    artifacts.append(f"reports/session_summary.md")
        return list(set(artifacts))  # Remove duplicates
    
