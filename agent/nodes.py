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
from .tools import get_tools_for_phase
from .schemas import PlanAnalysis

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
        # Initialize ToolNode lazily
        self._tool_node = None
    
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
    
    def _get_system_prompt(self) -> str:
        """Get system prompt from injected config."""
        prompts = self.config.get("system_prompts", {})
        phase_key = f"{self.node_name}_phase"
        return prompts.get(phase_key, f"You are a helpful assistant in the {self.node_name.upper()} phase.")
    
    def execute(self, state: AgentState) -> dict:
        """Execute the node logic. Returns partial state updates."""
        raise NotImplementedError
    
    
    def _invoke_tool_llm(self, messages):
        """Helper to invoke LLM with tool calling and comprehensive logging."""
        phase_header = f"[{self.node_name.upper()} PHASE]"
        llm_logger = logging.getLogger("cz_agent.tool")
        
        try:
            if self.llm_with_tools is None:
                raise RuntimeError("LLM with tools not available for tool invocation")
            
            llm_logger.info(f"[INVOKING] {phase_header} === TOOL LLM INVOCATION ===")
            llm_logger.debug(f"[INVOKING] {phase_header} Input messages count: {len(messages)}")
            
            result = self.llm_with_tools.invoke(messages)
            
            # Enhanced logging to match _invoke_structured_llm
            if hasattr(result, 'content') and result.content:
                llm_logger.info(f"[INVOKING] {phase_header} LLM Response Content: {result.content}")
            
            if hasattr(result, 'tool_calls') and result.tool_calls:
                llm_logger.info(f"[INVOKING] {phase_header} Tool calls requested: {len(result.tool_calls)}")
                for tc in result.tool_calls:
                    llm_logger.info(f"[INVOKING] {phase_header}   - {tc.get('name', 'unknown')}: {tc.get('args', {})}")
            else:
                llm_logger.info(f"[INVOKING] {phase_header} No tool calls requested")
            
            return result
            
        except Exception as e:
            llm_logger.exception(f"{phase_header} Tool LLM invocation failed")
            raise
    
    def _invoke_structured_llm(self, schema, messages, context_info=""):
        """Helper to invoke LLM with structured output and capture parsing errors."""
        phase_header = f"[{self.node_name.upper()} PHASE]"
        
        try:
            # Use include_raw=True to capture both parsed and raw output
            structured_llm = self.llm.with_structured_output(schema, include_raw=True)
            result = structured_llm.invoke(messages)
            
            # Log structured response to session.log for debugging
            llm_logger = logging.getLogger("cz_agent.structured")
            if isinstance(result, dict) and "raw" in result:
                raw_content = result.get("raw")
                parsed_result = result.get("parsed")
                parsing_error = result.get("parsing_error")
                
                # Check if there's meaningful content to log
                has_content = False
                content_text = None
                tool_calls = None
                
                if raw_content and hasattr(raw_content, "content") and raw_content.content:
                    has_content = True
                    content_text = raw_content.content
                if raw_content and hasattr(raw_content, "tool_calls") and raw_content.tool_calls:
                    has_content = True
                    tool_calls = raw_content.tool_calls
                
                # Log only if there's content, parsed result, or parsing error
                if has_content or parsed_result or parsing_error:
                    llm_logger.info(f"[INVOKING] {phase_header} === LLM OUTPUT ===")
                    if content_text:
                        llm_logger.info(f"[INVOKING] {phase_header} Content: {content_text}")
                    if tool_calls:
                        llm_logger.info(f"[INVOKING] {phase_header} Tool calls: {tool_calls}")
                    if parsed_result:
                        if hasattr(parsed_result, "model_dump_json"):
                            llm_logger.info(f"[INVOKING] {phase_header} Parsed: {parsed_result.model_dump_json()}")
                        else:
                            llm_logger.info(f"[INVOKING] {phase_header} Parsed: {parsed_result}")
                    if parsing_error:
                        llm_logger.error(f"[INVOKING] {phase_header} === PARSING ERROR ===")
                        llm_logger.error(f"[INVOKING] {phase_header} Error: {parsing_error}")
            
            # Extract parsed result when using include_raw=True
            if isinstance(result, dict) and "parsed" in result:
                return result["parsed"]
            return result
        except Exception as e:
            logger.exception(f"{phase_header} Structured LLM invocation failed {context_info}")
            raise
    
    def _execute_tool_loop(self, conversation_starter, summary_template="Completed {count} operations"):
        """Execute model-tools loop until no more tool calls are needed.
        
        Args:
            conversation_starter: List of messages to start conversation
            summary_template: Template for final summary message
        """
        try:
            # Use unified max_iterations from config
            max_iterations = self.config.get("request", {}).get("max_retries", 5)
            
            conversation = list(conversation_starter)
            all_artifacts = []
            total_tool_calls = 0
            
            for iteration in range(max_iterations):
                # Invoke LLM using enhanced logging
                response = self._invoke_tool_llm(conversation)
                conversation.append(response)
                
                # Check if LLM wants to call tools
                if hasattr(response, 'tool_calls') and getattr(response, 'tool_calls', None):
                    tool_calls = getattr(response, 'tool_calls', [])
                    total_tool_calls += len(tool_calls)
                    
                    # Execute tools using ToolNode (fail-fast if error)
                    tool_state = {"messages": [response]}
                    tool_result = self.tool_node.invoke(tool_state)
                    
                    # Add tool results to conversation
                    tool_messages = tool_result.get("messages", [])
                    conversation.extend(tool_messages)
                    
                    # Extract artifacts using unified method with node-specific patterns
                    iteration_artifacts = self._extract_artifacts_from_messages(tool_messages)
                    all_artifacts.extend(iteration_artifacts)
                    
                else:
                    # No more tool calls, we're done
                    break
            
            return all_artifacts, total_tool_calls
            
        except Exception as e:
            phase_header = f"[{self.node_name.upper()} PHASE]"
            raise RuntimeError(f"{phase_header} Tool loop execution failed: {str(e)}") from e
    
    def _extract_artifacts_from_messages(self, messages, patterns=None):
        """
        Extract artifacts from tool messages, searching only 2 levels:
        1. Root workspace directory
        2. Direct subdirectories under root
        
        This simple approach avoids complex path parsing.
        """
        import os
        from pathlib import Path
        
        # Get workspace from environment
        workspace = os.environ.get('AGENT_WORKSPACE')
        if not workspace:
            return []
        
        workspace_path = Path(workspace)
        if patterns is None:
            patterns = self._get_artifact_patterns()
        
        artifacts = []
        
        # Search for files matching our patterns
        for extension, description in patterns.items():
            try:
                # Level 1: Files in workspace root
                root_files = list(workspace_path.glob(f"*{extension}"))
                for file_path in root_files:
                    artifacts.append(str(file_path))
                
                # Level 2: Files in immediate subdirectories
                subdir_files = list(workspace_path.glob(f"*/*{extension}"))
                for file_path in subdir_files:
                    artifacts.append(str(file_path))
                    
            except (OSError, PermissionError):
                # Skip if can't access directory
                continue
        
        return list(set(artifacts))  # Remove duplicates
    
    def _get_artifact_patterns(self):
        """Get phase-specific patterns - to be overridden by subclasses."""
        # Default/fallback patterns
        return {}


class PlanNode(BaseNode):
    """PLAN phase: intake, plan proposal, and approval."""
    
    def __init__(self, llm=None, config: Optional[Dict[str, Any]] = None):
        super().__init__("plan", llm, config)
    
    def execute(self, state: AgentState) -> dict:
        """Execute planning phase with interrupt-based approval."""
        # Get conversation messages for refinement loop
        messages = list(state.get("messages", []))
        user_input = state.get("user_input", "")
        
        # User message already added by graph.py at entry point - no need to add again
        
        # Refinement loop with interrupt (with iteration limit from config to prevent infinite LLM calls)
        max_refinements = self.config.get("request", {}).get("max_refinements", 1)
        refinement_count = 0
        
        # Initialize plan_path to handle interrupt failures
        plan_path = Path(state["workspace"]) / "plan.json"
        
        while refinement_count < max_refinements:
            refinement_count += 1
            
            # Generate or refine plan (this can raise errors now)
            plan = self._generate_or_refine_plan(state, messages)
            
            # Interrupt for user review (before saving)
            try:
                user_response = interrupt({
                    "type": "plan_review",
                    "plan": plan
                })
                
                # Handle user response
                if user_response["action"] == "approve":
                    # Increment version number upon approval
                    if "meta" in plan and plan["meta"]:
                        plan["meta"]["version"] = plan["meta"].get("version", 1) + 1
                    else:
                        plan["meta"] = {"version": 2}  # Start at version 2 since this is first approval
                    
                    # Save plan to file after approval and version increment
                    with open(plan_path, 'w') as f:
                        json.dump(plan, f, indent=2)
                    
                    break  # Exit refinement loop
                else:
                    # Add refinement feedback to conversation
                    messages.append(HumanMessage(content=user_response["feedback"]))
                    
            except Exception as interrupt_error:
                # Handle interrupt failure (e.g., in test environment)
                # Save plan anyway for testing/non-interactive environments
                with open(plan_path, 'w') as f:
                    json.dump(plan, f, indent=2)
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
            "artifacts": [str(plan_path)],
            "ui_response": response_text
        }
    
    def _generate_or_refine_plan(self, state: AgentState, messages: List) -> dict:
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
                context_info="(phase=PLAN)"
            )
            
            # Convert to dict format for state storage
            plan = plan_analysis.plan.model_dump()
            plan["workspace"] = state["workspace"]
            plan["timestamp"] = datetime.datetime.now().isoformat()
            
            return plan
            
        except Exception as e:
            # Helper method already logged the exception details
            raise RuntimeError(f"LLM plan generation failed") from e
    
    
    
    
    
    

class PrepareNode(BaseNode):
    """PREPARE phase: generate inputs and SLURM script."""
    
    def __init__(self, llm=None, config: Optional[Dict[str, Any]] = None):
        super().__init__("prepare", llm, config)
    
    def _get_artifact_patterns(self):
        """Get artifact patterns specific to PREPARE phase."""
        return {
            '.in': 'QE input file',
            '.sbatch': 'SLURM script',
        }
    
    def execute(self, state: AgentState) -> dict:
        """Execute preparation phase using LLM-driven tool calls."""
        # Check if we have an approved plan
        plan = state.get("plan")
        if not plan:
            response_text = "No approved plan found. Please go back to planning phase."
            return {
                "phase": "PREPARE",
                "messages": [AIMessage(content=response_text)],
                "ui_response": response_text
            }
        
        # Create conversation starter
        messages = state.get("messages", [])
        system_msg = SystemMessage(content=self._get_system_prompt())
        plan_msg = HumanMessage(
            content=f"Execute this plan: {plan.get('description', 'Generate QE inputs and SLURM script')}"
        )
        
        conversation_starter = [system_msg, plan_msg]
        if messages:
            conversation_starter.extend(messages[-3:])  # Add last 3 messages for context
        
        # Implement tool loop pattern using unified method
        if self.llm_with_tools is not None and self.tool_node is not None:
            all_artifacts, total_tool_calls = self._execute_tool_loop(conversation_starter)
            
            # After tool execution completes, interrupt for HPC submission
            script_path = None
            for artifact in all_artifacts:
                if 'sbatch' in artifact or 'script' in artifact.lower():
                    script_path = artifact
                    break
            
            if not script_path:
                script_path = f"{state['workspace']}/run_all.sbatch"
            
            # Interrupt for HPC wait
            user_response = interrupt({
                "type": "await_hpc",
                "script_path": script_path,
                "outputs_dir": f"{state['workspace']}",
                "message": f"Submit job: sbatch {script_path}"
            })
            
            # After resume, signal transition to POSTRUN
            summary_msg = f"Generated {len(all_artifacts)} files for QE calculations"
            return {
                "phase": "POSTRUN",
                "messages": [AIMessage(content=summary_msg)],  # Summary for global state
                "artifacts": all_artifacts,  # Reducer handles deduplication
                "ui_response": "Ready to analyze results!"  # User-facing response for CLI
            }
        else:
            # LLM not available, fail fast
            raise RuntimeError("LLM and tools are required for PrepareNode execution")
    
    
    
    
    
    


class PostrunNode(BaseNode):
    """POSTRUN phase: parse outputs and analyze results."""
    
    def __init__(self, llm=None, config: Optional[Dict[str, Any]] = None):
        super().__init__("postrun", llm, config)
    
    def _get_artifact_patterns(self):
        """Get artifact patterns specific to POSTRUN phase."""
        return {
            '.png': 'Plot figure',
            '.pdf': 'PDF figure',
            '.json': 'Analysis results',
        }
    
    def execute(self, state: AgentState) -> dict:
        """Execute postrun analysis phase using LLM-driven tool calls."""
        # Check for output files
        workspace_dir = Path(state["workspace"])
        if not workspace_dir.exists():
            response_text = "Workspace not found. Please run calculations first."
            return {
                "phase": "POSTRUN",
                "messages": [AIMessage(content=response_text)],
                "ui_response": response_text
            }
        
        # Create conversation starter
        messages = state.get("messages", [])
        system_msg = SystemMessage(content=self._get_system_prompt())
        analysis_msg = HumanMessage(
            content=f"Analyze the calculation results in workspace: {state['workspace']}"
        )
        
        conversation_starter = [system_msg, analysis_msg]
        if messages:
            conversation_starter.extend(messages[-3:])  # Add last 3 messages for context
        
        # Implement tool loop pattern using unified method
        if self.llm_with_tools is not None and self.tool_node is not None:
            all_artifacts, total_tool_calls = self._execute_tool_loop(conversation_starter)
            
            # Build final response with clean summary
            summary_msg = f"Analyzed {len(all_artifacts)} results and generated visualizations"
            return {
                "phase": "POSTRUN",
                "messages": [AIMessage(content=summary_msg)],  # Summary for global state
                "artifacts": all_artifacts,  # Reducer handles deduplication
                "ui_response": "Analysis complete!"  # User-facing response for CLI
            }
        else:
            # LLM not available, fail fast
            raise RuntimeError("LLM and tools are required for PostrunNode execution")
    



class ArchiveNode(BaseNode):
    """ARCHIVE phase: cleanup and finalization."""
    
    def __init__(self, llm=None, config: Optional[Dict[str, Any]] = None):
        super().__init__("archive", llm, config)
    
    def _get_artifact_patterns(self):
        """Get artifact patterns specific to ARCHIVE phase."""
        return {
            '.md': 'Report file',
            '.txt': 'Summary file',
        }
    
    def execute(self, state: AgentState) -> dict:
        """Execute archive/cleanup phase using LLM-driven report generation."""
        # Create conversation starter
        messages = state.get("messages", [])
        system_msg = SystemMessage(content=self._get_system_prompt())
        report_msg = HumanMessage(
            content=f"Generate a comprehensive session report for workspace: {state.get('workspace', 'unknown')}. "
                   f"Artifacts: {state.get('artifacts', [])}. Errors: {state.get('errors', [])}. "
                   f"Previous phase: {state.get('phase', 'unknown')}"
        )
        
        conversation_starter = [system_msg, report_msg]
        if messages:
            conversation_starter.extend(messages[-3:])  # Add last 3 messages for context
        
        # Implement tool loop pattern using unified method
        if self.llm_with_tools is not None and self.tool_node is not None:
            all_artifacts, total_tool_calls = self._execute_tool_loop(conversation_starter)
            
            # Build final response with clean summary
            return {
                "phase": "ARCHIVE",
                "messages": [AIMessage(content="Archived calculation results and cleaned workspace")],  # Summary for global state
                "artifacts": all_artifacts,  # Reducer handles deduplication
                "ui_response": "Session archived with comprehensive report!"  # User-facing response for CLI
            }
        else:
            # LLM not available, fail fast
            raise RuntimeError("LLM and tools are required for ArchiveNode execution")
    
