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
from .formatters import format_plan_summary, format_results
from .tools import get_tools_for_phase
from .schemas import QEPlan, PlanAnalysis

# Import MCP functions directly
from mcp_tools.core import fs_workspace
from mcp_tools.qe import make_input, collect
from mcp_tools.slurm import emit_single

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
            # LLM not available, fall back to direct execution
            return self._fallback_direct_execution(updates, state, plan)
    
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
    
    def _fallback_direct_execution(self, updates: dict, state: AgentState, plan: Dict[str, Any]) -> dict:
        """Fallback to direct tool execution when LLM doesn't generate tool calls."""
        try:
            # Generate QE input
            input_result = self._generate_qe_input(state, plan)
            if not input_result.ok:
                error_msg = f"Input generation failed: {input_result.errors}"
                return {**updates, **self._build_error_update(error_msg, f"Failed to generate QE input: {'; '.join(input_result.errors)}")}
            
            # Generate SLURM script
            slurm_result = self._generate_slurm_script(state, plan)
            if not slurm_result.ok:
                error_msg = f"SLURM script generation failed: {slurm_result.errors}"
                return {**updates, **self._build_error_update(error_msg, f"Failed to generate SLURM script: {'; '.join(slurm_result.errors)}")}
            
            # Build artifacts list
            artifacts = []
            if input_result.data and "input_path" in input_result.data:
                artifacts.append(input_result.data["input_path"])
            if slurm_result.data and "script_path" in slurm_result.data:
                artifacts.append(slurm_result.data["script_path"])
            
            # Success response
            response = "**Generated Files (Fallback):**\n\n"
            if input_result.data:
                response += f"• **QE Input:** {input_result.data.get('input_file', 'unknown')}\n"
            if slurm_result.data:
                response += f"• **SLURM Script:** {slurm_result.data.get('script_path', 'unknown')}\n"
                if "instructions" in slurm_result.data:
                    response += "\n**Submission Instructions:**\n"
                    for instruction in slurm_result.data["instructions"]:
                        response += f"• {instruction}\n"
            
            # Get script path for interrupt
            script_path = slurm_result.data.get("script_path", f"{state['workspace']}/scripts/run_all.sbatch") if slurm_result.data else f"{state['workspace']}/scripts/run_all.sbatch"
            
            # Interrupt for HPC wait
            user_response = interrupt({
                "type": "await_hpc",
                "script_path": script_path,
                "outputs_dir": f"{state['workspace']}/outputs",
                "message": f"Submit job: sbatch {script_path}"
            })
            
            # After resume, signal transition to POSTRUN
            response_text = "Ready to analyze results!"
            return {
                "phase": "POSTRUN",
                "artifacts": artifacts,
                "messages": [AIMessage(content=response_text)],
                "last_response": response_text
            }
            
        except Exception as e:
            raise RuntimeError(f"Direct execution failed: {str(e)}") from e
    
    def _build_dispatcher_execution_updates(self, state: AgentState, tool_proposals: List[Dict[str, Any]]) -> dict:
        """Build state updates using dispatcher execution."""
        try:
            artifacts = []
            successful_tools = []
            failed_tools = []
            
            for proposal in tool_proposals:
                tool_name = proposal.get("name", "unknown")
                try:
                    if tool_name == "make_input":
                        result = make_input(**proposal.get("args", {}))
                    elif tool_name == "emit_single":
                        result = emit_single(**proposal.get("args", {}))
                    else:
                        # Skip unknown tools
                        failed_tools.append(f"{tool_name}: Unknown tool")
                        continue
                    
                    if result and result.ok:
                        successful_tools.append(tool_name)
                        # Add any artifacts from the result
                        if hasattr(result, 'data') and result.data:
                            if "input_path" in result.data:
                                artifacts.append(result.data["input_path"])
                            if "script_path" in result.data:
                                artifacts.append(result.data["script_path"])
                    else:
                        failed_tools.append(f"{tool_name}: {result.errors if result else 'Unknown error'}")
                        
                except Exception as tool_error:
                    failed_tools.append(f"{tool_name}: {str(tool_error)}")
            
            # Build response
            response = "**Tool Execution Results:**\n\n"
            
            if successful_tools:
                response += f"✅ **Successful:** {', '.join(successful_tools)}\n\n"
                
            if failed_tools:
                response += f"❌ **Failed:** {len(failed_tools)} tools\n"
                for failure in failed_tools[:3]:  # Limit to first 3
                    response += f"• {failure}\n"
                if len(failed_tools) > 3:
                    response += f"• ... and {len(failed_tools) - 3} more\n"
                response += "\n"
            
            if successful_tools:
                response += "🎉 All files generated successfully! Ready for HPC submission."
            elif not successful_tools and failed_tools:
                response += "❌ All tools failed. Please review the configuration."
                
            return {
                "artifacts": artifacts,
                "messages": [AIMessage(content=response)],
                "last_response": response
            }
            
        except Exception as e:
            raise RuntimeError(f"Tool execution failed: {str(e)}") from e
    
    def _generate_qe_input(self, state: AgentState, plan: Dict[str, Any]) -> Any:
        """Generate Quantum ESPRESSO input file."""
        return make_input(
            task=plan.get("task", "scf"),
            structure=plan.get("structure", "mos2_monolayer"),
            params=plan.get("parameters", {}),
            workspace=state["workspace"]
        )
    
    def _generate_slurm_script(self, state: AgentState, plan: Dict[str, Any]) -> Any:
        """Generate SLURM batch script."""
        # Read from injected config instead of file I/O
        slurm_config = self.config.get('tools', {}).get('slurm_emit_single', {}).get('default_profile', {})
        
        # Apply defaults using setdefault pattern
        profile = {
            "job_name": slurm_config.get("job_name", "qe_calculation"),
            "partition": slurm_config.get("partition", "normal"),
            "time": slurm_config.get("time", "02:00:00"),
            "nodes": slurm_config.get("nodes", 1),
            "ntasks_per_node": slurm_config.get("ntasks_per_node", 48),
            "modules": slurm_config.get("modules", ["quantum-espresso/7.0"]),
            "qe_executable": slurm_config.get("qe_executable", "pw.x"),
            "launcher": slurm_config.get("launcher", "mpirun")
        }
        
        # Override with plan resources
        if "resources" in plan:
            profile.update(plan["resources"])
        
        script_path = f"{state['workspace']}/scripts/run_all.sbatch"
        
        return emit_single(
            commands=[],
            profile=profile,
            resources={},
            save_path=script_path
        )
    
    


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
            # LLM not available, fall back to direct parsing
            return self._fallback_direct_analysis(updates, state)
    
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
    
    def _fallback_direct_analysis(self, updates: dict, state: AgentState) -> dict:
        """Fallback to direct parsing when LLM doesn't generate tool calls."""
        try:
            # Parse outputs directly
            outputs_dir = Path(state["workspace"]) / "outputs"
            parse_result = collect(str(outputs_dir))
            if not parse_result.ok:
                error_msg = f"Output parsing failed: {parse_result.errors}"
                return {**updates, **self._build_error_update(error_msg, f"Failed to parse outputs: {'; '.join(parse_result.errors)}")}
            
            # Format results using the existing method
            response = format_results(parse_result.data)
            
            return {
                **updates,
                "messages": [AIMessage(content=response)],
                "last_response": response
            }
            
        except Exception as e:
            raise RuntimeError(f"Fallback analysis failed: {str(e)}") from e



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
            # LLM not available, fall back to simple summary
            return self._fallback_simple_summary(updates, state)
    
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
    
    def _fallback_simple_summary(self, updates: dict, state: AgentState) -> dict:
        """Fallback to simple summary when LLM is unavailable."""
        try:
            # Simple archive: just summarize what was done
            artifacts = state.get("artifacts", [])
            errors = state.get("errors", [])
            
            response = "**Session Summary (Fallback):**\n\n"
            response += f"• **Phase:** {state.get('phase', 'unknown')}\n"
            response += f"• **Workspace:** {state.get('workspace', 'unknown')}\n"
            response += f"• **Artifacts created:** {len(artifacts)}\n"
            
            if artifacts:
                response += "\n**Generated files:**\n"
                for artifact in artifacts:
                    response += f"  • {artifact}\n"
            
            if errors:
                response += f"\n**Errors encountered:** {len(errors)}\n"
            
            response += "\nSession archived. Use 'new' to start a new calculation."
            
            return {
                **updates,
                "messages": [AIMessage(content=response)],
                "last_response": response
            }
            
        except Exception as e:
            raise RuntimeError(f"Fallback summary failed: {str(e)}") from e