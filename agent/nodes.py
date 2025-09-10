"""
LangGraph nodes for each phase of the workflow.
"""
import json
import datetime
import logging
from typing import Dict, Any, Optional, List
from pathlib import Path
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, RemoveMessage
from langgraph.types import interrupt, Command
from langgraph.graph.message import REMOVE_ALL_MESSAGES

from .state import AgentState
from .tools import get_tools_for_phase
from .schemas import PlanAnalysis

# Module logger
logger = logging.getLogger("cz_agent.nodes")



class BaseNode:
    """Base for all nodes. Owns LLM, tools, and computation logic."""
    
    def __init__(self, phase_name: str, llm=None, config: Optional[Dict[str, Any]] = None):
        """Initialize compute node with LLM and tools.
        
        Args:
            phase_name: Name of this phase (plan, prepare, postrun, archive)
            llm: Pre-built LLM instance (shared across compute nodes)
            config: Pre-loaded configuration dict
        """
        self.phase_name = phase_name
        self.llm = llm  # Injected, not created here
        self.config = config or {}
        
        # Get tools for this phase (lightweight operation, no I/O)
        self.tools = get_tools_for_phase(phase_name)
        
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
        phase_key = f"{self.phase_name}_phase"
        return prompts.get(phase_key, f"You are a helpful assistant in the {self.phase_name.upper()} phase.")
    
    def execute(self, state: AgentState) -> dict:
        """Template method for compute execution."""
        # Extract messages
        global_messages = list(state.get("global_messages", []))
        local_messages = list(state.get("local_messages", []))
        
        # Do the computation (subclass implements)
        result = self._compute(state, global_messages, local_messages)
        
        # Always clear local_messages after consuming
        result["local_messages"] = [RemoveMessage(id=REMOVE_ALL_MESSAGES)]
        
        return result
    
    def _compute(self, state: AgentState, global_msgs: List, local_msgs: List) -> dict:
        """Override to implement phase-specific computation."""
        raise NotImplementedError
    
    
    def _invoke_tool_llm(self, messages):
        """Helper to invoke LLM with tool calling and comprehensive logging."""
        phase_header = f"[{self.phase_name.upper()} PHASE]"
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
        phase_header = f"[{self.phase_name.upper()} PHASE]"
        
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
    
    def _execute_tool_loop(self, conversation_starter):
        """Execute model-tools loop until no more tool calls are needed.
        
        Args:
            conversation_starter: List of messages to start conversation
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
                    
                    # Execute tools using ToolNode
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
            phase_header = f"[{self.phase_name.upper()} PHASE]"
            raise RuntimeError(f"{phase_header} Tool loop execution failed: {str(e)}") from e
    
    def _extract_artifacts_from_messages(self, messages, patterns=None):
        """
        Extract artifact tuples (file_path, file_type) from tool output messages.
        Only extracts explicit paths from tool outputs - no filesystem scanning.
        """
        import re
        import ast
        
        artifacts = []
        
        for msg in messages:
            if not hasattr(msg, 'content'):
                continue
                
            content = msg.content
            data = None
            
            # Extract data dict from ToolMessage content
            if isinstance(content, dict):
                data = content.get('data', {})
            elif isinstance(content, str):
                # Parse ResultEnvelope repr format: "ok=True data={...}"
                if 'data=' in content:
                    match = re.search(r"data=({.*?})", content)
                    if match:
                        try:
                            data = ast.literal_eval(match.group(1))
                        except:
                            continue
            
            # Extract file_path and file_type
            if data and 'file_path' in data:
                file_path = data['file_path']
                file_type = data.get('file_type', 'file')  # Default to generic 'file'
                artifacts.append((file_path, file_type))
        
        # No fallback scanning - only return what tools explicitly created
        return list(set(artifacts))  # Remove duplicates
    
    def _get_artifact_patterns(self):
        """Get phase-specific patterns - to be overridden by subclasses."""
        # Default/fallback patterns
        return {}


class GateNode:
    """Universal gate node for all phases. No LLM, no tools, just control flow."""
    
    PHASE_TRANSITIONS = {
        "PLAN": "PREPARE",
        "PREPARE": "POSTRUN",
        "POSTRUN": "ARCHIVE",
        "ARCHIVE": "END"
    }
    
    def __init__(self):
        """Initialize gate node - pure control flow, no dependencies."""
        # NO llm, config, or tools!
    
    def execute(self, state: AgentState) -> dict:
        """Handle interrupt and routing - no computation."""
        # Determine current phase and next phase from state
        current_phase = state.get("phase", "PLAN")
        next_phase = self.PHASE_TRANSITIONS.get(current_phase, "END")
        
        # Extract pending data left by compute node
        ui_response = state.get("ui_response", "")
        pending_global_message = state.get("pending_global_message", "")
        pending_assistant_msg = state.get("pending_assistant_msg")
        
        # Create interrupt (pure data construction)
        user_response = interrupt({
            "type": "phase_transition",
            "current_phase": current_phase,
            "next_phase": next_phase,
            "summary": pending_global_message,
            "ui_response": ui_response,
            "options": self._get_options(current_phase, next_phase)
        })
        
        # Transform user response into state delta (pure function)
        return self._route(user_response, pending_global_message, pending_assistant_msg, state, current_phase, next_phase)
    
    def _get_options(self, current_phase: str, next_phase: str) -> dict:
        """Get phase-specific options."""
        # Special case for ARCHIVE phase - simpler options
        if current_phase == "ARCHIVE":
            return {
                "enter": "Complete archiving and exit",
                "esc": "Cancel"
            }
        # Standard options for other phases
        return {
            "enter": f"Proceed to {next_phase}",
            "text": f"Provide feedback and refine in {current_phase}",
            "esc": "More options"
        }
    
    def _route(self, user_response: dict, summary: Optional[str], assistant_msg, state: AgentState, current_phase: str, next_phase: str) -> dict:
        """Pure routing logic - no side effects."""
        action = user_response.get("action", "proceed")
        
        if action == "proceed":
            return {
                "phase": next_phase,
                "global_messages": [AIMessage(content=f"{summary or 'Phase complete'}. Proceeding to {next_phase}.")],
                "local_messages": [RemoveMessage(id=REMOVE_ALL_MESSAGES)],
                "pending_global_message": None,
                "pending_assistant_msg": None
            }
        elif action == "refine":
            feedback = user_response.get("feedback", "")
            messages = []
            
            # Include original user input if available
            original_input = state.get("user_input", "")
            if original_input:
                messages.append(HumanMessage(content=original_input))
            
            # Add assistant's previous response
            if assistant_msg:
                messages.append(assistant_msg)
            
            # Add user's refinement feedback
            messages.append(HumanMessage(content=feedback))
            
            return {
                "phase": current_phase,  # Stay in current phase
                "local_messages": messages,
                "pending_global_message": None,
                "pending_assistant_msg": None
            }
        elif action == "return_to_plan":
            return {
                "phase": "PLAN",
                "local_messages": [RemoveMessage(id=REMOVE_ALL_MESSAGES)],
                "pending_global_message": None,
                "pending_assistant_msg": None
            }
        elif action == "quit":
            return {
                "phase": "END",
                "local_messages": [RemoveMessage(id=REMOVE_ALL_MESSAGES)],
                "pending_global_message": None,
                "pending_assistant_msg": None
            }
        
        return {}  # No change


class PlanNode(BaseNode):
    """PLAN node: generates plan without interrupting."""
    
    def __init__(self, llm=None, config: Optional[Dict[str, Any]] = None):
        super().__init__("plan", llm, config)
    
    def _compute(self, state: AgentState, global_msgs: List, local_msgs: List) -> dict:
        """Compute plan generation or refinement."""
        # Generate or refine plan with combined messages
        plan_analysis = self._generate_or_refine_plan(global_msgs + local_msgs)
        
        # Extract plan dict and add metadata
        plan = plan_analysis.plan.model_dump()
        plan["workspace"] = state["workspace"]
        plan["timestamp"] = datetime.datetime.now().isoformat()
        
        # Save plan to file
        plan_path = Path(state["workspace"]) / "plan.json"
        with open(plan_path, 'w') as f:
            json.dump(plan, f, indent=2)
        
        # Format UI response with questions if any
        ui_response = self._format_plan_with_questions(plan_analysis)
        
        # Create short summary for tracking
        num_tasks = len(plan.get('topology', {}).get('tasks', []))
        plan_summary = f"Generated workflow plan with {num_tasks} task(s)"
        
        # Create AI's response message for potential refinement
        # Build comprehensive assistant message content with full plan details
        assistant_content = f"Generated workflow plan: {json.dumps(plan)}. Analysis: {plan_analysis.analysis}"
        
        # Add questions if present
        if plan_analysis.questions:
            questions_list = [f"{i}. {q}" for i, q in enumerate(plan_analysis.questions, 1)]
            questions_text = f" Questions: {' '.join(questions_list)}"
            assistant_content += questions_text
        
        pending_assistant_msg = AIMessage(content=assistant_content)
        
        # Return state update with pending data for gate
        return {
            "plan": plan,
            "artifacts": [(str(plan_path), 'plan')],
            "ui_response": ui_response,
            "pending_global_message": plan_summary,
            "pending_assistant_msg": pending_assistant_msg
        }
    
    def _generate_or_refine_plan(self, messages: List) -> PlanAnalysis:
        """Generate initial plan or refine existing plan based on messages.
        Returns full PlanAnalysis object to preserve questions."""
        try:
            if self.llm is None:
                raise RuntimeError("LLM not available for plan generation")
            
            # Build system prompt
            system_prompt = self._get_system_prompt()
            
            # Add HPC resource constraints as context (using json.dumps!)
            hpc_partitions = self.config.get("hpc_partitions", {})
            if hpc_partitions:
                resource_msg = SystemMessage(
                    content=f"Available HPC partitions:\n{json.dumps(hpc_partitions)}"
                )
                conversation = [SystemMessage(content=system_prompt), resource_msg] + messages
            else:
                conversation = [SystemMessage(content=system_prompt)] + messages
            
            # Use helper for structured output with error handling
            plan_analysis = self._invoke_structured_llm(
                PlanAnalysis, 
                conversation,
                context_info="(phase=PLAN)"
            )
            
            return plan_analysis
            
        except Exception as e:
            # Helper method already logged the exception details
            raise RuntimeError(f"LLM plan generation failed") from e
    
    def _format_plan_with_questions(self, plan_analysis: PlanAnalysis) -> str:
        """Format plan summary with any clarifying questions."""
        lines = []
        
        # Show analysis
        lines.append(f"**Analysis:** {plan_analysis.analysis}\n")
        
        # Show plan highlights
        plan = plan_analysis.plan
        lines.append(f"**Workflow:** {', '.join([t.id for t in plan.topology.tasks])}")
        lines.append(f"**Material:** {plan.materials.name}")
        lines.append(f"**Confidence:** {plan_analysis.confidence:.0%}\n")
        
        # Show questions if any
        if plan_analysis.questions:
            lines.append("📝 **Clarifying Questions:**")
            for i, q in enumerate(plan_analysis.questions, 1):
                lines.append(f"  {i}. {q}")
            lines.append("\n💡 *Consider these questions when providing feedback*")
        
        return "\n".join(lines)



class PrepareNode(BaseNode):
    """PREPARE node: generates QE inputs and SLURM scripts."""
    
    def __init__(self, llm=None, config: Optional[Dict[str, Any]] = None):
        super().__init__("prepare", llm, config)
    
    def _get_artifact_patterns(self):
        """Get artifact patterns specific to PREPARE phase."""
        return {
            '.in': 'QE input file',
            '.sbatch': 'SLURM script',
        }
    
    def _compute(self, state: AgentState, global_msgs: List, local_msgs: List) -> dict:
        """Compute preparation - generate QE inputs and scripts."""
        # Check if we have an approved plan
        plan = state.get("plan")
        if not plan:
            return {
                "phase": "PREPARE",
                "ui_response": "No approved plan found. Please go back to planning phase.",
                "pending_global_message": "No plan available",
                "pending_assistant_msg": None
            }
        
        # Create conversation for tools
        system_msg = SystemMessage(content=self._get_system_prompt())
        plan_msg = HumanMessage(
            content=f"Execute this plan: {json.dumps(plan)}"
        )
        
        conversation_starter = [system_msg, plan_msg]
        if global_msgs:
            conversation_starter.extend(global_msgs)
        
        # Execute tools
        if self.llm_with_tools is not None and self.tool_node is not None:
            all_artifacts, _ = self._execute_tool_loop(conversation_starter)
            
            # Extract script files using file_type
            script_files = [path for path, ftype in all_artifacts if ftype == 'slurm_script']
            
            # Create summary
            prepare_summary = f"Generated {len(all_artifacts)} files for QE calculations"
            
            # Build appropriate UI message
            if len(script_files) == 1:
                ui_response = f"{prepare_summary}. Submit job with: sbatch {script_files[0]}"
            elif len(script_files) > 1:
                scripts_list = '\n'.join(f"  - sbatch {s}" for s in script_files)
                ui_response = f"{prepare_summary}. Submit jobs with:\n{scripts_list}"
            else:
                ui_response = prepare_summary
            
            # Return state update with pending data for gate
            return {
                "artifacts": all_artifacts,  # Keep full tuples (path, type)
                "ui_response": ui_response,
                "pending_global_message": prepare_summary,
                "pending_assistant_msg": AIMessage(content=prepare_summary)
            }
        else:
            # LLM not available, fail fast
            raise RuntimeError("LLM and tools are required for PrepareNode execution")


    
    


class PostrunNode(BaseNode):
    """POSTRUN node: analyzes results and generates visualizations."""
    
    def __init__(self, llm=None, config: Optional[Dict[str, Any]] = None):
        super().__init__("postrun", llm, config)
    
    def _get_artifact_patterns(self):
        """Get artifact patterns specific to POSTRUN phase."""
        return {
            '.png': 'Plot figure',
            '.pdf': 'PDF figure',
            '.json': 'Analysis results',
        }
    
    def _compute(self, state: AgentState, global_msgs: List, local_msgs: List) -> dict:
        """Compute analysis of results."""
        # Check for workspace
        workspace_dir = Path(state["workspace"])
        if not workspace_dir.exists():
            return {
                "phase": "POSTRUN",
                "ui_response": "Workspace not found. Please run calculations first.",
                "pending_global_message": "No workspace available",
                "pending_assistant_msg": None
            }
        
        # Create conversation for analysis
        system_msg = SystemMessage(content=self._get_system_prompt())
        analysis_msg = HumanMessage(
            content=f"Analyze the calculation results in workspace: {state['workspace']}"
        )
        
        conversation_starter = [system_msg, analysis_msg]
        if global_msgs:
            conversation_starter.extend(global_msgs[-3:])  # Add last 3 messages for context
        
        # Execute analysis tools
        if self.llm_with_tools is not None and self.tool_node is not None:
            all_artifacts, _ = self._execute_tool_loop(conversation_starter)
            
            # Create summary
            postrun_summary = f"Analyzed {len(all_artifacts)} results and generated visualizations"
            
            # Return state update with pending data for gate
            return {
                "artifacts": all_artifacts,  # Keep full tuples (path, type)
                "ui_response": "Analysis complete!",
                "pending_global_message": postrun_summary,
                "pending_assistant_msg": AIMessage(content=postrun_summary)
            }
        else:
            # LLM not available, fail fast
            raise RuntimeError("LLM and tools are required for PostrunNode execution")




class ArchiveNode(BaseNode):
    """ARCHIVE node: generates reports and cleans workspace."""
    
    def __init__(self, llm=None, config: Optional[Dict[str, Any]] = None):
        super().__init__("archive", llm, config)
    
    def _get_artifact_patterns(self):
        """Get artifact patterns specific to ARCHIVE phase."""
        return {
            '.md': 'Report file',
            '.txt': 'Summary file',
        }
    
    def _compute(self, state: AgentState, global_msgs: List, local_msgs: List) -> dict:
        """Compute archive/cleanup operations."""
        # Create conversation for report generation
        system_msg = SystemMessage(content=self._get_system_prompt())
        report_msg = HumanMessage(
            content=f"Generate a comprehensive session report for workspace: {state.get('workspace', 'unknown')}. "
                   f"Artifacts: {state.get('artifacts', [])}. Errors: {state.get('errors', [])}. "
                   f"Previous phase: {state.get('phase', 'unknown')}"
        )
        
        conversation_starter = [system_msg, report_msg]
        if global_msgs:
            conversation_starter.extend(global_msgs[-3:])  # Add last 3 messages for context
        
        # Generate report and cleanup
        if self.llm_with_tools is not None and self.tool_node is not None:
            all_artifacts, _ = self._execute_tool_loop(conversation_starter)
            
            # Create summary
            archive_summary = "Archived calculation results and cleaned workspace"
            
            # Return state update with pending data for gate
            return {
                "artifacts": all_artifacts,  # Keep full tuples (path, type)
                "ui_response": "Session archived with comprehensive report!",
                "pending_global_message": archive_summary,
                "pending_assistant_msg": None  # No refinement needed for archive
            }
        else:
            # LLM not available, fail fast
            raise RuntimeError("LLM and tools are required for ArchiveNode execution")


