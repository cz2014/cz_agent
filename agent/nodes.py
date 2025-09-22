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

from .state import AgentState, encode_artifact, decode_artifact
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

        # Don't automatically clear local_messages - let each node decide
        # This preserves messages during quit-restart scenarios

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
                artifacts.append(encode_artifact(file_type, file_path))
        
        # Return simple list - let reducer handle deduplication
        return artifacts
    
    def _execute_tools_with_retry(self, state, seeded_response):
        """
        Execute exactly one approved batch (seeded_response) with retries.
        - seeded_response MUST have tool calls (required parameter)
        - If success: peek once to get the next proposal and return it
        - If failure: ask for fix and retry, up to MAX_ITERATIONS
        Returns: (succeeded: bool, artifacts: list, final_response: AIMessage, messages_to_add: list)
        """
        MAX_ITERATIONS = self.config.get("request", {}).get("max_iterations", 5)

        # Build conversation starter ONCE at the beginning
        conversation_starter = self._build_conversation_with_context(
            state,
            state.get("global_messages", []),
            state.get("local_messages", [])
        )

        # ASSERTION: seeded_response MUST have tool calls when provided
        assert self._has_calls(seeded_response), "seeded_response must contain tool calls when provided"

        # Initialize tracking
        artifacts_to_add = []
        messages_to_add = []  # Track only NEW messages (not seeded_response)
        current_batch = seeded_response  # What we're currently executing

        for _ in range(MAX_ITERATIONS):
            # Execute the current batch
            tool_result = self.tool_node.invoke({"messages": [current_batch]})
            tool_messages = tool_result.get("messages", [])
            messages_to_add.extend(tool_messages)

            # Evaluate results
            has_failures = False
            for msg in tool_messages:
                if self._is_result_ok(msg):
                    artifacts = self._extract_artifacts_from_messages([msg])
                    artifacts_to_add.extend(artifacts)
                else:
                    has_failures = True

            if not has_failures:
                # Success -> peek for next batch
                conversation = conversation_starter + messages_to_add
                peek_response = self._invoke_tool_llm(conversation)
                # messages_to_add.append(peek_response)
                return (True, artifacts_to_add, peek_response, messages_to_add)

            # Failure -> ask for fix
            conversation = conversation_starter + messages_to_add
            fix_response = self._invoke_tool_llm(conversation)
            messages_to_add.append(fix_response)

            if self._has_calls(fix_response):
                current_batch = fix_response  # Update what to execute next
                # Continue retry loop
            else:
                # No fix available
                return (False, artifacts_to_add, fix_response, messages_to_add[:-1])

        # Exhausted retries
        return (False, artifacts_to_add, messages_to_add[-1], messages_to_add[:-1])
    
    def _get_artifact_patterns(self):
        """Get phase-specific patterns - to be overridden by subclasses."""
        # Default/fallback patterns
        return {}
    
    def _build_conversation_with_context(self, state, global_msgs, local_msgs, temp_context=None):
        """Build conversation with all context - enhanced to accept temp_context."""
        conversation = []

        # System prompt
        conversation.append(SystemMessage(content=self._get_system_prompt()))

        # Add existing plan for both PLAN and PREPARE phases
        if state.get("plan"):
            if self.phase_name == "plan":
                # For PLAN refinement: show current plan
                conversation.append(SystemMessage(
                    content=f"Existing plan: {json.dumps(state['plan'])}"
                ))
            elif self.phase_name == "prepare":
                # For PREPARE: execute plan
                conversation.append(HumanMessage(
                    content=f"Execute plan: {json.dumps(state['plan'])}"
                ))

        # HPC constraints for PLAN phase
        if self.phase_name == "plan":
            hpc_partitions = self.config.get("hpc_partitions", {})
            if hpc_partitions:
                conversation.append(SystemMessage(
                    content=f"Available HPC partitions:\n{json.dumps(hpc_partitions)}"
                ))

        # Recent global messages (all)
        if global_msgs:
            conversation.extend(global_msgs)

        # User feedback from Gate (refine scenarios) with token management
        if local_msgs:
            max_local = self.config.get("request", {}).get("max_local_messages", 50)
            if len(local_msgs) > max_local:
                local_msgs = local_msgs[-max_local:]  # Keep last N messages
            conversation.extend(local_msgs)

        # Previous results (from interrupts)
        if state.get("pending_assistant_msg"):
            conversation.append(state["pending_assistant_msg"])

        # Add temporary context at the end if provided
        if temp_context:
            conversation.append(SystemMessage(content=f"Context: {json.dumps(temp_context)}"))

        return conversation
    
    def _is_result_ok(self, msg):
        """Check if tool execution succeeded - shared helper."""
        if not hasattr(msg, 'content'):
            return False
        
        content = msg.content
        if isinstance(content, dict):
            return content.get('ok', False)
        elif isinstance(content, str):
            return 'ok=True' in content
        return False
    
    def _format_tool_calls_for_display(self, tool_calls, existing_artifacts=None):
        """Format tool calls for user display - shared by phases that propose tools."""
        lines = []

        if existing_artifacts:
            lines.append(f"✅ Already generated: {len(existing_artifacts)} file(s)\n")

        # Include tool count for test compatibility
        num_tools = len(tool_calls)
        lines.append(f"📋 Proposed {num_tools} tool(s) to execute:\n")
        for i, tc in enumerate(tool_calls, 1):
            name = tc.get("name", "unknown")
            args = tc.get("args", {})

            # Convert args to string representation, truncate if too long
            args_str = str(args)
            if len(args_str) > 80:  # Limit to roughly one line
                args_str = args_str[:77] + "..."

            lines.append(f"{i}. **{name}**: {args_str}")

        return "\n".join(lines)
    
    def _has_calls(self, response):
        """Check if response has tool calls."""
        return hasattr(response, 'tool_calls') and bool(response.tool_calls)


class GateNode(BaseNode):
    """Universal gate node for all phases with summary generation capability."""

    PHASE_TRANSITIONS = {
        "PLAN": "PREPARE",
        "PREPARE": "POSTRUN",
        "POSTRUN": "ARCHIVE",
        "ARCHIVE": "END"
    }

    BACK_TRANSITIONS = {
        "PREPARE": "PLAN",
        "POSTRUN": "PREPARE",
        "ARCHIVE": "POSTRUN"
        # Note: PLAN has no back transition
    }

    def __init__(self, llm=None, config: Optional[Dict[str, Any]] = None):
        """Initialize gate node with LLM for summary generation."""
        super().__init__("gate", llm, config)
        # Note: phase_name="gate" won't match any tools, so no tools loaded
    
    def _get_cleared_fields(self):
        """Return dict of commonly cleared fields."""
        return {
            "pending_assistant_msg": None,
            "prepare_step": None,
            "prepare_proposed_calls": None,
            "user_input": None
        }
    
    def _build_local_messages(self, state, feedback=None):
        """Add messages (except user's input) to the local messages."""
        messages = []
        if state.get("pending_assistant_msg"):
            messages.append(state["pending_assistant_msg"])
        if feedback:
            messages.append(HumanMessage(content=feedback))
        return messages
    
    def execute(self, state: AgentState) -> dict:
        """Handle interrupt and routing - unified for all phases."""
        current_phase = state.get("phase", "PLAN")
        
        # Check for PREPARE tool approval interrupt
        if current_phase == "PREPARE":
            prepare_step = state.get("prepare_step")
            
            if prepare_step == "await_approval":
                # Tool approval interrupt - but use same interrupt structure
                interrupt_type = "tool_approval"
                next_phase = "PREPARE"  # Stay in PREPARE
            elif prepare_step == "finalize":
                # Normal phase transition
                interrupt_type = "phase_transition"
                next_phase = self.PHASE_TRANSITIONS.get(current_phase)
            else:
                # Everything else (None, etc.) - loop back to compute
                return {"phase": "PREPARE"}
        else:
            # Normal phase transition for other phases
            interrupt_type = "phase_transition"
            next_phase = self.PHASE_TRANSITIONS.get(current_phase, "END")
        
        # Extract UI response (no need for separate summary)
        ui_response = state.get("ui_response", "")

        # Create simplified interrupt structure (NO summary field!)
        user_response = interrupt({
            "type": interrupt_type,
            "current_phase": current_phase,
            "next_phase": next_phase or "END",  # Ensure next_phase is never None
            "ui_response": ui_response,
            "options": self._get_options(interrupt_type, current_phase, next_phase or "END")
        })
        
        # Check if it's the interrupt Command or user response
        if not isinstance(user_response, dict):
            return user_response
        
        # Use unified _route for all routing
        return self._route(user_response, state, interrupt_type, current_phase, next_phase or "END")
    
    def _get_options(self, interrupt_type: str, current_phase: str, next_phase: str) -> dict:
        """Get interrupt-specific options."""
        if interrupt_type == "tool_approval":
            return {
                "enter": "Approve and execute",
                "text": "Provide feedback to refine",
                "q": "More options"  # Consistent with other phases
            }
        elif current_phase == "ARCHIVE":
            return {
                "enter": "Complete archiving and exit",
                "q": "Cancel"  # Use 'q' instead of 'esc'
            }
        else:
            # Standard phase transition options
            return {
                "enter": f"Proceed to {next_phase}",
                "text": f"Provide feedback and refine in {current_phase}",
                "q": "More options"  # Consistent 'q' for more options
            }
    
    def _route(self, user_response: dict, state: AgentState, interrupt_type: str, current_phase: str, next_phase: str) -> dict:
        """Unified routing for all interrupts."""
        action = user_response.get("action", "proceed")

        # Generate summary for phase transitions (proceed or back)
        phase_summary_message = None
        if action in ["proceed", "back"] and interrupt_type == "phase_transition":
            # Build full conversation with local messages still available
            conversation = self._build_conversation_with_context(
                state,
                state.get("global_messages", []),
                state.get("local_messages", [])
            )

            # Add summary prompt
            summary_prompt = self.config.get("summary_prompt", "")
            if summary_prompt:
                conversation.append(SystemMessage(content=summary_prompt))

            # Generate structured summary
            from .schemas import PhaseSummary
            summary = self._invoke_structured_llm(PhaseSummary, conversation)

            # Determine target phase for unified headline
            if action == "proceed":
                target_phase = self.PHASE_TRANSITIONS.get(current_phase, "END")
            else:  # back
                target_phase = self.BACK_TRANSITIONS.get(current_phase, "PLAN")

            # Create unified headline with JSON summary
            headline = f"=== HISTORICAL PHASE TRANSITION: {current_phase} → {target_phase} ==="
            summary_json = summary.model_dump_json(indent=2)
            phase_summary_message = f"{headline}\nPhase Summary:\n{summary_json}"

        # Handle tool approval separately (no summary needed)
        if interrupt_type == "tool_approval":
            if action == "proceed":
                # Add the approved tool proposal to local_messages
                # The add_messages reducer will append it to existing messages
                return {
                    "phase": "PREPARE",
                    "prepare_step": None,
                    "local_messages": self._build_local_messages(state)  # Returns [pending_assistant_msg]
                }
            elif action == "refine":
                feedback = user_response.get("feedback", "")
                # Clear proposals to trigger re-proposal, but keep assistant msg for context
                return {
                    "phase": "PREPARE",
                    "prepare_step": None,
                    "prepare_proposed_calls": None,  # Clear to trigger re-proposal
                    "local_messages": [HumanMessage(content=feedback)]
                }

        # Phase transition actions
        update = self._get_cleared_fields()

        if action == "proceed":
            # Phase transition with summary
            update.update({
                "phase": next_phase,
                "global_messages": [AIMessage(content=phase_summary_message)] if phase_summary_message else [],
                "local_messages": [RemoveMessage(id=REMOVE_ALL_MESSAGES)]
            })
        
        elif action == "refine":
            # Phase transition refinement
            feedback = user_response.get("feedback", "")
            messages = self._build_local_messages(state, feedback)
            update.update({
                "phase": current_phase,
                "local_messages": messages
            })
        
        elif action == "back":
            # Go back to previous phase with summary
            back_phase = self.BACK_TRANSITIONS.get(current_phase, "PLAN")
            update.update({
                "phase": back_phase,
                "global_messages": [AIMessage(content=phase_summary_message)] if phase_summary_message else [],
                "local_messages": [RemoveMessage(id=REMOVE_ALL_MESSAGES)]
            })
        
        elif action == "quit":
            messages = self._build_local_messages(state)
            update.update({
                "phase": "END"
            })
        
        return update if action != "unknown" else {}  # Return empty dict for unknown actions
    
    # _handle_tool_approval method removed - functionality merged into unified _route


class PlanNode(BaseNode):
    """PLAN node: generates plan without interrupting."""
    
    def __init__(self, llm=None, config: Optional[Dict[str, Any]] = None):
        super().__init__("plan", llm, config)
    
    def _compute(self, state: AgentState, global_msgs: List, local_msgs: List) -> dict:
        """Compute plan generation or refinement."""
        # Build conversation using shared helper
        conversation = self._build_conversation_with_context(
            state, global_msgs, local_msgs
        )

        # Generate or refine plan with conversation
        plan_analysis = self._generate_or_refine_plan(conversation)

        # Extract plan dict and add metadata
        plan = plan_analysis.plan.model_dump()
        plan["workspace"] = state["workspace"]
        plan["timestamp"] = datetime.datetime.now().isoformat()

        # Save plan to file
        plan_path = Path(state["workspace"]) / "plan.json"
        with open(plan_path, 'w') as f:
            json.dump(plan, f, indent=2)

        # Keep EXISTING ui_response logic unchanged
        ui_response = self._format_plan_with_questions(plan_analysis)

        # Keep EXISTING assistant message for refinement context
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
            "artifacts": [encode_artifact('plan', str(plan_path))],
            "ui_response": ui_response,  # Keep existing display
            "pending_assistant_msg": pending_assistant_msg  # Keep existing context
        }
    
    def _generate_or_refine_plan(self, conversation: List) -> PlanAnalysis:
        """Generate initial plan or refine existing plan based on conversation.
        Returns full PlanAnalysis object to preserve questions."""
        try:
            if self.llm is None:
                raise RuntimeError("LLM not available for plan generation")
            
            # Use helper for structured output with error handling
            # Note: conversation already includes system prompt and HPC resources from _build_conversation_with_context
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
        lines.append(f"**Materials:** {', '.join([m.name for m in plan.materials])}")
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
    
    def _decide_prepare_action(self, state: AgentState, local_msgs: List) -> str:
        """Decide the next PREPARE action based on context.

        Returns:
            'propose' - Need to propose tools for approval
            'run' - Ready to execute approved tools
            'finalize' - Ready to finalize the phase
        """
        prepare_step = state.get("prepare_step")

        # Check explicit states first
        if prepare_step == "finalize":
            return "finalize"
        elif prepare_step == "await_approval":
            return "propose"  # Still waiting, shouldn't happen but be safe

        # Check if we have approved tools to run
        pending_assistant_msg = state.get("pending_assistant_msg")
        prepare_proposed_calls = state.get("prepare_proposed_calls")

        # If we have proposals and assistant message but no prepare_step, we're approved to run
        if prepare_proposed_calls and pending_assistant_msg and not prepare_step:
            return "run"

        # Check for user feedback (refinement request) - must be last message and HumanMessage
        has_user_feedback = (
            len(local_msgs) > 0 and
            isinstance(local_msgs[-1], HumanMessage)
        )

        if has_user_feedback:
            return "propose"  # Re-propose with feedback

        # First time or need new proposal
        if not pending_assistant_msg:
            return "propose"

        return "finalize"  # Nothing left to do
    
    def _compute(self, state: AgentState, global_msgs: List, local_msgs: List) -> dict:
        """Main PREPARE logic with helper-based dispatch."""
        
        # Precondition: Check plan exists
        plan = state.get("plan")
        if not plan:
            return {
                "phase": "PREPARE",
                "ui_response": "No approved plan found. Please go back to planning phase.",
                "pending_assistant_msg": None
            }
        
        # Get action from helper
        action = self._decide_prepare_action(state, local_msgs)
        
        # Dispatch based on action
        if action == "finalize":
            return self._finalize_prepare(state)
        
        elif action == "propose":
            # PROPOSAL PATH
            # Build conversation (local_msgs already empty list if no feedback)
            conversation = self._build_conversation_with_context(
                state, global_msgs, local_msgs
            )
            
            response = self._invoke_tool_llm(conversation)
            
            if self._has_calls(response):
                # Propose tools for approval
                ui_response = self._format_tool_calls_for_display(
                    response.tool_calls, state.get("artifacts", [])
                )
                return {
                    "prepare_step": "await_approval",
                    "prepare_proposed_calls": response.tool_calls,
                    "pending_assistant_msg": response,
                    "ui_response": ui_response
                    # Don't add to local_messages - run path will handle it
                }
            else:
                # No tools needed
                return {"prepare_step": "finalize"}
        
        else:  # action == "run"
            # EXECUTION PATH - use unified retry mechanism
            # Execute with seeded response (the approved proposal)
            all_succeeded, artifacts_to_add, final_response, messages_to_add = self._execute_tools_with_retry(
                state=state,
                seeded_response=state.get("pending_assistant_msg")
            )
            
            # Decide next action based on success and final response
            has_more_calls = self._has_calls(final_response)

            if has_more_calls:
                # Branches 1 & 3: More tools to execute (either next batch or fixes)
                ui_response = self._format_tool_calls_for_display(
                    final_response.tool_calls, artifacts_to_add
                )

                # Prepend failure notice if tools failed
                if not all_succeeded:
                    ui_response = "Previous tools failed. Proposed fixes:\n\n" + ui_response

                return {
                    "prepare_step": "await_approval",
                    "prepare_proposed_calls": final_response.tool_calls,
                    "pending_assistant_msg": final_response,
                    "ui_response": ui_response,
                    "artifacts": artifacts_to_add,
                    "local_messages": messages_to_add
                }

            elif all_succeeded:
                # Branch 2: Success with no more tools - finalize
                return {
                    "prepare_step": "finalize",
                    "artifacts": artifacts_to_add,
                    "local_messages": messages_to_add
                }

            else:
                # Branch 4: Failed with no fix - ask for guidance
                ui_response = ("Tool execution failed and no automatic fix available.\n\n"
                               "The error details are in the conversation history.\n"
                               "Please provide additional guidance to help resolve the issue.")

                return {
                    "prepare_step": "await_approval",
                    "prepare_proposed_calls": None,
                    "pending_assistant_msg": final_response,
                    "ui_response": ui_response,
                    "artifacts": artifacts_to_add,
                    "local_messages": messages_to_add
                }
    
    def _finalize_prepare(self, state):
        """Finalize preparation phase."""
        # Keep EXISTING ui_response logic
        all_artifacts = state.get("artifacts", [])
        script_files = []
        for artifact in all_artifacts:
            type_, path = decode_artifact(artifact)
            if type_ == 'slurm_script':
                script_files.append(path)

        prepare_display = f"Generated {len(all_artifacts)} files for QE calculations"

        if len(script_files) == 1:
            ui_response = f"{prepare_display}. Submit job with: sbatch {script_files[0]}"
        elif len(script_files) > 1:
            scripts_list = '\n'.join(f"  - sbatch {s}" for s in script_files)
            ui_response = f"{prepare_display}. Submit jobs with:\n{scripts_list}"
        else:
            ui_response = prepare_display

        return {
            "ui_response": ui_response,  # Keep existing display
            "pending_assistant_msg": AIMessage(content=prepare_display),  # Simple context
            "prepare_step": None,  # Clear for next phase
            "prepare_proposed_calls": None
        }


    
    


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
                "pending_assistant_msg": None
            }
        
        # TODO: Refactor to separate proposal and execution phases like PrepareNode
        # Currently commented out as _execute_tools_with_retry now requires seeded_response
        # and cannot be used for initial proposal

        # Execute analysis tools directly (no approval needed for POSTRUN)
        # if self.llm_with_tools is not None and self.tool_node is not None:
        #     # Add analysis request to local messages
        #     local_msgs_with_request = list(local_msgs) + [HumanMessage(
        #         content=f"Analyze the calculation results in workspace: {state['workspace']}"
        #     )]
        #
        #     # Update state with the request
        #     state_with_request = {**state, "local_messages": local_msgs_with_request}
        #
        #     # Execute tools (will propose first since no seeded_response)
        #     success, all_artifacts, final_response, all_messages = self._execute_tools_with_retry(
        #         state=state_with_request,
        #         seeded_response=None
        #     )
        #
        #     # Return state update
        #     return {
        #         "artifacts": all_artifacts,
        #         "ui_response": "Analysis complete!",
        #         "local_messages": all_messages
        #     }
        # else:
        #     # LLM not available, fail fast
        #     raise RuntimeError("LLM and tools are required for PostrunNode execution")

        # Temporary placeholder until refactored
        return {
            "ui_response": "PostrunNode temporarily disabled - needs refactoring",
            "pending_assistant_msg": None
        }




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
        # TODO: Refactor to separate proposal and execution phases like PrepareNode
        # Currently commented out as _execute_tools_with_retry now requires seeded_response
        # and cannot be used for initial proposal

        # Create conversation for report generation
        # Execute archiving tools directly (no approval needed for ARCHIVE)
        # if self.llm_with_tools is not None and self.tool_node is not None:
        #     # Add archive request to local messages
        #     local_msgs_with_request = list(local_msgs) + [HumanMessage(
        #         content=f"Generate a comprehensive session report for workspace: {state.get('workspace', 'unknown')}. "
        #                f"Artifacts: {state.get('artifacts', [])}. Errors: {state.get('errors', [])}. "
        #                f"Previous phase: {state.get('phase', 'unknown')}"
        #     )]
        #
        #     # Update state with the request
        #     state_with_request = {**state, "local_messages": local_msgs_with_request}
        #
        #     # Execute tools (will propose first since no seeded_response)
        #     success, all_artifacts, final_response, all_messages = self._execute_tools_with_retry(
        #         state=state_with_request,
        #         seeded_response=None
        #     )
        #
        #     # Return state update
        #     return {
        #         "artifacts": all_artifacts,
        #         "ui_response": "Session archived with comprehensive report!",
        #         "local_messages": all_messages
        #     }
        # else:
        #     # LLM not available, fail fast
        #     raise RuntimeError("LLM and tools are required for ArchiveNode execution")

        # Temporary placeholder until refactored
        return {
            "ui_response": "ArchiveNode temporarily disabled - needs refactoring",
            "pending_assistant_msg": None
        }


