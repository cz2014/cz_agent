"""
LangGraph nodes for each phase of the workflow.
"""
import json
import datetime
import logging
import xmltodict
from typing import Dict, Any, Optional, List, Tuple, Union
from pathlib import Path
from collections import Counter
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, RemoveMessage
from langgraph.types import interrupt, Command
from langgraph.graph.message import REMOVE_ALL_MESSAGES

from .state import AgentState, encode_artifact, decode_artifact
from .tools import get_tools_for_phase
from .schemas import ComputationalPlan, RouterResult, ClarifyResult, ToolSelectionReAct, ActItem, DeferredItem, ReflectionResult

# Module logger
logger = logging.getLogger("cz_agent.nodes")


class BaseNode:
    """Base for all nodes. Owns LLM, tools, and computation logic."""

    def __init__(self, phase_name: str, llm=None, config: Optional[Dict[str, Any]] = None, workspace_name: str = "default"):
        """Initialize compute node with LLM and tools.

        Args:
            phase_name: Name of this phase (plan, prepare)
            llm: Pre-built LLM instance (shared across compute nodes)
            config: Pre-loaded configuration dict
            workspace_name: Workspace identifier for logger namespacing
        """
        self.phase_name = phase_name
        self.llm = llm  # Injected, not created here
        self.config = config or {}
        self.workspace_name = workspace_name  # For workspace-aware logging
        
        # Get tools for this phase (lightweight operation, no I/O)
        self.tools = get_tools_for_phase(phase_name)

        # Don't bind tools yet - do it lazily via property
        self._llm_with_tools = None
        # Initialize ToolNode lazily
        self._tool_node = None

    def _get_config(self, *keys, config_file="llm_config.yaml"):
        """Get config value by nested keys, fail if not found.

        Args:
            *keys: Nested keys to traverse (e.g., "system_prompts", "tool_selection_prompt")
            config_file: Config file name for error messages (default: llm_config.yaml)

        Returns:
            The config value at the specified path

        Raises:
            KeyError: If any key in the path is not found

        Examples:
            self._get_config("system_prompts", "tool_selection_prompt")
            self._get_config("request", "max_iterations")
            self._get_config("hpc_partitions")
        """
        value = self.config
        key_path = []
        for key in keys:
            key_path.append(key)
            if isinstance(value, dict) and key in value:
                value = value[key]
            else:
                path_str = " -> ".join(key_path)
                raise KeyError(
                    f"Configuration key '{path_str}' not found in {config_file}. "
                    f"Please verify your configuration file at profiles/{config_file}"
                )
        return value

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
        prompts = self._get_config("system_prompts")
        phase_key = f"{self.phase_name}_phase"
        return prompts.get(phase_key, f"You are a helpful assistant in the {self.phase_name.upper()} phase.")
    
    def execute(self, state: AgentState) -> dict:
        """Execute with approval flow for tool-using nodes.
        PlanNode overrides this entirely since it doesn't use tools."""

        # Local staging area for messages (not a state field)
        pending_local_msgs = []

        # Fail-fast: only supported phase_step at compute time is None
        phase_step = state.get("phase_step")
        assert phase_step is None, f"{self.__class__.__name__}.execute received interrupt state phase_step={phase_step!r}"

        # Decide action based on proposals
        if state.get("phase_proposed_calls"):
            # Approved proposals exist → execute them
            return self._execute_tools(state, pending_local_msgs)
        else:
            # No proposals → generate new proposal
            return self._propose_tool_evidence(state, pending_local_msgs)

    def _invoke_tool_llm(self, messages):
        """Helper to invoke LLM with tool calling and comprehensive logging."""
        phase_header = f"[{self.phase_name.upper()} PHASE]"
        llm_logger = logging.getLogger(f"cz_agent.{self.workspace_name}.tool")
        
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
        llm_logger = logging.getLogger(f"cz_agent.{self.workspace_name}.structured")

        # Log input messages for debugging
        llm_logger.info(f"[INVOKING] {phase_header} === STRUCTURED LLM INPUT === {context_info}")
        for i, msg in enumerate(messages):
            msg_type = type(msg).__name__
            content_preview = str(msg.content)[:500] + ("..." if len(str(msg.content)) > 500 else "")
            llm_logger.debug(f"[INVOKING] {phase_header} Message {i+1} [{msg_type}]: {content_preview}")

        try:
            # Use include_raw=True to capture both parsed and raw output
            structured_llm = self.llm.with_structured_output(schema, include_raw=True)
            result = structured_llm.invoke(messages)
            
            # Log structured response to session.log for debugging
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

    def _build_conversation_with_context(self, state, pending_local_msgs=None, temp_context=None):
        """Build conversation with all context in proper order.

        Args:
            state: Current agent state
            pending_local_msgs: Local staging area for current execution (list, not state field)
            temp_context: Optional call-specific messages to append at end (BaseMessage or List[BaseMessage])

        Order:
        1. Pre-defined messages (system prompt, plan, phase-specific context)
        2. Global messages (phase summaries)
        3. Local messages (user inputs, tool executions)
        4. Pending local messages (staged messages from current execution)
        5. Temporary context (call-specific messages)
        """
        conversation = []

        # Extract messages from state
        global_msgs = list(state.get("global_messages", []))
        local_msgs = list(state.get("local_messages", []))

        # 1. Pre-defined messages
        # System prompt
        conversation.append(SystemMessage(content=self._get_system_prompt()))

        # Add plan for ALL phases that need it
        if state.get("plan"):
            conversation.append(HumanMessage(
                content=f"We have a plan: {json.dumps(state['plan'])}"
            ))

        # Add phase-specific context
        if self.phase_name == "prepare":
            # Add current artifacts for PREPARE phase
            artifacts_info = self._format_artifacts_for_context(state)
            conversation.append(SystemMessage(content=artifacts_info))

            # For PREPARE: provide full plugin documentation
            plugins_yaml = self._get_config("plugins_yaml")
            conversation.append(SystemMessage(
                content=f"Python execution plugins and validators reference:\n\n{plugins_yaml}"
            ))

        # 2. Global messages (all)
        if global_msgs:
            conversation.extend(global_msgs)

        # 3. Local messages with token management
        if local_msgs:
            max_local = self._get_config("request", "max_local_messages")
            if len(local_msgs) > max_local:
                local_msgs = local_msgs[-max_local:]  # Keep last N messages
            conversation.extend(local_msgs)

        # 4. Pending local messages (staged from current execution - local variable, not state field)
        # No duplicate check needed - by design they don't overlap with local_msgs
        if pending_local_msgs:
            conversation.extend(pending_local_msgs)

        # 5. Temporary context (call-specific messages)
        if temp_context:
            if isinstance(temp_context, list):
                conversation.extend(temp_context)
            else:
                # Single BaseMessage
                conversation.append(temp_context)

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
    
    def _format_tools_for_display(self, tool_calls, artifacts=None, tool_results=None):
        """Format tool proposals with optional completion summary for user display.

        Args:
            tool_calls: List of proposed tool calls
            artifacts: Optional list of artifacts generated in current execution
            tool_results: Optional list of ToolMessages from completed batch
        """
        lines = []

        # Section 1: Show completed work summary (if tool_results provided)
        if tool_results:
            successful_count = sum(1 for msg in tool_results if self._is_result_ok(msg))
            lines.append("**Completed Work:**")
            lines.append(f"- Successfully executed {successful_count} tool(s)")
            if artifacts:
                lines.append(f"- Generated {len(artifacts)} artifact(s)")
            lines.append("")

        # Section 2: Show proposed work
        num_tools = len(tool_calls)
        lines.append("**Proposed Work:**")
        lines.append(f"Proposed {num_tools} tool(s) to execute:\n")
        for i, tc in enumerate(tool_calls, 1):
            name = tc.get("name", "unknown")
            args = tc.get("args", {})

            # Convert args to string representation, truncate if too long
            args_str = str(args)
            if len(args_str) > 80:  # Limit to roughly one line
                args_str = args_str[:77] + "..."

            lines.append(f"{i}. **{name}**: {args_str}")

        return "\n".join(lines)

    def _format_phase_finalization(self, state: AgentState, phase_name: Optional[str] = None) -> str:
        """Format phase completion message with artifact listing.

        Returns a general completion message showing:
        - Phase name
        - Total artifact count
        - List of artifacts with type and path

        Args:
            state: Current agent state with local_artifacts list
            phase_name: Optional phase name override (defaults to self.phase_name)

        Returns:
            Formatted completion message for UI display
        """
        phase = phase_name or self.phase_name
        all_artifacts = state.get("local_artifacts", [])

        if not all_artifacts:
            return f"{phase.upper()} phase complete. No artifacts generated."

        # Build artifact listing
        lines = [f"{phase.upper()} phase complete. Generated {len(all_artifacts)} artifact(s):"]

        for artifact in all_artifacts:
            type_, path = decode_artifact(artifact)
            lines.append(f"  - {type_}: {path}")

        return "\n".join(lines)

    def _format_evidence_for_selection(self, store, all_summaries: List[Dict]) -> str:
        """Format evidence summaries for tool selection using XML.

        Args:
            store: EvidenceStore instance (unused, kept for compatibility)
            all_summaries: List of dicts with query_id, query, summary keys

        Returns:
            XML-formatted string with all evidence summaries
        """
        if not all_summaries:
            return ""

        # Wrap summaries in XML structure
        data = {"all_evidence": {"evidence": all_summaries}}
        return xmltodict.unparse(data, pretty=True)

    def _format_evidence_for_execution(self, store, query_ids: List[str]) -> str:
        """Format evidence for parameter inference using XML.

        Args:
            store: EvidenceStore instance
            query_ids: List of evidence query_ids bound to tools

        Returns:
            XML-formatted string with bound evidence summaries
        """
        if not query_ids:
            return ""

        # Fetch complete summary data for each query_id
        evidence_list = []
        for query_id in query_ids:
            summary_data = store.get_collective_summary(query_id)
            if summary_data:
                evidence_list.append(summary_data)

        if not evidence_list:
            return ""

        # Wrap in XML structure
        data = {"bound_evidence": {"evidence": evidence_list}}
        return xmltodict.unparse(data, pretty=True)

    def _format_reference_docs_info(self, reference_docs: List[Dict]) -> str:
        """Format reference document information for routing context.

        Args:
            reference_docs: List of reference doc dicts with 'name' and 'description' keys

        Returns:
            Formatted string with document names and descriptions, or explicit message if no docs
        """
        if not reference_docs:
            return "\n\n**Available Reference Documents:** None configured. You MUST NOT choose 'ask_references' action in your routing decision."

        lines = ["\n\nAvailable Reference Documents:"]
        for ref in reference_docs:
            name = ref.get("name", "Unknown")
            description = ref.get("description", "")
            lines.append(f"- {name}: {description}")

        return "\n".join(lines)

    def _format_artifacts_for_context(self, state: AgentState) -> str:
        """Format local artifacts for LLM conversation context.

        Always returns a non-empty string indicating artifact status.

        Args:
            state: Current agent state with local_artifacts list

        Returns:
            Formatted string listing all available artifacts by type,
            or explicit message if no artifacts exist
        """
        local_artifacts = state.get("local_artifacts", [])

        if not local_artifacts:
            return "Current Artifacts: No artifacts created in current phase."

        # Group artifacts by type
        artifacts_by_type = {}
        for artifact in local_artifacts:
            type_, path = decode_artifact(artifact)
            if type_ not in artifacts_by_type:
                artifacts_by_type[type_] = []
            artifacts_by_type[type_].append(path)

        # Build formatted output
        lines = ["Current Artifacts Available:"]
        for type_ in sorted(artifacts_by_type.keys()):
            paths = artifacts_by_type[type_]
            lines.append(f"\n{type_.upper()}:")
            for path in paths:
                lines.append(f"  - {path}")

        return "\n".join(lines)

    def _propose_tool_evidence(self, state: AgentState, pending_local_msgs: List, artifacts=None, tool_results=None) -> dict:
        """Lightweight tool proposal without parameter inference (Step 1: no evidence keys yet).

        Args:
            state: Current agent state
            pending_local_msgs: Local staging area for messages (mutable list)
            artifacts: Optional list of artifacts generated in current execution
            tool_results: Optional list of ToolMessages from completed batch

        Uses minimal LLM context:
        - Conversation history (compressed)
        - Short tool descriptions (NOT full schemas)
        - For Step 2: Evidence index with summaries

        Returns lightweight proposals: {tool_name, reasons}
        Step 2 will add: {tool_name, evidence_keys, reasons}
        """
        # Build short tool descriptions (name + docstring summary)
        tool_descriptions = []
        for tool in self.tools:
            name = tool.name
            # Extract first line of docstring as short description
            doc = tool.description if hasattr(tool, 'description') else (tool.__doc__ or "No description")
            # Get first line only
            short_desc = doc.split('\n')[0].strip() if doc else "Tool function"
            tool_descriptions.append(f"- {name}: {short_desc}")

        tools_section = "\n".join(tool_descriptions)

        # Get tool selection prompt from config
        tool_selection_prompt = self._get_config("system_prompts", "tool_selection_prompt")

        # Get evidence context if available
        from mcp_tools.store import EvidenceStore
        store = EvidenceStore()
        all_summaries = store.list_all_collective_summaries()
        evidence_context = self._format_evidence_for_selection(store, all_summaries) if all_summaries else None

        # Build temporary context: Available tools → Evidence → Tool selection prompt (reference data, not persisted)
        temp_context = [
            SystemMessage(content=f"Available tools (short descriptions):\n{tools_section}"),
            SystemMessage(content=evidence_context) if evidence_context else None,
            SystemMessage(content=tool_selection_prompt)
        ]
        # Filter out None entries
        temp_context = [msg for msg in temp_context if msg is not None]

        # Build conversation with tool selection prompt and tool descriptions in temp_context
        conversation = self._build_conversation_with_context(state, pending_local_msgs, temp_context)

        # Use structured output to get tool selections (ReAct style)
        result = self._invoke_structured_llm(ToolSelectionReAct, conversation, context_info="(tool_selection)")

        # Validate structured output - handle empty LLM responses
        if result is None:
            error_msg = "LLM failed to generate valid tool selection (returned empty response). This may be due to provider limitations."
            logger.error(f"[PREPARE] {error_msg}")
            return {
                "phase_step": "await_approval",
                "phase_proposed_calls": None,
                "ui_response": error_msg,
                "local_messages": pending_local_msgs,
            }

        # Check if selected tool is finish_phase (signals phase completion)
        if result.act.tool_name == "finish_phase":
            # No real tools needed - finalize phase
            result_msg = AIMessage(
                content=f"Tool selection (ReAct): Thought: {result.thought}; Act: finish_phase - No more tools needed for this phase."
            )
            pending_local_msgs.append(result_msg)

            ui_response = self._format_phase_finalization(state)
            return {
                "phase_step": "finalize",
                "phase_proposed_calls": None,
                "ui_response": ui_response,
                "artifacts": artifacts or [],
                "local_artifacts": artifacts or [],
                "local_messages": pending_local_msgs
            }
        else:
            # Real tool selected - propose it
            # Add LLM result to pending_local_msgs (will be persisted)
            tool_names = [result.act.tool_name]

            # Build comprehensive result message including thought, act, and deferred
            result_parts = [f"Tool selection (ReAct):"]
            result_parts.append(f"Thought: {result.thought}")
            result_parts.append(f"Act: {tool_names[0]}")
            if result.deferred:
                deferred_summary = [f"{item.tool_name} (wait_for: {', '.join(item.wait_for)})" for item in result.deferred]
                result_parts.append(f"Deferred: {deferred_summary}")

            result_msg = AIMessage(content="; ".join(result_parts))
            pending_local_msgs.append(result_msg)

            # Convert to tool_calls format for compatibility (include evidence_ids as query_ids)
            tool_calls = [{
                "name": result.act.tool_name,
                "args": {},
                "reasons": result.act.reason or "",
                "evidence_ids": result.act.evidence_ids
            }]

            # Format for UI display with completion summary
            ui_response = self._format_tools_for_display(
                tool_calls,
                artifacts=artifacts or state.get("local_artifacts", []),
                tool_results=tool_results
            )

            return {
                "phase_step": "await_approval",
                "phase_proposed_calls": tool_calls,
                "ui_response": ui_response,
                "artifacts": artifacts or [],
                "local_artifacts": artifacts or [],
                "local_messages": pending_local_msgs,  # Transfer staging area
            }

    def _dynamical_binding_tools(self, selected_tool_names: List[str]):
        """Bind only pre-selected tools to the base LLM.

        Args:
            selected_tool_names: List of tool names to bind

        Returns:
            llm_with_tools: LLM with selected tools bound

        Note: No LLM calls in this function - only binding setup.
        """
        # Filter tools to only include selected ones
        selected_tools = []

        for tool in self.tools:
            if tool.name in selected_tool_names:
                selected_tools.append(tool)

        # Bind selected tools to LLM with forced tool choice
        if selected_tools:
            # Force tool call to prevent empty responses (especially with Gemini)
            # When only one tool: force that specific tool
            # When multiple tools: force at least one tool call
            if len(selected_tools) == 1:
                tool_choice = selected_tools[0].name
            else:
                tool_choice = "any"

            llm_with_tools = self.llm.bind_tools(selected_tools, tool_choice=tool_choice)
        else:
            llm_with_tools = self.llm

        return llm_with_tools

    def _invoke_tool_llm_with_coverage(self, messages, llm_with_tools, required_tool_names):
        """Invoke tool LLM with coverage validation wrapper.

        Args:
            messages: Conversation history
            llm_with_tools: LLM with tools already bound
            required_tool_names: List of tool names that MUST be called (required parameter)

        Returns:
            Tuple[bool, Union[AIMessage, str]]:
                - (True, AIMessage): Success - LLM called all required tools
                - (False, str): Failure - Error message explaining coverage mismatch

        Retry Logic:
        - Validate coverage against required_tool_names
        - If missing/extra tools: retry up to MAX_TOOL_PROMPT_RETRIES (from config)
        - Add minimal feedback: "Missing: [names]. Extra: [names]."
        - On final failure: return (False, error_msg) instead of invalid result
        """
        MAX_TOOL_PROMPT_RETRIES = self._get_config("request", "max_tool_prompt_retries")

        # Temporarily swap llm_with_tools for this call
        original_llm = self._llm_with_tools
        self._llm_with_tools = llm_with_tools

        try:
            attempt = 0
            conversation = list(messages)

            # Generate dynamic tool execution prompt based on required_tool_names
            tool_count = len(required_tool_names)
            tool_list_numbered = "\n".join([
                f"{i+1}. `{name}`" for i, name in enumerate(required_tool_names)
            ])

            # Read prompt from config and format with dynamic values
            prompt_template = self._get_config("system_prompts", "tool_execution_prompt")
            tool_execution_prompt = prompt_template.format(
                tool_count=tool_count,
                tool_list_numbered=tool_list_numbered
            )

            conversation.append(SystemMessage(content=tool_execution_prompt))

            while attempt <= MAX_TOOL_PROMPT_RETRIES:
                # Call existing _invoke_tool_llm (which has logging)
                result = self._invoke_tool_llm(conversation)

                # Validate coverage - must match both tool names AND counts
                called_counts = Counter([tc.get("name") for tc in (result.tool_calls or [])])
                required_counts = Counter(required_tool_names)

                if called_counts == required_counts:
                    return (True, result)  # Perfect match

                # Coverage mismatch - add feedback and retry
                attempt += 1
                if attempt > MAX_TOOL_PROMPT_RETRIES:
                    # Retries exhausted - return failure with error message
                    called_names = [tc.get("name") for tc in (result.tool_calls or [])]
                    error_msg = f"LLM failed to call required tools after {MAX_TOOL_PROMPT_RETRIES} retries. Expected: {required_tool_names}, Called: {called_names}"
                    return (False, error_msg)

                # Simple feedback: show expected vs actual
                called_names = [tc.get("name") for tc in (result.tool_calls or [])]
                feedback = f"Tool call mismatch. Expected: {required_tool_names}. Called: {called_names}. Call each required tool the exact number of times specified."
                conversation.append(HumanMessage(content=feedback))
        finally:
            # Restore original
            self._llm_with_tools = original_llm

    def _execute_tools(self, state: AgentState, pending_local_msgs: List) -> dict:
        """Execute approved tools with two-stage flow and retry logic.

        Args:
            state: Current agent state
            pending_local_msgs: Local staging area for messages (mutable list)

        New Flow:
        1. Extract proposals from phase_proposed_calls
        2. For MAX_ITERATIONS (from config):
            a. _dynamical_binding_tools() - bind selected tools
            b. Build conversation with accumulated messages
            c. _invoke_tool_llm_with_coverage() - infer parameters with validation
            d. Execute via ToolNode
            e. Evaluate results, retry failures
        3. Return appropriate branch based on outcome
        """
        MAX_ITERATIONS = self._get_config("request", "max_iterations")

        # Extract proposals from state
        proposals = state.get("phase_proposed_calls", [])
        assert proposals

        # Build base conversation ONCE (without pending_local_msgs - we'll add it in loop)
        base_conversation = self._build_conversation_with_context(
            state, None
        )

        # Extract bound evidence query_ids and add context
        from mcp_tools.store import EvidenceStore
        store = EvidenceStore()

        bound_query_ids = []
        for p in proposals:
            bound_query_ids.extend(p.get("evidence_ids", []))

        # Add evidence context to base conversation if query_ids are bound
        if bound_query_ids:
            evidence_context = self._format_evidence_for_execution(store, bound_query_ids)
            if evidence_context:
                base_conversation.append(SystemMessage(content=evidence_context))

        # Track state
        artifacts_to_add = []
        current_batch_names = [p.get("name") for p in proposals]

        for iteration in range(MAX_ITERATIONS):
            # Stage 1: Bind only selected tools
            llm_with_tools = self._dynamical_binding_tools(current_batch_names)

            # Stage 2: Build current conversation (base + accumulated messages)
            conversation = base_conversation + list(pending_local_msgs)

            # Stage 3: Infer parameters with coverage validation
            success, result_or_error = self._invoke_tool_llm_with_coverage(
                conversation,
                llm_with_tools,
                required_tool_names=current_batch_names
            )

            # Handle coverage validation failure
            if not success:
                # Clear phase_proposed_calls to allow LLM re-selection on next iteration
                return {
                    "phase_step": "await_approval",
                    "phase_proposed_calls": None,
                    "ui_response": f"Tool execution failed:\n{result_or_error}\n\nPlease provide guidance.",
                    "artifacts": artifacts_to_add,
                    "local_artifacts": artifacts_to_add,
                    "local_messages": pending_local_msgs,
                }

            # Success - add tool call response to messages
            tool_call_response = result_or_error
            pending_local_msgs.append(tool_call_response)

            # Stage 4: Execute tools via ToolNode
            tool_result = self.tool_node.invoke({"messages": [tool_call_response]})
            tool_messages = tool_result.get("messages", [])
            pending_local_msgs.extend(tool_messages)

            # Stage 5: Evaluate results and track by index
            has_failures = False
            successful_indices = []

            for i, msg in enumerate(tool_messages):
                if self._is_result_ok(msg):
                    artifacts = self._extract_artifacts_from_messages([msg])
                    artifacts_to_add.extend(artifacts)
                    # Track successful tool call index (position in tool_messages)
                    successful_indices.append(i)
                else:
                    has_failures = True

            if not has_failures:
                # All tools succeeded - extract successful results for display
                successful_results = [tool_messages[i] for i in successful_indices]

                # Propose next batch or finalize (handles both branches)
                return self._propose_tool_evidence(
                    state,
                    pending_local_msgs,
                    artifacts=artifacts_to_add,
                    tool_results=successful_results
                )

            # Failures detected - call reflection LLM before retry
            # Build reflection conversation with temporary prompt
            reflection_prompt = self._get_config("system_prompts", "tool_reflection_prompt")
            reflection_conversation = base_conversation + list(pending_local_msgs) + [
                SystemMessage(content=reflection_prompt)
            ]

            # Invoke reflection LLM
            reflection_result = self._invoke_structured_llm(
                ReflectionResult,
                reflection_conversation,
                context_info="(reflection)"
            )

            # Add reflection to pending messages for next iteration
            reflection_msg = AIMessage(
                content=f"Reflection on failure: {reflection_result.failure_analysis}. "
                        f"Correction directive: {reflection_result.correction_directive}"
            )
            pending_local_msgs.append(reflection_msg)

            logger.info(
                f"[{self.phase_name.upper()}] Reflection: {reflection_result.failure_analysis}"
            )

            # Failures - remove successful tools by index and retry
            # Since tool_messages order matches tool_call_response.tool_calls order,
            # we can filter by index to preserve correct retry list
            remaining_names = [
                current_batch_names[i]
                for i in range(len(current_batch_names))
                if i not in successful_indices
            ]

            # Assert that if has_failures=True, we must have remaining tools to retry
            assert remaining_names, "Logic error: has_failures=True but all tools succeeded"

            current_batch_names = remaining_names
            # Continue loop to retry failed tools

        # Exhausted retries - clear phase_proposed_calls to allow LLM re-selection
        return {
            "phase_step": "await_approval",
            "phase_proposed_calls": None,
            "ui_response": "Tool execution failed after maximum retries. Please provide guidance.",
            "artifacts": artifacts_to_add,
            "local_artifacts": artifacts_to_add,
            "local_messages": pending_local_msgs,
        }


class GateNode(BaseNode):
    """Universal gate node for all phases with summary generation capability."""

    PHASE_TRANSITIONS = {
        "PLAN": "PREPARE",
        "PREPARE": "PLAN"
    }

    def __init__(self, llm=None, config: Optional[Dict[str, Any]] = None, workspace_name: str = "default"):
        """Initialize gate node with LLM for summary generation."""
        super().__init__("gate", llm, config, workspace_name)
        # Note: phase_name="gate" won't match any tools, so no tools loaded

    def _format_user_action_message(self, action: str, interrupt_type: str, feedback: str = "") -> str:
        """Format explicit user action message for conversation history.

        Args:
            action: User action (proceed, refine, quit)
            interrupt_type: Type of interrupt (tool_approval, finalize)
            feedback: Optional user feedback text

        Returns:
            Formatted message string describing the user's action
        """
        # Map (action, interrupt_type) to message templates
        messages = {
            ("proceed", "tool_approval"): "User proceeded (skipped additional interaction).",
            ("refine", "tool_approval"): "User provided feedback",
            ("quit", "tool_approval"): "User quit.",
            ("proceed", "finalize"): "User approved phase transition.",
            ("refine", "finalize"): "User requested refinement",
            ("quit", "finalize"): "User quit from phase transition.",
        }
        return messages.get((action, interrupt_type), f"User action: {action} ({interrupt_type})")

    def _get_cleared_fields(self):
        """Return dict of commonly cleared fields."""
        return {
            "phase_step": None,
            "phase_proposed_calls": None,
            "user_input": None
        }
    
    def execute(self, state: AgentState) -> dict:
        """Handle interrupt and routing - unified for all phases."""
        current_phase = state.get("phase", "PLAN")
        phase_step = state.get("phase_step")

        # Check for interrupt - 2 types: tool_approval (mid-phase) vs finalize (phase transition)
        if phase_step in ["await_approval", "await_evidence_review"]:
            # Mid-phase interrupts (clarification, tool approval, evidence review)
            interrupt_type = "tool_approval"
            next_phase = current_phase  # Stay in current phase
        elif phase_step == "finalize":
            # Phase transition interrupt
            interrupt_type = "finalize"
            next_phase = self.PHASE_TRANSITIONS.get(current_phase, "END")
        else:
            # Everything else (None, etc.) - loop back to compute
            return {"phase": current_phase}
        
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
            # Mid-phase interrupts (clarification, tool approval, evidence review)
            return {
                "enter": "Proceed",
                "text": "Provide feedback",
                "q": "Quit"
            }
        else:  # finalize
            # Phase transition
            return {
                "enter": f"Proceed to {next_phase}",
                "text": "Provide feedback",
                "q": "Quit"
            }
    
    def _route(
        self,
        user_response: dict,
        state: AgentState,
        interrupt_type: str,
        current_phase: str,
        next_phase: str
    ) -> dict:
        """Route user action for a known interrupt type.

        Valid entry pairs (enforced; otherwise raises):
          - tool_approval : phase_step in ['await_approval', 'await_evidence_review']
          - finalize : phase_step == 'finalize'
        """
        action = user_response.get("action")
        phase_step = state.get("phase_step")
        has_tools = bool(state.get("phase_proposed_calls"))

        def _fail(msg: str) -> None:
            raise RuntimeError(f"[GateNode] {msg}")

        # ===== Tool Approval (mid-phase interrupts) =====
        if interrupt_type == "tool_approval":
            # Validate state - must be one of the approval phase_steps
            if phase_step not in ["await_approval", "await_evidence_review"]:
                _fail(f"Tool approval interrupt requires phase_step in ['await_approval', 'await_evidence_review'], got {phase_step!r}")

            # Validate action
            if action not in {"proceed", "refine", "quit"}:
                _fail(f"Unsupported action for approval: {action!r}")

            if action == "proceed":
                # User proceeds (skips clarification, approves tools, or accepts evidence)
                user_action_msg = self._format_user_action_message(action, interrupt_type)
                return {
                    "phase": current_phase,
                    "phase_step": None,
                    "local_messages": [SystemMessage(content=user_action_msg)]
                }

            if action == "refine":
                # User provides feedback - clear proposals if they exist
                feedback = user_response.get("feedback", "")
                user_action_msg = self._format_user_action_message(action, interrupt_type, feedback)
                update = {
                    "phase": current_phase,
                    "phase_step": None,
                    "local_messages": [
                        SystemMessage(content=user_action_msg),
                        HumanMessage(content=feedback)
                    ],
                }
                # Clear tool proposals only if they exist (tool_approval case)
                if has_tools:
                    update["phase_proposed_calls"] = None
                return update

            # action == "quit"
            return {"phase": "END"}

        # ===== Phase transition (finalize) =====
        if interrupt_type == "finalize":
            if phase_step != "finalize":
                _fail("Finalize interrupt requires phase_step='finalize'.")
            if action not in {"proceed", "refine", "quit"}:
                _fail(f"Unsupported action for finalize: {action!r}")

            if action == "refine":
                # Stay in current phase; add feedback to re-run compute.
                feedback = user_response.get("feedback", "")
                user_action_msg = self._format_user_action_message(action, interrupt_type, feedback)
                return {
                    "phase": current_phase,
                    "phase_step": None,
                    "local_messages": [
                        SystemMessage(content=user_action_msg),
                        HumanMessage(content=feedback)
                    ],
                }

            if action == "quit":
                return {"phase": "END"}

            # For proceed we may include a summary if configured.
            summary_msg = None
            summary_prompt = self._get_config("summary_prompt")
            if summary_prompt:
                conversation = self._build_conversation_with_context(state)
                from .schemas import PhaseSummary
                conversation.append(SystemMessage(content=summary_prompt))
                summary = self._invoke_structured_llm(PhaseSummary, conversation)

                # Determine target for headline
                target_phase = next_phase
                headline = f"=== HISTORICAL PHASE TRANSITION: {current_phase} → {target_phase} ==="
                summary_msg = f"{headline}\nPhase Summary:\n{summary.model_dump_json(indent=2)}"

                # Append artifacts listing to summary
                artifacts_listing = self._format_phase_finalization(state, phase_name=current_phase)
                summary_msg = f"{summary_msg}\n\n{artifacts_listing}"

            # Create user action message for global_messages (persists across phase transitions)
            user_action_msg = self._format_user_action_message(action, interrupt_type)

            update = self._get_cleared_fields()
            # Always clear local messages and local artifacts when leaving a phase
            update["local_messages"] = [RemoveMessage(id=REMOVE_ALL_MESSAGES)]  # Correct for messages (uses add_messages reducer)
            update["local_artifacts"] = ["__CLEAR__"]  # Use sentinel for artifacts (uses add_unique reducer)

            # Add user action and optional summary to global_messages
            global_msgs = [SystemMessage(content=user_action_msg)]
            if summary_msg:
                global_msgs.append(AIMessage(content=summary_msg))
            update["global_messages"] = global_msgs

            # action == "proceed"
            update["phase"] = next_phase
            return update

        _fail(f"Unknown interrupt_type: {interrupt_type!r}")
    

class PlanNode(BaseNode):
    """PLAN node: generates plan without interrupting."""

    def __init__(self, llm=None, config: Optional[Dict[str, Any]] = None, workspace_name: str = "default"):
        super().__init__("plan", llm, config, workspace_name)

        # Initialize RAG retriever (lazy loading)
        self._rag_retriever = None

    def _get_rag_retriever(self, workspace: str):
        """Lazy initialization of RAG retriever.

        Args:
            workspace: Workspace directory for evidence storage

        Returns:
            RAGRetriever instance
        """
        if self._rag_retriever is None:
            from mcp_tools.rag import RAGRetriever
            rag_config = self._get_config("rag")
            self._rag_retriever = RAGRetriever(rag_config, workspace)

        return self._rag_retriever

    def execute(self, state: AgentState) -> dict:
        """Enhanced plan generation with intelligent routing.

        Flow:
        1. Route user request (generate_plan/ask_user/ask_references) - ALWAYS route first
        2. Handle routing decision:
           - generate_plan: Generate plan directly
           - ask_user: Ask questions, interrupt, then route again when user responds
           - ask_references: RAG retrieval (Step 2+, currently falls back to plan)

        Key insight: After clarification or RAG, we ALWAYS route again (not directly to plan).
        The router re-evaluates context and decides the next step.
        """
        # Local staging area for messages (not a state field)
        pending_local_msgs = []

        # Route the user request (central decision point)
        router_result = self._route_request(state)

        # IMMEDIATELY convert router result to message and add to staging
        router_msg = AIMessage(
            content=f"Router analysis: decision={router_result.decision}, reasons={'; '.join(router_result.reasons)}"
        )
        pending_local_msgs.append(router_msg)

        # Handle routing decision
        if router_result.decision == "ask_user":
            # User input is ambiguous, ask questions
            return self._handle_clarify(state, router_result, pending_local_msgs)

        elif router_result.decision == "ask_references":
            # RAG retrieval with evidence gate (Step 2+)
            return self._handle_query(state, router_result, pending_local_msgs)

        else:  # decision == "generate_plan"
            # Clear input, generate plan directly
            return self._generate_plan_with_context(state, pending_local_msgs)

    def _route_request(self, state: AgentState) -> RouterResult:
        """Route user request using LLM to decide generate_plan/ask_user/ask_references.

        Args:
            state: Current agent state with user input in local_messages

        Returns:
            RouterResult with decision and reasons
        """
        # Get routing prompt from config (required)
        routing_prompt = self._get_config("system_prompts", "plan_routing_prompt")

        # Append reference document information to routing prompt
        reference_docs = self._get_config("rag", "reference_docs")
        routing_prompt = routing_prompt + self._format_reference_docs_info(reference_docs)

        # Build conversation with routing prompt as temp_context
        conversation = self._build_conversation_with_context(
            state,
            temp_context=SystemMessage(content=routing_prompt)
        )

        # Invoke LLM with structured output
        router_result = self._invoke_structured_llm(
            RouterResult,
            conversation,
            context_info="(routing)"
        )

        logger.info(f"[PLAN] Router decision: {router_result.decision} - Reasons: {router_result.reasons}")

        return router_result

    def _handle_clarify(self, state: AgentState, router_result: RouterResult, pending_local_msgs: List) -> dict:
        """Generate clarifying questions and prepare interrupt.

        Args:
            state: Current agent state
            router_result: Router decision (should have decision='ask_user')
            pending_local_msgs: Local staging area for messages (mutable list, already contains router_msg)

        Returns:
            State update dict with:
            - phase_step: "await_approval" (triggers interrupt, no tools = clarification mode)
            - ui_response: Formatted questions for user
            - local_messages: All accumulated messages (router + clarification)
            - phase_proposed_calls: None (distinguishes from tool approval)
        """
        # Get clarification prompt from config and add to pending_local_msgs (will be persisted)
        clarify_prompt = self._get_config("system_prompts", "plan_clarify_prompt")
        pending_local_msgs.append(SystemMessage(content=clarify_prompt))

        # Build conversation with clarify prompt in pending_local_msgs
        # Router msg already in pending_local_msgs, so it's automatically included
        conversation = self._build_conversation_with_context(
            state,
            pending_local_msgs  # Includes router_msg and clarify_prompt
        )

        # Generate questions via LLM
        clarify_result = self._invoke_structured_llm(
            ClarifyResult,
            conversation,
            context_info="(clarify)"
        )

        logger.info(f"[PLAN] Generated {len(clarify_result.questions)} clarifying questions")

        # Format for UI display
        ui_response = self._format_clarify_questions(clarify_result, router_result)

        # Add clarify_result to pending_local_msgs (will be persisted)
        clarification_msg = AIMessage(
            content=f"Clarification result: {len(clarify_result.questions)} questions. Context: {clarify_result.context}. Router reasons: {'; '.join(router_result.reasons)}"
        )
        pending_local_msgs.append(clarification_msg)

        return {
            "phase_step": "await_approval",  # Trigger interrupt
            "phase_proposed_calls": None,  # No tools = clarification mode
            "ui_response": ui_response,
            "local_messages": pending_local_msgs,  # Transfer all (router + clarify_prompt + clarification_result)
        }

    def _format_clarify_questions(self, clarify_result: ClarifyResult, router_result: RouterResult) -> str:
        """Format clarifying questions for user display.

        Args:
            clarify_result: ClarifyResult with questions and context
            router_result: RouterResult with routing reasons

        Returns:
            Markdown-formatted string for CLI display
        """
        lines = []

        # Header explaining why clarification is needed
        lines.append("**Need More Information**")
        lines.append(f"\n{clarify_result.context}\n")

        # Show routing reasons
        if router_result.reasons:
            lines.append("**Routing Analysis:**")
            for reason in router_result.reasons:
                lines.append(f"  - {reason}")
            lines.append("")

        # List questions
        lines.append("**Please Clarify:**")
        for i, question in enumerate(clarify_result.questions, 1):
            lines.append(f"  {i}. {question}")

        lines.append("\n*Provide answers in your next message*")

        return "\n".join(lines)

    def _handle_query(self, state: AgentState, router_result: RouterResult, pending_local_msgs: List) -> dict:
        """Handle RAG retrieval with evidence gate and user interrupt.

        Binary success/failure flow - no automatic retry.
        After evidence gate, ALWAYS interrupt for user review.

        Args:
            state: Current agent state
            router_result: Router decision (should have decision='ask_references')
            pending_local_msgs: Local staging area for messages (mutable list)

        Returns:
            State update dict with interrupt for evidence review
        """
        # Get RAG retriever
        retriever = self._get_rag_retriever(state['workspace'])

        # Use immediate_query from router result
        query = router_result.immediate_query
        if not query:
            raise ValueError("RouterResult with decision='ask_references' must provide immediate_query")

        # Retrieve documents
        logger.info(f"[PLAN] RAG retrieval for query: {query[:100]}...")
        retrieval_result = retriever.retrieve(query, k=None)  # Uses default top_k from config

        if not retrieval_result.ok:
            # Retrieval failed (infrastructure error) - interrupt user with error
            error_msg = f"RAG retrieval infrastructure error: {', '.join(retrieval_result.errors)}"
            logger.error(f"[PLAN] {error_msg}")

            # Add error context to pending messages
            error_context = SystemMessage(
                content=f"RAG Retrieval Error: {error_msg}. No documentation retrieved."
            )
            pending_local_msgs.append(error_context)

            # Prepare user-facing error message
            ui_response = "Retrieval system error. Check configuration and try again."

            # Trigger interrupt for user decision
            return {
                "phase": "PLAN",
                "phase_step": "await_evidence_review",
                "ui_response": ui_response,
                "local_messages": pending_local_msgs,
                # Will interrupt and wait for user decision
            }

        # Build background context for better LLM summarization
        background = self._build_conversation_with_context(state, pending_local_msgs)

        # Evaluate with evidence gate (pass LLM and background for summarization)
        evidence_result = retriever.evidence_gate(
            retrieval_result.data,
            llm=self.llm,
            background_messages=background
        )

        # Add gate result to logging
        logger.info(
            f"[PLAN] Evidence gate: outcome={evidence_result['outcome']}, "
            f"summary={evidence_result['evidence_summary']}"
        )

        # Add immediate and deferred queries to local messages for agent awareness
        if router_result.deferred_queries:
            deferred_list = "\n".join(f"  - {q}" for q in router_result.deferred_queries)
            deferred_info = f"\n\nDeferred Queries (to ask later if needed):\n{deferred_list}"
        else:
            deferred_info = "\n\nDeferred Queries: None"

        query_msg = HumanMessage(content=f"RAG Immediate Query: {query}{deferred_info}")
        pending_local_msgs.append(query_msg)

        # Check if evidence is relevant and add appropriate context
        outcome = evidence_result.get('outcome', 'success')
        collective_summary = evidence_result.get('evidence_summary', '')

        if outcome == 'failure' or not collective_summary:
            # Evidence is irrelevant - add placeholder message with query
            summary_context = SystemMessage(
                content=f"Retrieved documentation for query '{query}' contained no information relevant to your question. Do not query with the same question again."
            )
        else:
            # Evidence is relevant - add collective summary
            summary_context = SystemMessage(
                content=f"Retrieved Documentation Summary:\n{collective_summary}"
            )

        pending_local_msgs.append(summary_context)

        # Extract user-facing response
        ui_response = evidence_result.get('response', 'Retrieved documentation context.')

        # Trigger interrupt for user decision (collective summary already in context)
        # User will see ui_response and decide: proceed/refine/quit
        return {
            "phase": "PLAN",
            "phase_step": "await_evidence_review",
            "ui_response": ui_response,
            "local_messages": pending_local_msgs,
            # Will interrupt and wait for user decision (handled by GateNode)
        }

    def _generate_plan_with_context(self, state: AgentState, pending_local_msgs: List) -> dict:
        """Generate workflow plan from current context.

        This is the existing plan generation logic, renamed and extracted
        to support routing. Called after:
        - Direct routing (decision='plan')
        - Post-clarification (user answered questions)
        - RAG context added (Step 2+)

        Args:
            state: Current agent state with conversation history
            pending_local_msgs: Local staging area for messages (mutable list, already contains router_msg)

        Returns:
            State update dict with plan, artifacts, ui_response
        """
        # Get plan generation prompt from config
        plan_generation_prompt = self._get_config("system_prompts", "plan_generation_prompt")

        # Build conversation using shared helper with plan generation prompt in temp_context
        # Router msg already in pending_local_msgs, so it's automatically included
        conversation = self._build_conversation_with_context(
            state,
            pending_local_msgs,
            temp_context=SystemMessage(content=plan_generation_prompt)
        )

        # Generate plan via LLM (inlined, no wrapper needed)
        plan = self._invoke_structured_llm(
            ComputationalPlan,
            conversation,
            context_info="(phase=PLAN)"
        )

        # Extract plan dict and add metadata
        plan_dict = plan.model_dump()
        plan_dict["workspace"] = state["workspace"]
        plan_dict["timestamp"] = datetime.datetime.now().isoformat()

        # Save plan to file
        plan_path = Path(state["workspace"]) / "plan.json"
        with open(plan_path, 'w') as f:
            json.dump(plan_dict, f, indent=2)

        # Format plan message (used for both UI and conversation history)
        plan_msg = self._format_plan(plan)
        pending_local_msgs.append(AIMessage(content=plan_msg))

        # Return state update with plan data for gate
        return {
            "plan": plan_dict,
            "artifacts": [encode_artifact('plan', str(plan_path))],
            "local_artifacts": [encode_artifact('plan', str(plan_path))],
            "ui_response": plan_msg,  # Same content as local_messages
            "local_messages": pending_local_msgs,  # Transfer all (router + plan)
            "phase_step": "finalize"  # Trigger phase transition
        }

    def _format_plan(self, plan: ComputationalPlan) -> str:
        """Format plan summary for user display."""
        lines = []

        # Show analysis
        lines.append(f"**Analysis:** {plan.analysis}\n")

        # Show immediate task and deferred tasks
        all_task_ids = [plan.immediate_task.id] + [t.id for t in plan.deferred_tasks]
        lines.append(f"**Workflow:** {' → '.join(all_task_ids)}")

        # Show materials
        lines.append(f"**Materials:** {', '.join([m.name for m in plan.materials])}")

        # Show immediate task details
        lines.append(f"\n**Immediate Task:** {plan.immediate_task.id}")
        lines.append(f"  - Software: {plan.immediate_task.software}")
        lines.append(f"  - Type: {plan.immediate_task.task_type}")

        # Show deferred tasks count
        if plan.deferred_tasks:
            lines.append(f"\n**Deferred Tasks:** {len(plan.deferred_tasks)} tasks planned")
            for task in plan.deferred_tasks:
                deps = f" (depends on: {', '.join(task.depends_on)})" if task.depends_on else ""
                lines.append(f"  - {task.id}{deps}")

        return "\n".join(lines)



class PrepareNode(BaseNode):
    """PREPARE node: generates QE inputs and SLURM scripts."""

    def __init__(self, llm=None, config: Optional[Dict[str, Any]] = None, workspace_name: str = "default"):
        super().__init__("prepare", llm, config, workspace_name)


