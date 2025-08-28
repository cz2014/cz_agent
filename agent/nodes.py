"""
LangGraph nodes for each phase of the workflow.
"""
import json
import os
import yaml
import datetime
from typing import Dict, Any, Optional, List
from pathlib import Path
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_openai import ChatOpenAI
from langgraph.types import interrupt, Command

from .state import AgentState
from .formatters import format_plan_summary, format_results
from .tools import get_tools_for_phase
from .schemas import QEPlan, PlanAnalysis

# Import MCP functions directly
from mcp_tools.core import fs_workspace
from mcp_tools.qe import make_input, collect
from mcp_tools.slurm import emit_single



class BaseNode:
    """Base class for workflow nodes."""
    
    def __init__(self, node_name: str = "base", llm_provider: str = "gemini", config_path: Optional[str] = None):
        self.node_name = node_name
        self.llm_provider = llm_provider
        self.config_path = config_path or "profiles/llm_config.yaml"
        
        # Load configuration
        self.config = self._load_config()
        
        # Initialize LLM with node-specific tools
        self.tools = get_tools_for_phase(node_name)
        self.llm = self._init_llm()
        
        if self.tools and self.llm:
            self.llm_with_tools = self.llm.bind_tools(self.tools)
        else:
            self.llm_with_tools = self.llm
    
    def _load_config(self) -> Dict[str, Any]:
        """Load configuration from YAML file."""
        try:
            with open(self.config_path, 'r') as f:
                return yaml.safe_load(f)
        except FileNotFoundError:
            print(f"Warning: Config file {self.config_path} not found, using defaults")
            return {}
        except Exception as e:
            print(f"Warning: Failed to load config: {e}, using defaults")
            return {}
    
    def _get_system_prompt(self) -> str:
        """Get system prompt for this node phase."""
        prompts = self.config.get("system_prompts", {})
        phase_key = f"{self.node_name}_phase"
        return prompts.get(phase_key, f"You are a helpful assistant in the {self.node_name.upper()} phase.")
    
    def _init_llm(self):
        """Initialize LLM based on provider."""
        try:
            # Get provider configuration
            providers_config = self.config.get("providers", {})
            provider_config = providers_config.get(self.llm_provider, {})
            
            # Expand environment variables in API key
            api_key = provider_config.get("api_key", "")
            if api_key.startswith("${") and api_key.endswith("}"):
                env_var = api_key[2:-1]  # Remove ${ and }
                api_key = os.getenv(env_var)
            
            if self.llm_provider == "gemini":
                # Set environment variable for ChatGoogleGenerativeAI
                if api_key:
                    os.environ["GOOGLE_API_KEY"] = api_key
                return ChatGoogleGenerativeAI(
                    model=provider_config.get("model", "gemini-1.5-flash"),
                    temperature=provider_config.get("temperature", 0.7)
                )
            elif self.llm_provider == "deepseek":
                # Set environment variable for ChatOpenAI to use
                if api_key:
                    os.environ["OPENAI_API_KEY"] = api_key
                return ChatOpenAI(
                    base_url=provider_config.get("base_url", "https://api.deepseek.com/v1"),
                    model=provider_config.get("model", "deepseek-chat"),
                    temperature=provider_config.get("temperature", 0.7)
                )
            elif self.llm_provider == "local":
                # Ollama doesn't require real API key, set dummy env var
                os.environ["OPENAI_API_KEY"] = "not-needed"
                return ChatOpenAI(
                    base_url=provider_config.get("base_url", "http://localhost:11434/v1"),
                    model=provider_config.get("model", "llama3.1:8b"),
                    temperature=provider_config.get("temperature", 0.7)
                )
            else:
                # Fallback to basic Gemini with environment variable
                fallback_api_key = os.getenv("GOOGLE_API_KEY")
                if fallback_api_key:
                    os.environ["GOOGLE_API_KEY"] = fallback_api_key
                return ChatGoogleGenerativeAI(
                    model="gemini-1.5-flash",
                    temperature=0.7
                )
        except Exception as e:
            # If LLM initialization fails, create a dummy that will use the dispatcher
            print(f"Warning: LLM initialization failed: {e}")
            return None
    
    def execute(self, state: AgentState) -> dict:
        """Execute the node logic. Returns partial state updates."""
        raise NotImplementedError
    
    def _build_response_update(self, response: str) -> dict:
        """Build state update for AI response."""
        return {
            "messages": [AIMessage(content=response)],
            "last_response": response
        }
    
    def _build_error_update(self, error: str, response: str) -> dict:
        """Build state update for error handling."""
        return {
            "errors": [error],
            "messages": [AIMessage(content=response)],
            "last_response": response
        }


class PlanNode(BaseNode):
    """PLAN phase: intake, plan proposal, and approval."""
    
    def __init__(self, llm_provider: str = "gemini", config_path: Optional[str] = None):
        super().__init__("plan", llm_provider, config_path)
    
    def execute(self, state: AgentState) -> dict:
        """Execute planning phase with interrupt-based approval."""
        try:
            # Setup workspace if needed
            workspace_result = fs_workspace(state["workspace"])
            if not workspace_result.ok:
                error_msg = f"Workspace setup failed: {workspace_result.errors}"
                return {"phase": "PLAN", **self._build_error_update(error_msg, "Failed to setup workspace. Please check the path and permissions.")}
            
            # Get conversation messages for refinement loop
            messages = list(state.get("messages", []))
            user_input = state.get("user_input", "")
            
            # Add initial user input to messages if new request
            if user_input and not state.get("plan"):
                messages.append(HumanMessage(content=user_input))
            
            # Refinement loop with interrupt
            while True:
                # Generate or refine plan
                plan, tool_proposals = self._generate_or_refine_plan(state, messages)
                
                # Save plan to file
                plan_path = Path(state["workspace"]) / "manifests" / "plan.json"
                plan_path.parent.mkdir(parents=True, exist_ok=True)
                with open(plan_path, 'w') as f:
                    json.dump(plan, f, indent=2)
                
                # Interrupt for user review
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
            
            # Plan approved - signal transition to PREPARE
            return {
                "phase": "PREPARE",
                "plan": plan,
                "messages": messages,
                "tool_proposals": tool_proposals,
                "artifacts": [str(plan_path)],
                **self._build_response_update("Plan approved! Generating inputs and SLURM script...")
            }
            
        except Exception as e:
            error_msg = f"Planning error: {str(e)}"
            return {"phase": "PLAN", **self._build_error_update(error_msg, f"Planning failed: {str(e)}")}
    
    def _generate_or_refine_plan(self, state: AgentState, messages: List) -> tuple[dict, list]:
        """Generate initial plan or refine existing plan based on messages."""
        try:
            if self.llm is None:
                # Fallback plan if LLM is not available
                plan = {
                    "task": "scf",
                    "structure": "unknown_structure",
                    "parameters": {"ecutwfc": 60.0, "k_grid": [12, 12, 1], "xc_functional": "pbe"},
                    "resources": {"nodes": 1, "ntasks_per_node": 48, "time": "02:00:00"},
                    "workspace": state["workspace"],
                    "timestamp": datetime.datetime.now().isoformat()
                }
                tool_proposals = [
                    {"name": "make_input", "args": {"task": "scf", "structure": "unknown_structure"}},
                    {"name": "emit_single", "args": {"save_path": f"{state['workspace']}/scripts/run.sbatch"}}
                ]
                return plan, tool_proposals
            
            # Use structured LLM output for plan extraction
            structured_llm = self.llm.with_structured_output(PlanAnalysis)
            
            # Build system prompt
            system_prompt = self._get_system_prompt()
            conversation = [SystemMessage(content=system_prompt)] + messages
            
            # Get LLM response
            result = structured_llm.invoke(conversation)
            plan_analysis = result if isinstance(result, PlanAnalysis) else PlanAnalysis.model_validate(result)
            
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
            print(f"Warning: LLM plan generation failed: {e}, using fallback")
            # Return fallback plan
            plan = {
                "task": "scf",
                "structure": "unknown_structure", 
                "parameters": {"ecutwfc": 60.0, "k_grid": [12, 12, 1], "xc_functional": "pbe"},
                "resources": {"nodes": 1, "ntasks_per_node": 48, "time": "02:00:00"},
                "workspace": state["workspace"],
                "timestamp": datetime.datetime.now().isoformat()
            }
            tool_proposals = [
                {"name": "make_input", "args": {"task": "scf", "structure": "unknown_structure"}},
                {"name": "emit_single", "args": {"save_path": f"{state['workspace']}/scripts/run.sbatch"}}
            ]
            return plan, tool_proposals
    
    
    
    
    
    

class PrepareNode(BaseNode):
    """PREPARE phase: generate inputs and SLURM script."""
    
    def __init__(self, llm_provider: str = "gemini", config_path: Optional[str] = None):
        super().__init__("prepare", llm_provider, config_path)
        
        # Initialize ToolNode for robust tool execution
        try:
            from langgraph.prebuilt import ToolNode
            prepare_tools = get_tools_for_phase("PREPARE")
            self.tool_node = ToolNode(prepare_tools) if prepare_tools else None
        except ImportError:
            print("Warning: langgraph.prebuilt not available, falling back to dispatcher")
            self.tool_node = None
    
    def execute(self, state: AgentState) -> dict:
        """Execute preparation phase using LLM-driven tool calls."""
        # Base update with phase
        updates = {"phase": "PREPARE"}
        
        try:
            # Check if we have an approved plan
            plan = state.get("plan")
            if not plan:
                return {**updates, **self._build_response_update("No approved plan found. Please go back to planning phase.")}
            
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
            
        except Exception as e:
            error_msg = f"Preparation error: {str(e)}"
            return {**updates, **self._build_error_update(error_msg, f"Preparation failed: {str(e)}")}
    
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
            max_iterations = 5  # Prevent infinite loops
            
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
            return {
                "phase": "POSTRUN",
                "messages": conversation[2:],  # Skip system/plan msgs, return conversation
                "artifacts": list(set(all_artifacts)),  # Remove duplicates
                **self._build_response_update("Ready to analyze results!")
            }
            
        except Exception as e:
            error_msg = f"Tool loop execution failed: {str(e)}"
            return {**updates, **self._build_error_update(error_msg, f"Tool loop failed: {str(e)}")}
    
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
            return {
                "phase": "POSTRUN",
                "artifacts": artifacts,
                **self._build_response_update("Ready to analyze results!")
            }
            
        except Exception as e:
            error_msg = f"Fallback execution failed: {str(e)}"
            return {**updates, **self._build_error_update(error_msg, f"Direct execution failed: {str(e)}")}
    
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
                **self._build_response_update(response)
            }
            
        except Exception as e:
            error_msg = f"Dispatcher execution failed: {str(e)}"
            return self._build_error_update(error_msg, f"Tool execution failed: {str(e)}")
    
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
        # Load HPC profile from config file
        profile = self._load_hpc_profile()
        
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
    
    def _load_hpc_profile(self) -> Dict[str, Any]:
        """Load HPC profile from YAML configuration file."""
        try:
            import yaml
            profile_path = "profiles/default.yaml"
            with open(profile_path, 'r') as f:
                config = yaml.safe_load(f)
            
            # Extract and flatten profile from YAML structure
            profile = {
                "job_name": config.get("slurm", {}).get("job_name", "qe_calculation"),
                "partition": config.get("slurm", {}).get("partition", "normal"),
                "time": config.get("slurm", {}).get("time", "02:00:00"),
                "nodes": config.get("slurm", {}).get("nodes", 1),
                "ntasks_per_node": config.get("slurm", {}).get("ntasks_per_node", 48),
                "modules": config.get("environment", {}).get("modules", ["quantum-espresso/7.0"]),
                "qe_executable": config.get("quantum_espresso", {}).get("executable", "pw.x"),
                "launcher": config.get("quantum_espresso", {}).get("launcher", "mpirun")
            }
            return profile
            
        except Exception as e:
            print(f"Warning: Could not load HPC profile from {profile_path}: {e}")
            # Fallback to hardcoded defaults
            return {
                "job_name": "qe_calculation",
                "partition": "normal", 
                "time": "02:00:00",
                "nodes": 1,
                "ntasks_per_node": 48,
                "modules": ["quantum-espresso/7.0"],
                "qe_executable": "pw.x",
                "launcher": "mpirun"
            }
    


class PostrunNode(BaseNode):
    """POSTRUN phase: parse outputs and analyze results."""
    
    def __init__(self, llm_provider: str = "gemini", config_path: Optional[str] = None):
        super().__init__("postrun", llm_provider, config_path)
        
        # Initialize ToolNode for robust tool execution
        try:
            from langgraph.prebuilt import ToolNode
            postrun_tools = get_tools_for_phase("POSTRUN")
            self.tool_node = ToolNode(postrun_tools) if postrun_tools else None
        except ImportError:
            print("Warning: langgraph.prebuilt not available, falling back to dispatcher")
            self.tool_node = None
    
    def execute(self, state: AgentState) -> dict:
        """Execute postrun analysis phase using LLM-driven tool calls."""
        # Base update with phase
        updates = {"phase": "POSTRUN"}
        
        try:
            # Check for output files
            outputs_dir = Path(state["workspace"]) / "outputs"
            if not outputs_dir.exists():
                return {**updates, **self._build_response_update("No outputs directory found. Please run calculations first.")}
            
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
                
        except Exception as e:
            error_msg = f"Postrun error: {str(e)}"
            return {**updates, **self._build_error_update(error_msg, f"Analysis failed: {str(e)}")}
    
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
            max_iterations = 5  # Prevent infinite loops
            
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
            
            # Build final response
            return {
                **updates,
                "messages": conversation[2:],  # Skip system/analysis msgs, return conversation
                "artifacts": list(set(all_artifacts)),  # Remove duplicates
                **self._build_response_update("Analysis complete!")
            }
            
        except Exception as e:
            error_msg = f"Tool loop execution failed: {str(e)}"
            return {**updates, **self._build_error_update(error_msg, f"Tool loop failed: {str(e)}")}
    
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
            
            return {**updates, **self._build_response_update(response)}
            
        except Exception as e:
            error_msg = f"Fallback analysis failed: {str(e)}"
            return {**updates, **self._build_error_update(error_msg, f"Fallback failed: {str(e)}")}



class ArchiveNode(BaseNode):
    """ARCHIVE phase: cleanup and finalization."""
    
    def __init__(self, llm_provider: str = "gemini", config_path: Optional[str] = None):
        super().__init__("archive", llm_provider, config_path)
        
        # Initialize ToolNode for robust tool execution
        try:
            from langgraph.prebuilt import ToolNode
            archive_tools = get_tools_for_phase("ARCHIVE")
            self.tool_node = ToolNode(archive_tools) if archive_tools else None
        except ImportError:
            print("Warning: langgraph.prebuilt not available, falling back to dispatcher")
            self.tool_node = None
    
    def execute(self, state: AgentState) -> dict:
        """Execute archive/cleanup phase using LLM-driven report generation."""
        # Base update with phase
        updates = {"phase": "ARCHIVE"}
        
        try:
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
                
        except Exception as e:
            error_msg = f"Archive error: {str(e)}"
            return {**updates, **self._build_error_update(error_msg, f"Archive failed: {str(e)}")}
    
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
            max_iterations = 3  # Archive is simpler, fewer iterations needed
            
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
            
            # Build final response
            return {
                **updates,
                "messages": conversation[2:],  # Skip system/report msgs, return conversation
                "artifacts": list(set(all_artifacts)),  # Remove duplicates
                **self._build_response_update("Session archived with comprehensive report!")
            }
            
        except Exception as e:
            error_msg = f"Tool loop execution failed: {str(e)}"
            return {**updates, **self._build_error_update(error_msg, f"Tool loop failed: {str(e)}")}
    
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
            
            return {**updates, **self._build_response_update(response)}
            
        except Exception as e:
            error_msg = f"Fallback summary failed: {str(e)}"
            return {**updates, **self._build_error_update(error_msg, f"Fallback failed: {str(e)}")}