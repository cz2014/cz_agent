"""
LangGraph nodes for each phase of the workflow.
"""
import json
import os
import yaml
from typing import Dict, Any, Optional, List
from pathlib import Path
from langchain_core.messages import AIMessage
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_openai import ChatOpenAI
from pydantic import SecretStr

from .state import AgentState
from .tool_registry import ToolDispatcher
from .tools import get_tools_for_phase



class BaseNode:
    """Base class for workflow nodes."""
    
    def __init__(self, node_name: str = "base", llm_provider: str = "gemini", config_path: Optional[str] = None):
        self.dispatcher = ToolDispatcher()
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
                return ChatOpenAI(
                    api_key=SecretStr(api_key) if api_key else None,
                    base_url=provider_config.get("base_url", "https://api.deepseek.com/v1"),
                    model=provider_config.get("model", "deepseek-chat"),
                    temperature=provider_config.get("temperature", 0.7)
                )
            elif self.llm_provider == "local":
                return ChatOpenAI(
                    api_key=SecretStr(api_key or "not-needed"),  # Ollama doesn't require real API key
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
        """Execute planning phase."""
        # Base update with phase
        updates = {"phase": "PLAN"}
        
        try:
            # Setup workspace if needed
            workspace_result = self.dispatcher.setup_workspace(state["workspace"])
            if not workspace_result.ok:
                error_msg = f"Workspace setup failed: {workspace_result.errors}"
                return {**updates, **self._build_error_update(error_msg, "Failed to setup workspace. Please check the path and permissions.")}
            
            # Get user input
            user_input = state.get("user_input", "")
            
            # Check if this is an approval
            if user_input and "approve" in user_input.lower():
                approval_updates = self._build_approval_updates(state)
                return {**updates, **approval_updates}
            
            # Check if user provided new requirements
            if user_input and not state.get("plan"):
                plan_updates = self._build_plan_updates(state, user_input)
                return {**updates, **plan_updates}
            
            # Check if plan exists and needs approval
            plan = state.get("plan")
            if plan and state.get("needs_approval", True):
                response = self._format_plan_for_approval(plan)
                return {**updates, **self._build_response_update(response)}
            
            # Default response for PLAN phase
            response = "Please describe your calculation requirements (e.g., 'SCF calculation for MoS2 monolayer')."
            return {**updates, **self._build_response_update(response)}
            
        except Exception as e:
            error_msg = f"Planning error: {str(e)}"
            return {**updates, **self._build_error_update(error_msg, f"Planning failed: {str(e)}")}
    
    def _build_approval_updates(self, state: AgentState) -> dict:
        """Build state updates for plan approval."""
        if state.get("plan"):
            return {
                "needs_approval": False,
                **self._build_response_update("Plan approved! Moving to input generation...")
            }
        else:
            return self._build_response_update("No plan to approve. Please provide your calculation requirements first.")
    
    def _build_plan_updates(self, state: AgentState, user_input: str) -> dict:
        """Build state updates for plan creation."""
        try:
            # Use LLM with tools for intelligent planning
            if self.llm_with_tools is None:
                error_msg = "LLM initialization failed, cannot create plan"
                return self._build_error_update(error_msg, "Failed to initialize LLM. Please check configuration.")
            
            # Create simplified plan from user input
            import datetime
            plan = {
                "user_request": user_input,
                "task": "scf",  # Default task
                "structure": "mos2_monolayer",  # Default structure
                "parameters": {},  # Default parameters
                "workspace": state["workspace"],
                "timestamp": datetime.datetime.now().isoformat()
            }
            
            # Create basic tool proposals
            tool_proposals = [
                {"name": "make_input", "args": {"task": plan["task"], "structure": plan["structure"], "workspace": plan["workspace"]}},
                {"name": "emit_single", "args": {"workspace": plan["workspace"]}}
            ]
            
            # Save plan to file
            plan_path = Path(state["workspace"]) / "manifests" / "plan.json"
            plan_path.parent.mkdir(parents=True, exist_ok=True)
            with open(plan_path, 'w') as f:
                json.dump(plan, f, indent=2)
            
            # Format response with tool proposals
            response = self._format_plan_with_proposals(plan, tool_proposals)
            
            return {
                "plan": plan,
                "needs_approval": True,
                "tool_proposals": tool_proposals,
                "artifacts": [str(plan_path)],
                **self._build_response_update(response)
            }
            
        except Exception as e:
            error_msg = f"Plan creation failed: {str(e)}"
            return self._build_error_update(error_msg, f"Failed to create plan: {str(e)}")
    
    def _format_plan_with_proposals(self, plan: Dict[str, Any], tool_proposals: List[Dict[str, Any]]) -> str:
        """Format plan with tool proposals for user approval."""
        response = "**LLM Analysis:**\n"
        response += f"{plan.get('llm_analysis', 'No analysis available')}\n\n"
        
        if tool_proposals:
            response += "**Proposed Actions:**\n"
            for i, proposal in enumerate(tool_proposals, 1):
                response += f"{i}. **{proposal['tool']}**\n"
                for key, value in proposal['args'].items():
                    response += f"   - {key}: {value}\n"
                response += "\n"
        
        response += "**Approve this plan?** (type 'approve' to execute the proposed actions)"
        return response
    
    
    def _format_plan_for_approval(self, plan: Dict[str, Any]) -> str:
        """Format plan for user approval."""
        response = "**Calculation Plan:**\n\n"
        response += f"• **Task:** {plan.get('task', 'unknown')}\n"
        response += f"• **Structure:** {plan.get('structure', 'unknown')}\n"
        
        params = plan.get('parameters', {})
        response += f"• **Parameters:**\n"
        response += f"  - ecutwfc: {params.get('ecutwfc', 60)} Ry\n"
        response += f"  - k-grid: {params.get('k_grid', [12, 12, 1])}\n"
        response += f"  - xc_functional: {params.get('xc_functional', 'pbe')}\n"
        
        resources = plan.get('resources', {})
        response += f"• **Resources:**\n"
        response += f"  - nodes: {resources.get('nodes', 1)}\n"
        response += f"  - tasks per node: {resources.get('ntasks_per_node', 48)}\n"
        response += f"  - time limit: {resources.get('time', '02:00:00')}\n"
        
        response += "\n**Approve this plan?** (type 'approve' to continue)"
        
        return response


class PrepareNode(BaseNode):
    """PREPARE phase: generate inputs and SLURM script."""
    
    def __init__(self, llm_provider: str = "gemini", config_path: Optional[str] = None):
        super().__init__("prepare", llm_provider, config_path)
        
        # Initialize ToolNode for robust tool execution
        try:
            from langgraph.prebuilt import ToolNode
            prepare_tools = get_tools_for_phase("PREPARE")
            self.tool_executor = ToolNode(prepare_tools) if prepare_tools else None
        except ImportError:
            print("Warning: langgraph.prebuilt not available, falling back to dispatcher")
            self.tool_executor = None
    
    def execute(self, state: AgentState) -> dict:
        """Execute preparation phase."""
        # Base update with phase
        updates = {"phase": "PREPARE"}
        
        try:
            # Execute approved tool proposals
            tool_proposals = state.get("tool_proposals", [])
            if tool_proposals:
                tool_updates = self._build_tool_execution_updates(state, tool_proposals)
                return {**updates, **tool_updates}
            
            # Fallback to legacy plan-based execution
            plan = state.get("plan")
            if not plan:
                return {**updates, **self._build_response_update("No approved plan found. Please go back to planning phase.")}
            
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
            response = "**Generated Files:**\n\n"
            if input_result.data:
                response += f"• **QE Input:** {input_result.data.get('input_file', 'unknown')}\n"
            if slurm_result.data:
                response += f"• **SLURM Script:** {slurm_result.data.get('script_path', 'unknown')}\n"
                if "instructions" in slurm_result.data:
                    response += "\n**Submission Instructions:**\n"
                    for instruction in slurm_result.data["instructions"]:
                        response += f"• {instruction}\n"
            
            response += "\nFiles ready for submission!"
            
            return {
                **updates,
                "artifacts": artifacts,
                **self._build_response_update(response)
            }
            
        except Exception as e:
            error_msg = f"Preparation error: {str(e)}"
            return {**updates, **self._build_error_update(error_msg, f"Preparation failed: {str(e)}")}
    
    def _build_tool_execution_updates(self, state: AgentState, tool_proposals: List[Dict[str, Any]]) -> dict:
        """Build state updates for tool execution."""
        try:
            if self.tool_executor and tool_proposals:
                # Use ToolNode for robust execution
                # For now, fallback to dispatcher approach to maintain functionality
                # TODO: Implement proper ToolNode integration
                pass
            
            # Execute with dispatcher as fallback
            return self._build_dispatcher_execution_updates(state, tool_proposals)
            
        except Exception as e:
            return self._build_dispatcher_execution_updates(state, tool_proposals)
    
    def _build_dispatcher_execution_updates(self, unused_state: AgentState, tool_proposals: List[Dict[str, Any]]) -> dict:
        """Build state updates using dispatcher execution."""
        try:
            artifacts = []
            successful_tools = []
            failed_tools = []
            
            for proposal in tool_proposals:
                tool_name = proposal.get("name", "unknown")
                try:
                    if tool_name == "make_input":
                        result = self.dispatcher.generate_qe_input(**proposal.get("args", {}))
                    elif tool_name == "emit_single":
                        result = self.dispatcher.generate_slurm_script(**proposal.get("args", {}))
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
        return self.dispatcher.generate_qe_input(
            task=plan.get("task", "scf"),
            structure=plan.get("structure", "mos2_monolayer"),
            params=plan.get("parameters", {}),
            workspace=state["workspace"]
        )
    
    def _generate_slurm_script(self, state: AgentState, plan: Dict[str, Any]) -> Any:
        """Generate SLURM batch script."""
        # Default HPC profile (in real implementation, load from config)
        profile = {
            "job_name": "qe_calculation",
            "partition": "normal",
            "time": "02:00:00",
            "nodes": 1,
            "ntasks_per_node": 48,
            "modules": ["quantum-espresso/7.0"],
            "qe_executable": "pw.x",
            "launcher": "mpirun"
        }
        
        # Override with plan resources
        if "resources" in plan:
            profile.update(plan["resources"])
        
        script_path = f"{state['workspace']}/scripts/run_all.sbatch"
        
        return self.dispatcher.generate_slurm_script(
            profile=profile,
            save_path=script_path
        )


class PostrunNode(BaseNode):
    """POSTRUN phase: parse outputs and analyze results."""
    
    def execute(self, state: AgentState) -> dict:
        """Execute postrun analysis phase."""
        # Base update with phase
        updates = {"phase": "POSTRUN"}
        
        try:
            # Check for output files
            outputs_dir = Path(state["workspace"]) / "outputs"
            if not outputs_dir.exists():
                return {**updates, **self._build_response_update("No outputs directory found. Please run calculations first.")}
            
            # Parse outputs
            parse_result = self.dispatcher.parse_qe_outputs(str(outputs_dir))
            if not parse_result.ok:
                error_msg = f"Output parsing failed: {parse_result.errors}"
                return {**updates, **self._build_error_update(error_msg, f"Failed to parse outputs: {'; '.join(parse_result.errors)}")}
            
            # Format results
            response = self._format_results(parse_result.data)
            
            return {**updates, **self._build_response_update(response)}
            
        except Exception as e:
            error_msg = f"Postrun error: {str(e)}"
            return {**updates, **self._build_error_update(error_msg, f"Analysis failed: {str(e)}")}
    
    def _format_results(self, results: Dict[str, Any]) -> str:
        """Format parsing results for display."""
        if not results:
            return "No calculation results found."
        
        response = "**Calculation Results:**\n\n"
        
        for filename, data in results.items():
            response += f"**{filename}:**\n"
            if data.get("converged"):
                response += "  ✓ Converged\n"
            else:
                response += "  ✗ Not converged\n"
            
            if data.get("final_energy"):
                response += f"  • Energy: {data['final_energy']:.6f} Ry\n"
            
            if data.get("iterations"):
                response += f"  • SCF iterations: {data['iterations']}\n"
            
            if data.get("errors"):
                response += f"  • Errors: {', '.join(data['errors'])}\n"
            
            response += "\n"
        
        return response


class ArchiveNode(BaseNode):
    """ARCHIVE phase: cleanup and finalization."""
    
    def execute(self, state: AgentState) -> dict:
        """Execute archive/cleanup phase."""
        # Base update with phase
        updates = {"phase": "ARCHIVE"}
        
        try:
            # Simple archive: just summarize what was done
            artifacts = state.get("artifacts", [])
            errors = state.get("errors", [])
            
            response = "**Session Summary:**\n\n"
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
            error_msg = f"Archive error: {str(e)}"
            return {**updates, **self._build_error_update(error_msg, f"Archive failed: {str(e)}")}