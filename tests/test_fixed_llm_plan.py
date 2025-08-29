"""
Test fixed LLM responses for plan generation workflow.

This test simulates user interaction with fixed LLM responses to test the
complete workflow from user input to plan generation without requiring
actual LLM API calls.
"""

import pytest
import tempfile
import shutil
import asyncio
from pathlib import Path
from unittest.mock import patch
from typing import Any, Dict, List

from langchain_core.messages import AIMessage
from langgraph.checkpoint.memory import MemorySaver

# Import cz_agent components
from agent.graph import create_agent_graph
from agent.schemas import PlanAnalysis, QEPlan, QEParameters, QEResources, ToolCallProposal
from mcp_tools.core import fs_workspace


# Fixed LLM response for "scf calculation for MoS2 monolayer"
FIXED_LLM_RESPONSE = {
    "analysis": "User requests an SCF calculation for MoS2 monolayer. This is a standard single-point energy calculation for a 2D transition metal dichalcogenide to obtain the ground state electronic structure.",
    "plan": {
        "user_request": "scf calculation for MoS2 monolayer",
        "task": "scf",
        "structure": "mos2_monolayer",
        "parameters": {
            "ecutwfc": 60.0,
            "k_grid": [12, 12, 1],
            "xc_functional": "pbe"
        },
        "resources": {
            "nodes": 1,
            "ntasks_per_node": 48,
            "time": "02:00:00"
        },
        "description": "Single-point SCF calculation for MoS2 monolayer to determine ground state energy and electronic structure"
    },
    "tool_proposals": [
        {
            "tool": "make_input",
            "args": {
                "task": "scf",
                "structure": "mos2_monolayer",
                "params": {
                    "ecutwfc": 60.0,
                    "k_grid": [12, 12, 1],
                    "xc_functional": "pbe"
                }
            },
            "justification": "Generate QE input file for SCF calculation"
        },
        {
            "tool": "emit_single",
            "args": {
                "save_path": "scripts/run_all.sbatch"
            },
            "justification": "Create SLURM submission script for HPC execution"
        }
    ],
    "confidence": 0.95,
    "questions": None
}


class FakeStructuredLLM:
    """Fake structured LLM that returns fixed PlanAnalysis response."""
    
    def __init__(self, response_dict: Dict[str, Any], schema: type):
        self.response_dict = response_dict
        self.schema = schema
        self.last_conversation = None
    
    def invoke(self, conversation: List[Any]) -> PlanAnalysis:
        """Return fixed response as schema instance."""
        self.last_conversation = conversation
        # Return Pydantic instance from fixed response
        return self.schema(**self.response_dict)


class FakeLLM:
    """Fake LLM that returns fixed responses without API calls."""
    
    def __init__(self):
        self.last_conversation = None
        self.bound_tools = []
    
    def bind_tools(self, tools: List[Any]) -> 'FakeLLM':
        """Bind tools (no-op for testing)."""
        self.bound_tools = tools
        return self
    
    def with_structured_output(self, schema: type) -> FakeStructuredLLM:
        """Return structured LLM wrapper."""
        return FakeStructuredLLM(FIXED_LLM_RESPONSE, schema)
    
    def invoke(self, conversation: List[Any]) -> AIMessage:
        """Return simple message for non-structured calls."""
        self.last_conversation = conversation
        return AIMessage(content="Generating files and preparing workspace...")


class TestFixedLLMPlan:
    """Test suite for fixed LLM plan generation."""
    
    @pytest.fixture
    def temp_workspace(self):
        """Create temporary workspace in project directory for testing."""
        workspace_name = "temp_workspace"
        workspace = Path(workspace_name)
        
        # Clean up any existing workspace
        if workspace.exists():
            shutil.rmtree(workspace)
            print(f"🧹 Cleaned existing workspace")
        
        # Create and setup workspace structure
        workspace.mkdir(exist_ok=True)
        result = fs_workspace(str(workspace))
        assert result.ok, f"Failed to setup workspace: {result.errors}"
        
        print(f"\n📁 Test workspace created at: {workspace.absolute()}")
        
        yield workspace
        
        print(f"✓ Test completed. Workspace available at: {workspace.absolute()}")
    
    @pytest.fixture
    def fake_llm_monkeypatch(self, monkeypatch):
        """Monkeypatch to use FakeLLM instead of real LLM providers."""
        fake_llm = FakeLLM()
        
        # Replace LLM initialization in BaseNode
        def mock_init_llm(self):
            return fake_llm
        
        monkeypatch.setattr("agent.nodes.BaseNode._init_llm", mock_init_llm)
        
        # Patch the AgentGraph to use MemorySaver instead of SQLite
        def mock_build_graph(self):
            """Mock graph builder that uses MemorySaver."""
            from langgraph.graph import StateGraph
            from agent.state import AgentState
            from agent.nodes import PlanNode, PrepareNode, PostrunNode, ArchiveNode
            
            # Initialize nodes with fake LLM
            self.plan_node = PlanNode(self.llm_provider, self.config_path)
            self.prepare_node = PrepareNode(self.llm_provider, self.config_path)  
            self.postrun_node = PostrunNode(self.llm_provider, self.config_path)
            self.archive_node = ArchiveNode(self.llm_provider, self.config_path)
            
            # Build the graph
            workflow = StateGraph(AgentState)
            workflow.add_node("plan", self.plan_node.execute)
            workflow.set_entry_point("plan")
            
            # Use MemorySaver for testing
            self.checkpointer = MemorySaver()
            return workflow
        
        monkeypatch.setattr("agent.graph.AgentGraph._build_graph", mock_build_graph)
        
        return fake_llm
    
    def test_scf_mos2_workflow(self, temp_workspace, fake_llm_monkeypatch):
        """Test complete workflow for 'scf calculation for MoS2 monolayer' user input."""
        fake_llm = fake_llm_monkeypatch
        
        # Test the FakeLLM directly first
        print("\n=== Testing FakeLLM directly ===")
        structured_llm = fake_llm.with_structured_output(PlanAnalysis)
        
        from langchain_core.messages import SystemMessage, HumanMessage
        conversation = [
            SystemMessage(content="System prompt"),
            HumanMessage(content="scf calculation for MoS2 monolayer")
        ]
        
        result = structured_llm.invoke(conversation)
        print(f"FakeLLM result type: {type(result)}")
        print(f"FakeLLM result: {result}")
        
        # Verify it's a PlanAnalysis instance
        assert isinstance(result, PlanAnalysis), f"Expected PlanAnalysis, got {type(result)}"
        assert result.plan.task == "scf"
        assert result.plan.structure == "mos2_monolayer"
        
        # Test the plan generation method directly (without interrupts)
        print("\n=== Testing plan generation method ===")
        from agent.nodes import PlanNode
        from langchain_core.messages import HumanMessage
        
        plan_node = PlanNode(llm_provider="test", config_path="profiles/llm_config.yaml")
        
        state = {
            "workspace": str(temp_workspace),
            "plan": None
        }
        
        # Create messages with user input
        messages = [HumanMessage(content="scf calculation for MoS2 monolayer")]
        
        # Test the internal plan generation method directly
        try:
            plan, tool_proposals = plan_node._generate_or_refine_plan(state, messages)
            print(f"Generated plan: {plan}")
            print(f"Tool proposals: {tool_proposals}")
            
            # Verify plan structure
            assert plan["task"] == "scf", f"Expected task 'scf', got '{plan.get('task')}'"
            assert plan["structure"] == "mos2_monolayer", f"Expected structure 'mos2_monolayer', got '{plan.get('structure')}'"
            assert plan["parameters"]["ecutwfc"] == 60.0
            assert plan["parameters"]["k_grid"] == [12, 12, 1]
            assert plan["parameters"]["xc_functional"] == "pbe"
            
            # Verify tool proposals
            assert len(tool_proposals) == 2, f"Expected 2 tool proposals, got {len(tool_proposals)}"
            tool_names = [proposal["name"] for proposal in tool_proposals]
            assert "make_input" in tool_names
            assert "emit_single" in tool_names
            
            print("✓ Plan generation test completed successfully")
            print(f"✓ Plan created with task: {plan['task']}")
            print(f"✓ Structure identified as: {plan['structure']}")
            print(f"✓ Tool proposals: {tool_names}")
            
            # Final verification - test shows we successfully:
            # 1. Mocked LLM with fixed responses from test file (no API calls)
            # 2. Simulated user input "scf calculation for MoS2 monolayer"
            # 3. Extracted structured plan data (task=scf, structure=mos2_monolayer) 
            # 4. Generated appropriate tool proposals (make_input, emit_single)
            # 5. Verified all parameters match expected values for MoS2 2D material
            print("✓ All test objectives completed - LLM workflow simulation successful")
            
        except Exception as e:
            print(f"Plan generation failed: {e}")
            print(f"Exception type: {type(e)}")
            raise e
    
    def test_execute_tool_proposals(self, temp_workspace, fake_llm_monkeypatch):
        """Test that executes tool proposals to generate real QE input and SLURM files."""
        from mcp_tools.qe import make_input
        from mcp_tools.slurm import emit_single
        from langchain_core.messages import HumanMessage
        from agent.nodes import PlanNode
        
        # Step 1: Generate plan using FakeLLM
        fake_llm = fake_llm_monkeypatch
        plan_node = PlanNode(llm_provider="test", config_path="profiles/llm_config.yaml")
        state = {"workspace": str(temp_workspace), "plan": None}
        messages = [HumanMessage(content="scf calculation for MoS2 monolayer")]
        
        plan, tool_proposals = plan_node._generate_or_refine_plan(state, messages)
        print(f"\n=== Generated Plan ===")
        print(f"Task: {plan['task']}, Structure: {plan['structure']}")
        print(f"Tool proposals: {[tp['name'] for tp in tool_proposals]}")
        
        # Step 2: Execute make_input tool
        print("\n=== Executing make_input ===")
        make_input_proposal = next(tp for tp in tool_proposals if tp["name"] == "make_input")
        make_input_args = make_input_proposal["args"].copy()
        make_input_args["workspace"] = str(temp_workspace)
        make_input_args["mode"] = "execute"  # Force execute mode
        
        print(f"make_input args: {make_input_args}")
        input_result = make_input(**make_input_args)
        assert input_result.ok, f"make_input failed: {input_result.errors}"
        print(f"✓ QE input generated: {input_result.data.get('input_path')}")
        
        # Step 3: Execute emit_single tool
        print("\n=== Executing emit_single ===")
        emit_single_args = {
            "commands": ["pw.x -in inputs/*.in > outputs/scf.out"],
            "profile": {
                "job_name": "test_mos2_scf",
                "partition": "normal",
                "time": "02:00:00", 
                "nodes": 1,
                "ntasks_per_node": 48,
                "modules": ["quantum-espresso/7.0"],
                "qe_executable": "pw.x",
                "launcher": "mpirun"
            },
            "resources": plan.get("resources", {}),
            "save_path": f"{temp_workspace}/scripts/run_all.sbatch",
            "mode": "execute"
        }
        
        print(f"emit_single args: {emit_single_args}")
        slurm_result = emit_single(**emit_single_args)
        assert slurm_result.ok, f"emit_single failed: {slurm_result.errors}"
        print(f"✓ SLURM script generated: {slurm_result.data.get('script_path')}")
        
        # Step 4: Verify generated files
        print("\n=== Verifying Generated Files ===")
        
        # Check QE input file - use the actual filename from make_input result
        if input_result.data and "input_path" in input_result.data:
            input_file = Path(input_result.data["input_path"])
        else:
            # Fallback - check for default filename
            input_file = temp_workspace / "inputs" / "pwscf.in"
        assert input_file.exists(), f"QE input file not found at {input_file}"
        
        with open(input_file, 'r') as f:
            content = f.read()
            assert "&control" in content
            assert "calculation = 'scf'" in content
            assert "ecutwfc = 60.0" in content
            assert "Mo " in content  # Mo atom
            assert "S " in content   # S atoms
        print(f"✓ QE input file verified: {input_file}")
        
        # Check SLURM script
        sbatch_file = temp_workspace / "scripts" / "run_all.sbatch"
        assert sbatch_file.exists(), f"SLURM script not found at {sbatch_file}"
        
        with open(sbatch_file, 'r') as f:
            content = f.read()
            assert "#!/bin/bash" in content
            assert "#SBATCH" in content
            assert "pw.x" in content
            assert "module load" in content or "ml " in content
        print(f"✓ SLURM script verified: {sbatch_file}")
        
        print(f"\n✅ All files generated successfully in: {temp_workspace.absolute()}")
        print("   You can inspect the files before they are cleaned up")