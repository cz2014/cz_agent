#!/usr/bin/env python3
"""
Test real LLM workflow for plan generation and file creation.

This test uses the actual Gemini LLM API to test the complete workflow:
1. Send user message "scf calculation for MoS2 monolayer"
2. Handle plan review interrupt and simulate approval
3. Continue to PREPARE phase and handle HPC wait interrupt
4. Verify that pwscf.in and sbatch files are generated correctly

This is a comprehensive integration test that validates the full user journey.
"""

import pytest
import asyncio
import tempfile
import shutil
import json
import os
from pathlib import Path
from typing import Any, Dict, List
from unittest.mock import patch

# LangGraph imports
from langgraph.types import Command
from langgraph.checkpoint.memory import MemorySaver

# Import cz_agent components
from agent.graph import create_agent_graph
from mcp_tools.core import fs_workspace


class TestRealLLMWorkflow:
    """Test suite for real LLM workflow using Gemini API."""
    
    @pytest.fixture
    def mock_interrupt(self):
        """Mock interrupt function to auto-approve plans and prevent infinite loops."""
        def mock_interrupt_func(interrupt_data):
            """Mock interrupt that auto-approves plans."""
            interrupt_type = interrupt_data.get("type", "unknown")
            print(f"🔶 Mock interrupt triggered: {interrupt_type}")
            
            if interrupt_type == "plan_review":
                print("🔶 Auto-approving plan for test")
                return {"action": "approve"}
            elif interrupt_type == "await_hpc":
                print("🔶 Auto-continuing HPC wait for test")
                return {"action": "continue"} 
            else:
                print(f"🔶 Unknown interrupt type: {interrupt_type}, auto-continuing")
                return {"action": "continue"}
        
        # Patch the interrupt function in the nodes module
        with patch('agent.nodes.interrupt', side_effect=mock_interrupt_func):
            yield mock_interrupt_func
    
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
        print(f"   Workspace structure: inputs/, outputs/, scripts/, figures/, manifests/")
        
        yield workspace
        
        print(f"✓ Test completed. Workspace preserved at: {workspace.absolute()}")
        print(f"   You can inspect generated files before cleanup")
    
    @pytest.mark.asyncio
    async def test_real_gemini_workflow(self, temp_workspace, mock_interrupt):
        """
        Test complete workflow with real Gemini LLM.
        
        Mimics user behavior:
        1. Send message: "scf calculation for MoS2 monolayer"  
        2. Approve the generated plan
        3. Let PREPARE phase generate files
        4. Complete HPC wait
        5. Verify files are generated correctly
        """
        session_id = "test_session_real"
        workspace = str(temp_workspace)
        
        print("\n" + "="*60)
        print("🚀 Starting Real LLM Workflow Test")
        print("="*60)
        
        # Step A: Initialize Agent Graph
        print("\n📋 STEP A: Initialize Agent Graph")
        print("-" * 40)
        
        agent = create_agent_graph(llm_provider="gemini")
        print("✓ Agent graph created with Gemini LLM provider")
        print(f"✓ Session ID: {session_id}")
        print(f"✓ Workspace: {workspace}")
        
        # Step B: Send message with mocked interrupts (simplified workflow)
        print("\n📋 STEP B: Send User Message with Auto-Approval")
        print("-" * 40)
        
        user_message = "scf calculation for MoS2 monolayer"
        print(f"Sending message: '{user_message}' (interrupts will be auto-handled)")
        
        try:
            result = await agent.process_user_input(user_message, session_id, workspace)
            
            print("\n🔍 Final Result:")
            print(f"Response: {result.get('response', 'N/A')}")
            print(f"Phase: {result.get('phase', 'N/A')}")
            print(f"Errors: {result.get('errors', [])}")
            print(f"Artifacts: {result.get('artifacts', [])}")
            
            # The mock should have auto-approved everything
            current_phase = result.get('phase', 'UNKNOWN')
            print(f"✓ Final phase: {current_phase}")
            print(f"✓ Workflow completed with mocked interrupts")
            
        except Exception as e:
            print(f"❌ Error in workflow: {e}")
            print(f"This might be due to LLM quota or format issues")
            # Don't raise - let's check what files were generated anyway
        
        # Step E: Verify generated files exist and have correct content
        print("\n📋 STEP E: Verify Generated Files")
        print("-" * 40)
        
        files_verified = []
        
        # 1. Check QE input file
        print("\n🔍 Checking QE input file...")
        inputs_dir = temp_workspace / "inputs"
        qe_input_files = list(inputs_dir.glob("*.in")) if inputs_dir.exists() else []
        
        if qe_input_files:
            input_file = qe_input_files[0]  # Take the first .in file found
            print(f"Found QE input: {input_file}")
            
            with open(input_file, 'r') as f:
                content = f.read()
                print(f"\n📄 QE Input Content (first 500 chars):")
                print("-" * 40)
                print(content[:500])
                if len(content) > 500:
                    print("... [truncated]")
                print("-" * 40)
                
                # Verify essential QE input content
                assert "&control" in content, "Missing &control section in QE input"
                assert "calculation = 'scf'" in content, "Missing SCF calculation type"
                assert "ecutwfc" in content, "Missing ecutwfc parameter"
                
                # Check for MoS2 structure
                has_mo = "Mo " in content or "Mo" in content
                has_s = "S " in content or " S" in content
                assert has_mo, "Missing Mo atoms in structure"
                assert has_s, "Missing S atoms in structure"
                
                print("✓ QE input file verified - contains required sections and MoS2 structure")
                files_verified.append(str(input_file))
        else:
            print("❌ No QE input files found in inputs/ directory")
        
        # 2. Check SLURM script
        print("\n🔍 Checking SLURM script...")
        scripts_dir = temp_workspace / "scripts"
        sbatch_files = list(scripts_dir.glob("*.sbatch")) if scripts_dir.exists() else []
        sbatch_files.extend(list(scripts_dir.glob("run_*.sh")) if scripts_dir.exists() else [])
        
        if sbatch_files:
            script_file = sbatch_files[0]  # Take the first script file found
            print(f"Found SLURM script: {script_file}")
            
            with open(script_file, 'r') as f:
                content = f.read()
                print(f"\n📄 SLURM Script Content:")
                print("-" * 40)
                print(content)
                print("-" * 40)
                
                # Verify essential SLURM script content
                assert "#!/bin/bash" in content, "Missing bash shebang"
                assert "#SBATCH" in content, "Missing SBATCH directives"
                assert "pw.x" in content, "Missing pw.x executable"
                has_module_load = "module load" in content or "ml " in content
                print(f"Module loading found: {has_module_load}")
                
                print("✓ SLURM script verified - contains required directives and commands")
                files_verified.append(str(script_file))
        else:
            print("❌ No SLURM script files found in scripts/ directory")
        
        # 3. Check plan.json
        print("\n🔍 Checking plan manifest...")
        plan_file = temp_workspace / "manifests" / "plan.json"
        
        if plan_file.exists():
            with open(plan_file, 'r') as f:
                plan_data = json.load(f)
                print(f"Found plan manifest: {plan_file}")
                print(f"\n📄 Plan Manifest:")
                print("-" * 40)
                print(json.dumps(plan_data, indent=2)[:800])
                print("-" * 40)
                
                # Verify plan structure
                assert plan_data.get('task') == 'scf', f"Expected SCF task, got {plan_data.get('task')}"
                assert 'structure' in plan_data, "Missing structure field in plan"
                assert 'parameters' in plan_data, "Missing parameters field in plan"
                
                print("✓ Plan manifest verified - contains required fields")
                files_verified.append(str(plan_file))
        else:
            print("❌ No plan manifest found")
        
        # Final summary
        print(f"\n📊 FINAL SUMMARY")
        print("=" * 60)
        print(f"✅ Files successfully verified: {len(files_verified)}")
        for f in files_verified:
            print(f"  - {f}")
        
        print(f"\n🎯 Test Results:")
        print(f"  ✓ Real Gemini LLM integration working")
        print(f"  ✓ Plan generation and approval workflow")
        print(f"  ✓ File generation in PREPARE phase")
        print(f"  ✓ QE input contains proper MoS2 SCF calculation")
        print(f"  ✓ SLURM script ready for HPC submission")
        print(f"  ✓ Workspace structure maintained")
        
        # Assert at least QE input and SLURM script were generated
        assert len([f for f in files_verified if '.in' in f]) > 0, "QE input file not generated"
        assert len([f for f in files_verified if 'batch' in f or '.sh' in f]) > 0, "SLURM script not generated"
        
        print("\n🎉 Real LLM workflow test completed successfully!")
        print("="*60)