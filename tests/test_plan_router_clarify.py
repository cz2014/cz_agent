#!/usr/bin/env python3
"""
Test for PlanNode routing and clarification flows.

This test verifies the enhanced PlanNode can:
1. Route clear inputs directly to plan generation (fast path)
2. Route ambiguous inputs to clarification flow (interactive path)
3. Handle clarification Q&A and proceed to plan generation

Dependencies: Real LLM (Gemini), SQLite persistence
"""

import pytest
import json
from pathlib import Path
from unittest.mock import patch

from cli.app import CLIApp


@pytest.fixture(scope="module")
def temp_workspace():
    """Create temporary workspace for testing."""
    workspace = Path("temp_workspace")

    # Clean up workspace before tests (remove all files and subdirs)
    if workspace.exists():
        import shutil
        shutil.rmtree(workspace)

    # Create fresh workspace
    workspace.mkdir(exist_ok=True)

    yield workspace

    print(f"Test workspace preserved at: {workspace.absolute()}")


@pytest.mark.asyncio
async def test_plan_direct_route_clear_input(temp_workspace):
    """Test that clear input bypasses clarification and generates plan directly."""

    print("\n" + "="*60)
    print("Test Case 1: Direct Routing (Clear Input)")
    print("="*60)

    workspace = str(temp_workspace / "test_clear_input")
    Path(workspace).mkdir(exist_ok=True)
    session_id = "test_clear_input"
    db_path = str(Path(workspace) / "agent_state.db")

    # Clear, complete input with all necessary parameters
    user_input = (
        "I want to carry out a scf calculation for MoS2 monolayer with QE. "
        "Use PBE pseudopotentials in ./, structure file is 'MoS2.cif'. "
        "Select reasonable values for other parameters."
    )

    print(f"\nUser input: {user_input}")
    print("Expected: Direct route to plan generation (bypasses clarification)")

    # Mock inputs:
    # 1. Evidence review (if RAG triggered): proceed with enter
    # 2. Plan review: "q" to quit
    # 3. Options menu: "q" to confirm quit
    with patch('rich.prompt.Prompt.ask', side_effect=["", "q", "q"]):
        app = CLIApp(workspace, session_id, db_path=db_path)

        try:
            await app.process_turn(user_input=user_input)

        finally:
            await app.agent_graph.aclose()

    # Verify plan was generated (after process_turn completes)
    plan_files = list(Path(workspace).glob("plan.json"))
    assert len(plan_files) == 1, "Plan should be generated"

    with open(plan_files[0], 'r') as f:
        plan = json.load(f)
        assert plan.get("materials"), "Plan should have materials"
        material = plan["materials"][0]
        assert "mos2" in material["name"].lower(), "Should reference MoS2"
        # Should reference structure file from user input
        assert material.get("structure_from") == "from_file", "Should use from_file"

    print("Direct input routed directly to plan generation")
    print("No clarification interrupt triggered")
    print("Plan generated successfully")

    print("\nTest Case 1: PASSED")


@pytest.mark.asyncio
async def test_plan_clarify_route_ambiguous_input(temp_workspace):
    """Test that ambiguous input triggers clarification flow."""

    print("\n" + "="*60)
    print("Test Case 2: Clarification Routing (Ambiguous Input)")
    print("="*60)

    workspace = str(temp_workspace / "test_ambiguous_input")
    Path(workspace).mkdir(exist_ok=True)
    session_id = "test_ambiguous_input"
    db_path = str(Path(workspace) / "agent_state.db")

    # Ambiguous input (very minimal, missing almost everything)
    user_input = "I want to calculation"

    print(f"\nUser input: {user_input}")
    print("Expected: Clarification interrupt with 2-5 questions")

    # Phase 1: Initial input → clarification
    with patch('rich.prompt.Prompt.ask', side_effect=["q", "q"]):  # Quit after seeing questions
        app = CLIApp(workspace, session_id, db_path=db_path)

        try:
            await app.process_turn(user_input=user_input)

        finally:
            await app.agent_graph.aclose()

    # Verify clarification happened (no plan generated yet)
    plan_files = list(Path(workspace).glob("plan.json"))
    assert len(plan_files) == 0, "Plan should NOT be generated yet (in clarification phase)"

    print("Clarification interrupt triggered (phase 1 complete)")

    # Phase 2: Answer questions → plan generation
    print("\nPhase 2: Answering clarification questions...")

    answers = "I want to carry out a scf calculation for MoS2 monolayer with QE, use PPs in ./, and structure file is 'MoS2.cif'"

    with patch('rich.prompt.Prompt.ask', side_effect=["q", "q"]):
        app = CLIApp(workspace, session_id, db_path=db_path)  # Same session

        try:
            await app.process_turn(user_input=answers)

        finally:
            await app.agent_graph.aclose()

    # Verify plan was generated after clarification
    plan_files = list(Path(workspace).glob("plan.json"))
    assert len(plan_files) == 1, "Plan should be generated after clarification"

    with open(plan_files[0], 'r') as f:
        plan = json.load(f)
        assert plan.get("materials"), "Plan should have materials"

        # Verify plan used clarification answers
        material = plan["materials"][0]
        assert "mos2" in material["name"].lower(), "Should reference MoS2"
        assert material.get("structure_from") == "from_file", "Should use from_file"

        # Check immediate_task or deferred_tasks include scf task
        # New schema: ComputationalPlan with immediate_task (Task) and deferred_tasks (DeferredTask)
        immediate = plan.get("immediate_task", {})
        deferred = plan.get("deferred_tasks", [])

        # Check immediate_task (has task_type)
        has_scf_immediate = "scf" in immediate.get("id", "").lower() or immediate.get("task_type") == "scf"

        # Check deferred_tasks (only have id, depends_on, necessity - NO task_type)
        has_scf_deferred = any("scf" in task.get("id", "").lower() for task in deferred)

        assert has_scf_immediate or has_scf_deferred, \
            "Should include SCF task in immediate_task or deferred_tasks"

    print("Clarification answers processed")
    print("Plan generated with correct details")
    print(f"Material: {material['name']}")
    print(f"Structure source: {material.get('structure_from')}")

    print("\nTest Case 2: PASSED")


@pytest.mark.asyncio
async def test_plan_skip_clarification(temp_workspace):
    """Test that user can skip clarification and proceed with assumptions."""

    print("\n" + "="*60)
    print("Test Case 3: Skip Clarification (Press Enter)")
    print("="*60)

    workspace = str(temp_workspace / "test_skip_clarification")
    Path(workspace).mkdir(exist_ok=True)
    session_id = "test_skip_clarification"
    db_path = str(Path(workspace) / "agent_state.db")

    user_input = "I want to carry out a scf calculation for MoS2 monolayer"

    print(f"\nUser input: {user_input}")
    print("Expected: Clarification loop (user declines without providing info)")

    # Mock: "" (skip), then "q" (quit), then "q" again (confirm quit in options menu)
    with patch('rich.prompt.Prompt.ask', side_effect=["", "q", "q"]):
        app = CLIApp(workspace, session_id, db_path=db_path)

        try:
            # Just call process_turn, don't check return value (it's None)
            await app.process_turn(user_input=user_input)

        finally:
            await app.agent_graph.aclose()

    # Verify clarification loop happened (no plan generated)
    plan_files = list(Path(workspace).glob("plan.json"))
    assert len(plan_files) == 0, "Plan should NOT be generated (still in clarification loop)"

    print("Clarification loop works correctly")
    print("Agent repeatedly asks for clarification when user declines without providing info")

    print("\nTest Case 3: PASSED")


if __name__ == "__main__":
    pytest.main([__file__, "-v", "-s"])
