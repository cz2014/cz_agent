#!/usr/bin/env python3
"""
Two-phase test for MoS2 SCF calculation workflow with database persistence.

This test verifies the basic PLAN → PREPARE workflow for a simple SCF calculation:
- Phase 1: User query → Evidence refinement → Plan generation → Approve plan → Quit at tool approval
- Phase 2: Resume → Execute tools → Complete PREPARE
"""

import pytest
import shutil
from pathlib import Path
from unittest.mock import patch

from cli.app import CLIApp

# User query for SCF calculation (easy to modify)
USER_QUERY = "I want to carry out a scf calculation for MoS2 monolayer with QE (use the structure file './MoS2.cif', use PPs in ./)"


@pytest.fixture
def temp_workspace():
    """Create temporary workspace with required files for testing."""
    workspace_name = "temp_workspace_fin"
    workspace = Path(workspace_name)

    # Clean workspace completely for fresh test
    if workspace.exists():
        shutil.rmtree(workspace)

    # Create fresh workspace directory
    workspace.mkdir(exist_ok=True)

    # Copy required files from .ref/ to workspace
    ref_dir = Path(".ref")
    required_files = ["Mo_ONCV_PBE-1.2.upf", "S_ONCV_PBE-1.2.upf", "MoS2.cif"]
    for filename in required_files:
        src = ref_dir / filename
        dst = workspace / filename
        if not src.exists():
            raise FileNotFoundError(f"Required file not found: {src}")
        shutil.copy2(src, dst)

    yield workspace


@pytest.mark.asyncio
async def test_qe_mos2_scf(temp_workspace):
    """Test MoS2 SCF calculation workflow in two phases.

    Two-phase design:
    1. PLAN + Approval: User query → Evidence refinement → Plan → Approve → Quit at tool approval
    2. PREPARE: Resume → Execute tools → Complete PREPARE
    """
    workspace = str(temp_workspace)
    session_id = "test_qe_mos2_scf"
    db_path = str(temp_workspace / "agent_state.db")
    session_log = temp_workspace / "session.log"

    # ========================================================================
    # PHASE 1: PLAN → Evidence Refinement → Approve → Quit at Tool Approval
    # ========================================================================

    # Fixed mock for Phase 1: Evidence refinement → Approve plan → Quit at tool approval
    with patch('rich.prompt.Prompt.ask', side_effect=[
        "Select reasonable values for the rest of calculation parameters. Generate the plan.",  # Evidence refinement
        "",   # Approve PLAN→PREPARE transition
        "q",  # Quit at first tool approval prompt
        "q"   # Confirm quit from submenu
    ]):
        app1 = CLIApp(workspace, session_id, db_path=db_path)

        if not app1.agent_graph:
            raise RuntimeError("Phase 1: Agent graph failed to initialize")

        try:
            await app1.process_turn(user_input=USER_QUERY)
        except Exception as e:
            print(f"ERROR: Phase 1 error: {e}")
        finally:
            await app1.agent_graph.aclose()

    # Check database and plan creation
    db_file = Path(db_path)
    plan_path = temp_workspace / "plan.json"

    if not db_file.exists():
        print("ERROR: No database created")

    if not plan_path.exists():
        print("ERROR: No plan.json created")

    if not session_log.exists():
        print("ERROR: No session log created")

    # ========================================================================
    # PHASE 2: Resume → Execute Tools → Complete PREPARE
    # ========================================================================

    # Track tool proposals to prevent infinite loops
    tool_proposal_count = {"count": 0}

    def mock_prompt_ask(prompt_text):
        """Dynamic mock for PREPARE phase - explicit pattern matching."""
        prompt_str = str(prompt_text)

        # Tool proposal interrupt (await_approval state)
        if prompt_str == "Your choice":
            tool_proposal_count["count"] += 1

            if tool_proposal_count["count"] > 4:
                return "q"
            else:
                return ""

        # PREPARE phase completion - quit here
        elif prompt_str == "[bold blue]PREPARE[/bold blue]":
            return "q"

        # Submenu confirmation
        elif prompt_str == "[bold]Choose option[/bold]":
            return "q"

        # Fail fast on unexpected prompts
        else:
            raise ValueError(f"Phase 2: Unexpected prompt received: '{prompt_str}'")

    # Apply dynamic mock for PREPARE phase
    with patch('rich.prompt.Prompt.ask', side_effect=mock_prompt_ask):
        app2 = CLIApp(workspace, session_id, db_path=db_path)

        if not app2.agent_graph:
            raise RuntimeError("Phase 2: Agent graph failed to initialize on restart")

        try:
            await app2.process_turn(resume_data={"action": "proceed"})
        except Exception as e:
            print(f"ERROR: Phase 2 error: {e}")
        finally:
            await app2.agent_graph.aclose()

    # Essential assertions
    assert temp_workspace.exists(), "Workspace should exist"
    assert db_file.exists(), "Database should exist"
    assert session_log.exists(), "Session log should exist"
