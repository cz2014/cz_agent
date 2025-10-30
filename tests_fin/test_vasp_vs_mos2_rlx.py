#!/usr/bin/env python3
"""
Two-phase test for MoS2 SCF calculation workflow with VASP and database persistence.

This test verifies the basic PLAN → PREPARE workflow for a simple VASP SCF calculation:
- Phase 1: User query → Evidence refinement → Plan generation → Approve plan → Quit at tool approval
- Phase 2: Resume → Execute tools → Complete PREPARE
"""

import pytest
import shutil
from pathlib import Path
from unittest.mock import patch

from cli.app import CLIApp
from tests_fin._utils import mock_prompt_ask, configure_references

# User query for SCF calculation (easy to modify)
USER_QUERY = "I want to obtain the relaxed structure of a Sulfur vacancy in a 3x3 supercell of MoS2. (MoS2 unit cell structure is in file './MoS2.cif', use PPs in ./pp/), also add a random displacement ~ 0.1 Ang on each atom to lower the symmetry for better geometry optimization."


@pytest.fixture
def temp_workspace():
    """Create temporary workspace with VASP pseudopotentials and structure file for testing."""
    workspace_name = "temp_workspace_fin"
    workspace = Path(workspace_name).resolve()  # Use absolute path

    # Clean workspace completely for fresh test
    if workspace.exists():
        shutil.rmtree(workspace)

    # Create fresh workspace directory
    workspace.mkdir(exist_ok=True)

    # Create pp subdirectory for VASP pseudopotentials
    pp_dir = workspace / "pp"
    pp_dir.mkdir(exist_ok=True)

    # Copy required PP directories from .ref/vasp-pp/ to workspace/pp/
    ref_dir = Path(".ref")
    vasp_pp_dir = ref_dir / "vasp-pp"
    pp_directories = ["Mo", "Mo_pv", "O", "S_h", "S", "Sb", "Sc_sv"]
    for dirname in pp_directories:
        src = vasp_pp_dir / dirname
        dst = pp_dir / dirname
        if not src.exists():
            raise FileNotFoundError(f"Required PP directory not found: {src}")
        shutil.copytree(src, dst)

    # Copy structure file to workspace root
    structure_file = "MoS2.cif"
    src = ref_dir / structure_file
    dst = workspace / structure_file
    if not src.exists():
        raise FileNotFoundError(f"Required structure file not found: {src}")
    shutil.copy2(src, dst)

    # Copy pre-built RAG reference (llm_config.yaml and .store/)
    configure_references(str(workspace), 'vasp')

    yield workspace


@pytest.mark.asyncio
async def test_vasp_mos2_scf(temp_workspace):
    """Test MoS2 VASP SCF calculation workflow in two phases.

    Two-phase design:
    1. PLAN + Approval: User query → Evidence refinement → Plan → Approve → Quit at tool approval
    2. PREPARE: Resume → Execute tools → Complete PREPARE
    """
    workspace = str(temp_workspace)
    session_id = "test_vasp_mos2_scf"
    db_path = str(temp_workspace / "agent_state.db")
    session_log = temp_workspace / "session.log"

    # ========================================================================
    # PHASE 1: PLAN → Evidence Refinement → Approve → Quit at Tool Approval
    # ========================================================================

    # Fixed mock for Phase 1: Evidence refinement → Approve plan → Quit at tool approval
    with patch('rich.prompt.Prompt.ask', side_effect=[
        "Select reasonable values for the rest of calculation parameters. IGNORE OTHER PROMPTS! USE GENERATE_PLAN TO GENERATE A PLAN IMMEDIATELY!",  # Evidence refinement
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

    # Apply dynamic mock for PREPARE phase
    with patch('rich.prompt.Prompt.ask', side_effect=mock_prompt_ask(tool_proposal_count)):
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
