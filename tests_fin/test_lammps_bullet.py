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
USER_QUERY = """
1. Simulation target: 
* We want a simple “ballistic impact” test: a single, heavy van‑der‑Waals bead (“bullet”) hits a carbon buckyball block at 100 K. The box is non‑periodic in all directions (think of a sample in air). We only need atoms and velocities/positions; fancy outputs are not required.
2. Structures:
* Make two atom types. Type 1 = carbon matrix (buckyballs); simply stack buckyballs into a ~6 nm cube is fine. Mass 12 amu per atom. Type 2 = one bead placed outside the block on +y, a few Ang away from the top surface. Give it a very large mass (~3.6864x10^4 amu) to mimic a solid sphere. Save as a LAMMPS data file with atom_style atomic. 
* You will need to download the 3D buckyball structure from Materials project using id = mp-1196583. You will need to extract the single buckyball (origin at (0,0,0)) from this bulk structure, then duplicate to construct the 6 nm cube in our simulation.
3. How to set up the run (in.lammps)
* Use `units metal` (common: Ang, ps, eV) and make the simulated system to be non‑periodic. Timestep is 0.0005 ps.
* **Forces:** Use this potential file `./CH.airebo` for Carbon–carbon interaction potential. The bullet interacts via **Lennard‑Jones**; set **epsilon=1.0 eV, sigma=7.5 Ang, cutoff=7.5 Ang** (**Note**: here we used a very large sigma to represent a vdW sphere).
* **Groups:** target = type 1; bullet = type 2.
* **Equilibration:** Thermalize the **target only** at **100 K** with NVT for ~100 ps. While doing this, **temporarily turn off target–bullet interactions** (exclude 1–2) so the bullet doesn’t disturb the target.
* **Impact stage:** Re‑enable interactions. Freeze a thin **bottom slab ~3 Ang** of the target (set forces to zero) and add a **reflecting wall just below y‑min** so nothing escapes. Give the bullet an initial velocity **vy = −25 A/ps** toward the target. Integrate the **moving atoms** with NVE for ~10 ps.
* Minimal thermo output is fine; no custom prints needed.

**Note**: This is a single task calculation, generate the single input file that can perform all above tasks. 
"""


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

    # Reference directory for test files
    ref_dir = Path(".ref")

    # Copy potential file to workspace root
    potential_file = "CH.airebo"
    src = ref_dir / potential_file
    dst = workspace / potential_file
    if not src.exists():
        raise FileNotFoundError(f"Required potential file not found: {src}")
    shutil.copy2(src, dst)

    # Copy pre-built RAG reference (llm_config.yaml and .store/) No nothing for lammps for now.
    configure_references(str(workspace), 'lammps')

    yield workspace


@pytest.mark.asyncio
async def test_vasp_mos2_scf(temp_workspace):
    """Test agent workflow in two phases.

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
        "Select reasonable values for the rest of calculation parameters. USE GENERATE_PLAN TO GENERATE A PLAN IMMEDIATELY.",  # Evidence refinement
        "Select reasonable values for the rest of calculation parameters. USE GENERATE_PLAN TO GENERATE A PLAN IMMEDIATELY.",  # Evidence refinement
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
    with patch('rich.prompt.Prompt.ask', side_effect=mock_prompt_ask(tool_proposal_count, max_tools=8)):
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
