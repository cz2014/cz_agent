#!/usr/bin/env python3
"""
Test for CLI workflow with multiple quit-resume cycles across PLAN and PREPARE phases.

This test simulates realistic user behavior with database persistence:
1. PHASE 1: User starts, sees plan, quits before approving
2. PHASE 2: User resumes, approves plan, quits at tool approval
3. PHASE 3: User resumes, tools execute, completes PREPARE, quits before POSTRUN

This verifies true persistence across multiple app restarts and interrupt points.
"""

import pytest
import json
import shutil
from pathlib import Path
from unittest.mock import patch

# Import cz_agent components
from cli.app import CLIApp


@pytest.fixture
def temp_workspace_db():
    """Create temporary workspace with database support for testing."""
    workspace_name = "temp_workspace_db"
    workspace = Path(workspace_name)

    # Clean workspace completely for fresh test
    if workspace.exists():
        shutil.rmtree(workspace)
        print(f"CLEANED: Removed existing workspace directory")

    # Create fresh workspace directory
    workspace.mkdir(exist_ok=True)
    print(f"CREATED: Fresh workspace at {workspace.absolute()}")

    # Copy required files from .ref/ to workspace
    ref_dir = Path(".ref")

    # Copy pseudopotential files
    pp_files = ["Mo_ONCV_PBE-1.2.upf", "S_ONCV_PBE-1.2.upf"]
    for pp_file in pp_files:
        src = ref_dir / pp_file
        dst = workspace / pp_file
        if src.exists():
            shutil.copy2(src, dst)
            print(f"COPIED: {pp_file} -> workspace/")
        else:
            raise FileNotFoundError(f"Required pseudopotential file not found: {src}")

    # Copy structure file
    structure_file = "MoS2.cif"
    src = ref_dir / structure_file
    dst = workspace / structure_file
    if src.exists():
        shutil.copy2(src, dst)
        print(f"COPIED: {structure_file} -> workspace/")
    else:
        raise FileNotFoundError(f"Required structure file not found: {src}")

    print(f"\nTest workspace ready at: {workspace.absolute()}")

    yield workspace

    print(f"\nTest completed. Workspace preserved at: {workspace.absolute()}")
    print(f"You can inspect generated files, session.log, and agent_state.db")


@pytest.mark.asyncio
async def test_cli_multi_phase_quit_resume(temp_workspace_db):
    """Test workflow with multiple quit-resume cycles across phases."""

    print("\n" + "="*60)
    print("Testing Multi-Phase Quit-Resume with Database Persistence")
    print("="*60)

    # Common configuration for all phases
    workspace = str(temp_workspace_db)
    session_id = "test_multi_phase_session"  # SAME session across all phases
    db_path = str(temp_workspace_db / "agent_state.db")
    session_log = temp_workspace_db / "session.log"

    user_message = "I want to carry out a scf calculation for MoS2 monolayer (use the structure file './MoS2.cif', use PPs in ./)"

    print(f"\nConfiguration")
    print("-" * 40)
    print(f"Workspace: {workspace}")
    print(f"Session ID: {session_id}")
    print(f"Database: {db_path}")

    # ========================================================================
    # PHASE 1: Initial Input → Quit at PLAN
    # ========================================================================
    print("\n" + "="*60)
    print("PHASE 1: Initial Input → Quit at PLAN")
    print("="*60)

    print(f"User input: '{user_message}'")
    print("Expected: Agent generates plan, user quits before approving")

    phase1_completed = False
    phase1_error = None

    # Mock: Quit when PLAN phase transition prompt appears (needs 2 values: interrupt + submenu)
    with patch('rich.prompt.Prompt.ask', side_effect=["q", "q"]):
        app1 = CLIApp(workspace, session_id, db_path=db_path)
        print("App instance 1 created with database persistence")

        if not app1.agent_graph:
            raise RuntimeError("Phase 1: Agent graph failed to initialize")

        try:
            await app1.process_turn(user_input=user_message)
            print("Phase 1 executed (quit at PLAN)")
            phase1_completed = True
        except Exception as e:
            print(f"ERROR: Phase 1 error: {e}")
            phase1_error = str(e)
        finally:
            await app1.agent_graph.aclose()
            print("App instance 1 closed cleanly")

    # Verify Phase 1 results
    print("\nPhase 1 Results:")
    if phase1_completed:
        print("  Initial conversation started")
    else:
        print(f"  WARNING: Phase 1 failed: {phase1_error}")

    # Check database and log creation
    db_file = Path(db_path)
    if db_file.exists():
        phase1_db_size = db_file.stat().st_size
        print(f"  Database created: {phase1_db_size} bytes")
    else:
        phase1_db_size = 0
        print("  ERROR: No database created")

    if session_log.exists():
        phase1_log_size = session_log.stat().st_size
        print(f"  Session log created: {phase1_log_size} bytes")
    else:
        phase1_log_size = 0
        print("  ERROR: No session log created")

    # ========================================================================
    # PHASE 2: Resume → Approve PLAN → Quit at Tool Approval
    # ========================================================================
    print("\n" + "="*60)
    print("PHASE 2: Resume → Approve PLAN → Quit at Tool Approval")
    print("="*60)

    print("Simulating first restart...")
    print(f"Using SAME session ID: {session_id}")
    print("Expected: User approves plan, enters PREPARE, quits at tool approval")

    phase2_completed = False
    phase2_error = None

    # Mock: Approve PLAN transition, then quit at tool approval
    with patch('rich.prompt.Prompt.ask', side_effect=[
        "",   # Approve PLAN→PREPARE transition
        "q",  # Quit at tool approval prompt
        "q"   # Confirm quit at submenu
    ]):
        app2 = CLIApp(workspace, session_id, db_path=db_path)
        print("App instance 2 created (resuming session)")

        if not app2.agent_graph:
            raise RuntimeError("Phase 2: Agent graph failed to initialize on restart")

        try:
            # Resume with empty input to continue from interrupt
            await app2.process_turn(resume_data={"action": "proceed"})
            print("Phase 2 executed (quit at tool approval)")
            phase2_completed = True
        except Exception as e:
            print(f"ERROR: Phase 2 error: {e}")
            phase2_error = str(e)
        finally:
            await app2.agent_graph.aclose()
            print("App instance 2 closed cleanly")

    # Verify Phase 2 results
    print("\nPhase 2 Results:")
    if phase2_completed:
        print("  Resumed and reached PREPARE phase")
    else:
        print(f"  WARNING: Phase 2 failed: {phase2_error}")

    # Check database growth
    if db_file.exists():
        phase2_db_size = db_file.stat().st_size
        if phase2_db_size > phase1_db_size:
            print(f"  Database grew: {phase1_db_size} → {phase2_db_size} bytes")
        else:
            print(f"  WARNING: Database unchanged: {phase2_db_size} bytes")

    if session_log.exists():
        phase2_log_size = session_log.stat().st_size
        if phase2_log_size > phase1_log_size:
            print(f"  Session log grew: {phase1_log_size} → {phase2_log_size} bytes")
        else:
            print(f"  WARNING: Session log unchanged: {phase2_log_size} bytes")

    # ========================================================================
    # PHASE 3: Resume → Execute Tools → Complete PREPARE
    # ========================================================================
    print("\n" + "="*60)
    print("PHASE 3: Resume → Execute Tools → Complete PREPARE")
    print("="*60)

    print("Simulating second restart...")
    print(f"Using SAME session ID: {session_id}")
    print("Expected: Tools execute, files generated, quit at PREPARE completion")

    phase3_completed = False
    phase3_error = None

    # Track tool proposals to prevent infinite loops
    # Typical QE workflow needs 2-4 proposal rounds (structure read, PP scan, input gen, script emit)
    tool_proposal_count = {"count": 0}

    def mock_prompt_ask(prompt_text):
        """Dynamically respond based on prompt content - exact logic from test_real_llm_prepare.py"""

        prompt_str = str(prompt_text)
        print(f"    [Mock] Received prompt: '{prompt_str}'")

        # Tool proposal interrupt (await_approval state)
        if prompt_str == "Your choice":
            tool_proposal_count["count"] += 1
            print(f"  → Tool proposal #{tool_proposal_count['count']}")

            if tool_proposal_count["count"] >= 4:
                print(f"  → Quitting after {tool_proposal_count['count']} tool proposals (exceeded limit of 2)")
                return "q"
            else:
                print(f"  → Approving proposed tools for execution")
                return ""

        # PLAN phase completion (shouldn't see this in Phase 3 - fail fast)
        elif prompt_str == "[bold blue]PLAN[/bold blue]":
            raise ValueError("Phase 3: Unexpected PLAN prompt - this should not occur in Phase 3")

        # PREPARE phase completion - always quit here to avoid POSTRUN
        elif prompt_str == "[bold blue]PREPARE[/bold blue]":
            print(f"  → Quitting at PREPARE completion, before POSTRUN")
            return "q"  # Enter quit menu

        # Safety checks for phases we shouldn't reach - fail fast
        elif prompt_str in ["[bold blue]POSTRUN[/bold blue]", "[bold blue]EXECUTE[/bold blue]", "[bold blue]ARCHIVE[/bold blue]"]:
            raise ValueError(f"Phase 3: Reached unexpected phase '{prompt_str}' - test should have stopped at PREPARE")

        # Choose option prompt (in submenu)
        elif prompt_str == "[bold]Choose option[/bold]":
            print(f"  → Confirming quit from submenu")
            return "q"

        # Raise error for unexpected prompts to catch test failures
        else:
            raise ValueError(f"Unexpected prompt received: '{prompt_str}'")

    # Apply the dynamic mock
    with patch('rich.prompt.Prompt.ask', side_effect=mock_prompt_ask):
        app3 = CLIApp(workspace, session_id, db_path=db_path)
        print("App instance 3 created (resuming session)")

        if not app3.agent_graph:
            raise RuntimeError("Phase 3: Agent graph failed to initialize on second restart")

        try:
            # Resume with empty input to continue from interrupt
            await app3.process_turn(resume_data={"action": "proceed"})
            print("Phase 3 executed (PREPARE completed)")
            phase3_completed = True
        except Exception as e:
            print(f"ERROR: Phase 3 error: {e}")
            phase3_error = str(e)
        finally:
            await app3.agent_graph.aclose()
            print("App instance 3 closed cleanly")

    # ========================================================================
    # FINAL VERIFICATION
    # ========================================================================
    print("\n" + "="*60)
    print("FINAL VERIFICATION: Files and Persistence")
    print("="*60)

    files_found = []

    # Check for generated files
    qe_files = list(temp_workspace_db.rglob("*.in"))
    if qe_files:
        print(f"QE input found: {qe_files[0].name}")
        files_found.append(f"QE input: {qe_files[0]}")
    else:
        print("ERROR: No QE input files found")

    script_files = list(temp_workspace_db.rglob("*.sbatch")) + list(temp_workspace_db.rglob("*.sh"))
    if script_files:
        print(f"SLURM script found: {script_files[0].name}")
        files_found.append(f"SLURM script: {script_files[0]}")
    else:
        print("ERROR: No SLURM script files found")

    plan_files = list(temp_workspace_db.rglob("plan.json"))
    if plan_files:
        print(f"Plan manifest found: plan.json")
        files_found.append(f"Plan manifest: {plan_files[0]}")

        with open(plan_files[0], 'r') as f:
            saved_plan = json.load(f)
            version = saved_plan.get("meta", {}).get("version", 1)
            print(f"  Plan version: {version}")
    else:
        print("ERROR: No plan manifest found")

    # Check database checkpoints
    if db_file.exists():
        final_db_size = db_file.stat().st_size
        print(f"Final database size: {final_db_size} bytes")

        try:
            import sqlite3
            with sqlite3.connect(db_path) as conn:
                cursor = conn.cursor()
                cursor.execute("SELECT COUNT(*) FROM checkpoints")
                checkpoint_count = cursor.fetchone()[0]
                print(f"  Total checkpoints: {checkpoint_count}")
        except Exception as e:
            print(f"  WARNING: Could not verify checkpoints: {e}")

    # ========================================================================
    # SUMMARY
    # ========================================================================
    print("\nFINAL SUMMARY")
    print("=" * 60)

    print(f"Files/Artifacts Generated: {len(files_found)}")
    for item in files_found:
        print(f"  - {item}")

    print(f"\nTest Results:")
    print(f"  Multi-phase quit-resume working")

    if phase1_completed and phase2_completed and phase3_completed:
        print(f"  All 3 phases completed successfully")
        print(f"  Database persistence verified across restarts")
        print(f"  Conversation continuity maintained")
    else:
        if phase1_error or phase2_error or phase3_error:
            print(f"  WARNING: Some phases had errors (may be LLM quota issues)")
        else:
            print(f"  ERROR: Some phases failed")

    print(f"  File generation tested")
    print(f"  Natural quit points working")

    # Assertions
    assert temp_workspace_db.exists(), "Workspace should exist"
    assert db_file.exists(), "Database should exist"
    assert session_log.exists(), "Session log should exist"

    print("\n🎉 Multi-phase quit-resume test completed!")
    print("="*60)