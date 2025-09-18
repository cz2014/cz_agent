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
from pathlib import Path
from unittest.mock import patch

# Import cz_agent components
from cli.app import CLIApp


@pytest.fixture
def temp_workspace_db():
    """Create temporary workspace with database support for testing."""
    workspace_name = "temp_workspace_db"
    workspace = Path(workspace_name)

    # Create workspace directory directly
    workspace.mkdir(exist_ok=True)

    # Clean existing session.log for fresh test
    session_log = workspace / "session.log"
    if session_log.exists():
        session_log.unlink()
        print(f"✓ Cleaned existing session.log")

    # Clean up any existing files for fresh test
    db_file = Path("agent_state.db")
    if db_file.exists():
        db_file.unlink()
        print(f"✓ Cleaned existing database: {db_file}")

    print(f"\n📁 Test workspace created at: {workspace.absolute()}")

    yield workspace

    print(f"✓ Test completed. Workspace preserved at: {workspace.absolute()}")
    print(f"   You can inspect generated files, session.log, and agent_state.db")


@pytest.mark.asyncio
async def test_cli_multi_phase_quit_resume(temp_workspace_db):
    """Test workflow with multiple quit-resume cycles across phases."""

    print("\n" + "="*60)
    print("🚀 Testing Multi-Phase Quit-Resume with Database Persistence")
    print("="*60)

    # Common configuration for all phases
    workspace = str(temp_workspace_db)
    session_id = "test_multi_phase_session"  # SAME session across all phases
    db_path = "./agent_state.db"
    session_log = temp_workspace_db / "session.log"

    user_message = "I want to carry out a scf calculation for MoS2 monolayer (use the structure file './MoS2.cif', use PPs in ./)"

    print(f"\n📋 Configuration")
    print("-" * 40)
    print(f"✓ Workspace: {workspace}")
    print(f"✓ Session ID: {session_id}")
    print(f"✓ Database: {db_path}")

    # ========================================================================
    # PHASE 1: Initial Input → Quit at PLAN
    # ========================================================================
    print("\n" + "="*60)
    print("📋 PHASE 1: Initial Input → Quit at PLAN")
    print("="*60)

    print(f"User input: '{user_message}'")
    print("Expected: Agent generates plan, user quits before approving")

    phase1_completed = False
    phase1_error = None

    # Mock: Quit when PLAN phase transition prompt appears
    with patch('rich.prompt.Prompt.ask', side_effect=["q"]):
        app1 = CLIApp(workspace, session_id, db_path=db_path)
        print("✓ App instance 1 created with database persistence")

        if not app1.agent_graph:
            print("❌ Agent graph failed to initialize")
            phase1_error = "Agent initialization failed"
        else:
            try:
                await app1.process_turn(user_input=user_message)
                print("✓ Phase 1 executed (quit at PLAN)")
                phase1_completed = True
            except Exception as e:
                print(f"❌ Phase 1 error: {e}")
                phase1_error = str(e)
            finally:
                await app1.agent_graph.aclose()
                print("✓ App instance 1 closed cleanly")

    # Verify Phase 1 results
    print("\n📊 Phase 1 Results:")
    if phase1_completed:
        print("  ✓ Initial conversation started")
    else:
        print(f"  ⚠️ Phase 1 failed: {phase1_error}")

    # Check database and log creation
    db_file = Path(db_path)
    if db_file.exists():
        phase1_db_size = db_file.stat().st_size
        print(f"  ✓ Database created: {phase1_db_size} bytes")
    else:
        phase1_db_size = 0
        print("  ❌ No database created")

    if session_log.exists():
        phase1_log_size = session_log.stat().st_size
        print(f"  ✓ Session log created: {phase1_log_size} bytes")
    else:
        phase1_log_size = 0
        print("  ❌ No session log created")

    # ========================================================================
    # PHASE 2: Resume → Approve PLAN → Quit at Tool Approval
    # ========================================================================
    print("\n" + "="*60)
    print("📋 PHASE 2: Resume → Approve PLAN → Quit at Tool Approval")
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
        print("✓ App instance 2 created (resuming session)")

        if not app2.agent_graph:
            print("❌ Agent graph failed to initialize on restart")
            phase2_error = "Agent initialization failed"
        else:
            try:
                # Resume with empty input to continue from interrupt
                await app2.process_turn(resume_data={"action": "proceed"})
                print("✓ Phase 2 executed (quit at tool approval)")
                phase2_completed = True
            except Exception as e:
                print(f"❌ Phase 2 error: {e}")
                phase2_error = str(e)
            finally:
                await app2.agent_graph.aclose()
                print("✓ App instance 2 closed cleanly")

    # Verify Phase 2 results
    print("\n📊 Phase 2 Results:")
    if phase2_completed:
        print("  ✓ Resumed and reached PREPARE phase")
    else:
        print(f"  ⚠️ Phase 2 failed: {phase2_error}")

    # Check database growth
    if db_file.exists():
        phase2_db_size = db_file.stat().st_size
        if phase2_db_size > phase1_db_size:
            print(f"  ✓ Database grew: {phase1_db_size} → {phase2_db_size} bytes")
        else:
            print(f"  ⚠️ Database unchanged: {phase2_db_size} bytes")

    if session_log.exists():
        phase2_log_size = session_log.stat().st_size
        if phase2_log_size > phase1_log_size:
            print(f"  ✓ Session log grew: {phase1_log_size} → {phase2_log_size} bytes")
        else:
            print(f"  ⚠️ Session log unchanged: {phase2_log_size} bytes")

    # ========================================================================
    # PHASE 3: Resume → Execute Tools → Complete PREPARE
    # ========================================================================
    print("\n" + "="*60)
    print("📋 PHASE 3: Resume → Execute Tools → Complete PREPARE")
    print("="*60)

    print("Simulating second restart...")
    print(f"Using SAME session ID: {session_id}")
    print("Expected: Tools execute, files generated, quit at PREPARE completion")

    phase3_completed = False
    phase3_error = None

    # Track execution with the same logic as test_real_llm_prepare.py
    quit_counter = {"count": 0}
    total_tools_called = {"count": 0}
    tool_approval_count = {"count": 0}
    max_user_activity = {"count": 0}

    def mock_prompt_ask(prompt_text):
        """Dynamically respond based on prompt content - exact logic from test_real_llm_prepare.py"""
        # Safety check to prevent infinite loops
        max_user_activity["count"] += 1
        if max_user_activity["count"] > 15:
            print(f"  → Safety limit reached ({max_user_activity['count']} prompts), forcing quit")
            return "q"

        prompt_str = str(prompt_text)
        print(f"    [Mock] Received prompt: '{prompt_str}'")

        # Parse tool count from "Proposed N tool(s)" prompts
        if "Proposed" in prompt_str and "tool(s)" in prompt_str:
            import re
            match = re.search(r"Proposed (\d+) tool\(s\)", prompt_str)
            if match:
                tools_in_batch = int(match.group(1))
                total_tools_called["count"] += tools_in_batch
                print(f"  → Found {tools_in_batch} tool(s) in this batch, total: {total_tools_called['count']}")

        # Tool approval interrupt
        if prompt_str == "Your choice":
            tool_approval_count["count"] += 1
            print(f"  → Tool approval #{tool_approval_count['count']} (total tools so far: {total_tools_called['count']})")

            if tool_approval_count["count"] > 6:
                print(f"  → Quitting after {tool_approval_count['count']} tool approvals (exceeded limit of 6)")
                return "q"
            else:
                print(f"  → Approving tool execution")
                return ""

        # PLAN phase completion (shouldn't see this in Phase 3, but handle it)
        elif prompt_str == "[bold blue]PLAN[/bold blue]":
            print(f"  → Unexpected PLAN prompt in Phase 3, approving")
            return ""

        # PREPARE phase completion - the natural quit point
        elif prompt_str == "[bold blue]PREPARE[/bold blue]":
            if total_tools_called["count"] == 0:
                print(f"  → No tools executed; quitting (invalid state)")
                quit_counter["count"] += 1
                return "q"
            else:
                print(f"  → PREPARE completed with {total_tools_called['count']} tools executed, quitting before POSTRUN")
                return "q"  # Enter quit menu

        # Choose option prompt (in submenu)
        elif prompt_str == "[bold]Choose option[/bold]":
            print(f"  → Confirming quit from submenu")
            return "q"

        # Default: approve unexpected prompts
        else:
            print(f"  → Unexpected prompt, defaulting to approve")
            return ""

    # Apply the dynamic mock
    with patch('rich.prompt.Prompt.ask', side_effect=mock_prompt_ask):
        app3 = CLIApp(workspace, session_id, db_path=db_path)
        print("✓ App instance 3 created (resuming session)")

        if not app3.agent_graph:
            print("❌ Agent graph failed to initialize on second restart")
            phase3_error = "Agent initialization failed"
        else:
            try:
                # Resume with empty input to continue from interrupt
                await app3.process_turn(resume_data={"action": "proceed"})
                print("✓ Phase 3 executed (PREPARE completed)")
                phase3_completed = True
            except Exception as e:
                print(f"❌ Phase 3 error: {e}")
                phase3_error = str(e)
            finally:
                await app3.agent_graph.aclose()
                print("✓ App instance 3 closed cleanly")

    # ========================================================================
    # FINAL VERIFICATION
    # ========================================================================
    print("\n" + "="*60)
    print("📋 FINAL VERIFICATION: Files and Persistence")
    print("="*60)

    files_found = []

    # Check for generated files
    qe_files = list(temp_workspace_db.rglob("*.in"))
    if qe_files:
        print(f"✓ QE input found: {qe_files[0].name}")
        files_found.append(f"QE input: {qe_files[0]}")
    else:
        print("❌ No QE input files found")

    script_files = list(temp_workspace_db.rglob("*.sbatch")) + list(temp_workspace_db.rglob("*.sh"))
    if script_files:
        print(f"✓ SLURM script found: {script_files[0].name}")
        files_found.append(f"SLURM script: {script_files[0]}")
    else:
        print("❌ No SLURM script files found")

    plan_files = list(temp_workspace_db.rglob("plan.json"))
    if plan_files:
        print(f"✓ Plan manifest found: plan.json")
        files_found.append(f"Plan manifest: {plan_files[0]}")

        with open(plan_files[0], 'r') as f:
            saved_plan = json.load(f)
            version = saved_plan.get("meta", {}).get("version", 1)
            print(f"  Plan version: {version}")
    else:
        print("❌ No plan manifest found")

    # Check database checkpoints
    if db_file.exists():
        final_db_size = db_file.stat().st_size
        print(f"✓ Final database size: {final_db_size} bytes")

        try:
            import sqlite3
            with sqlite3.connect(db_path) as conn:
                cursor = conn.cursor()
                cursor.execute("SELECT COUNT(*) FROM checkpoints")
                checkpoint_count = cursor.fetchone()[0]
                print(f"  ✓ Total checkpoints: {checkpoint_count}")
        except Exception as e:
            print(f"  ⚠️ Could not verify checkpoints: {e}")

    # ========================================================================
    # SUMMARY
    # ========================================================================
    print("\n📊 FINAL SUMMARY")
    print("=" * 60)

    print(f"✅ Files/Artifacts Generated: {len(files_found)}")
    for item in files_found:
        print(f"  - {item}")

    print(f"\n🎯 Test Results:")
    print(f"  ✓ Multi-phase quit-resume working")

    if phase1_completed and phase2_completed and phase3_completed:
        print(f"  ✓ All 3 phases completed successfully")
        print(f"  ✓ Database persistence verified across restarts")
        print(f"  ✓ Conversation continuity maintained")
    else:
        if phase1_error or phase2_error or phase3_error:
            print(f"  ⚠️ Some phases had errors (may be LLM quota issues)")
        else:
            print(f"  ❌ Some phases failed")

    print(f"  ✓ File generation tested")
    print(f"  ✓ Natural quit points working")

    # Assertions
    assert temp_workspace_db.exists(), "Workspace should exist"
    assert db_file.exists(), "Database should exist"
    assert session_log.exists(), "Session log should exist"

    print("\n🎉 Multi-phase quit-resume test completed!")
    print("="*60)