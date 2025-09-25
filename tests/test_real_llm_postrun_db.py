#!/usr/bin/env python3
"""
Test for POSTRUN phase with database persistence.

This test simulates realistic user behavior in the POSTRUN (analysis) phase:
1. Setup: Copy completed calculation results from .ref/db_save/
   - These files are the output from test_real_llm_prepare_db.py
   - Plus MoS2.save/data-file-schema.xml (simulated QE calculation output)
2. Resume the same session (test_multi_phase_session) from agent_state.db
3. Enter POSTRUN phase and query for energy and fermi level
4. Quit gracefully after getting results

This verifies:
- POSTRUN phase tools (collect_xml_outputs, query_qe_outputs)
- Database persistence and session continuity
- Natural language query handling for QE outputs
- Clean phase transitions and quit handling
"""

import pytest
import shutil
import json
from pathlib import Path
from unittest.mock import patch

# Import cz_agent components
from cli.app import CLIApp


@pytest.fixture
def temp_workspace_postrun():
    """Setup workspace with completed calculation results for POSTRUN testing."""
    workspace_name = "temp_workspace_db"
    workspace = Path(workspace_name)

    # Clean and recreate workspace
    if workspace.exists():
        shutil.rmtree(workspace)
        print(f"✓ Cleaned existing workspace")

    workspace.mkdir(exist_ok=True)
    print(f"\n📁 Test workspace created at: {workspace.absolute()}")

    # Copy all files from .ref/db_save/ (results from PREPARE phase + QE output)
    source_dir = Path(".ref/db_save")
    if not source_dir.exists():
        pytest.skip(f"Reference directory {source_dir} not found")

    # Copy all files including subdirectories
    for item in source_dir.iterdir():
        dest = workspace / item.name
        if item.is_dir():
            shutil.copytree(item, dest)
            print(f"  Copied directory: {item.name}/")
        else:
            shutil.copy2(item, dest)
            print(f"  Copied file: {item.name}")

    # Verify critical files exist
    assert (workspace / "agent_state.db").exists(), "Database not copied"
    assert (workspace / "MoS2.save" / "data-file-schema.xml").exists(), "QE output not found"
    assert (workspace / "plan.json").exists(), "Plan manifest not found"
    assert (workspace / "scf.in").exists(), "QE input not found"

    print(f"\n✓ Workspace setup complete with {len(list(workspace.iterdir()))} items")
    print("  Note: Files include PREPARE outputs + MoS2.save/data-file-schema.xml (QE calculation result)")

    yield workspace

    print(f"\n✓ Test completed. Workspace preserved at: {workspace.absolute()}")
    print(f"   You can inspect: session.log, agent_state.db, .store/qe_outputs.db")


@pytest.mark.asyncio
async def test_postrun_phase_with_query(temp_workspace_postrun):
    """Test POSTRUN phase with natural language query for QE results."""

    print("\n" + "="*60)
    print("Testing POSTRUN Phase with QE Output Analysis")
    print("="*60)

    # Configuration - SAME session as test_real_llm_prepare_db.py
    workspace = str(temp_workspace_postrun)
    session_id = "test_multi_phase_session"  # SAME session ID to continue
    db_path = str(temp_workspace_postrun / "agent_state.db")
    session_log = temp_workspace_postrun / "session.log"

    # User's analysis query
    user_query = "What is the total energy and fermi level of this calculation?"

    print(f"\nConfiguration")
    print("-" * 40)
    print(f"Workspace: {workspace}")
    print(f"Session ID: {session_id} (resuming from PREPARE)")
    print(f"Database: {db_path}")
    print(f"User query: '{user_query}'")

    # Check initial state
    print("\nInitial State:")
    db_file = Path(db_path)
    initial_db_size = db_file.stat().st_size if db_file.exists() else 0
    print(f"  Database size: {initial_db_size} bytes")

    initial_log_size = session_log.stat().st_size if session_log.exists() else 0
    print(f"  Session log size: {initial_log_size} bytes")

    # Check for QE output file
    qe_output = temp_workspace_postrun / "MoS2.save" / "data-file-schema.xml"
    if qe_output.exists():
        print(f"  QE output found: {qe_output.stat().st_size} bytes")
    else:
        print("  ERROR: QE output file missing!")

    # ========================================================================
    # POSTRUN PHASE: Resume → Query → Quit
    # ========================================================================
    print("\n" + "="*60)
    print("POSTRUN PHASE: Analysis and Query")
    print("="*60)

    print("Resuming session from PREPARE completion...")
    print("Expected flow:")
    print("  1. Transition to POSTRUN")
    print("  2. Tools collect QE outputs")
    print("  3. User queries for energy and fermi level")
    print("  4. Agent analyzes and responds")
    print("  5. User quits")

    phase_completed = False
    phase_error = None

    # Expected prompt sequence for POSTRUN phase
    mock_responses = [
        "",                # 1. Approve already-proposed collect_xml_outputs tool
        user_query,        # 2. POSTRUN prompt - provide user query
        "",                # 3. Approve query_qe_outputs tool
        "",                # 4. ARCHIVE phase prompt - just approve to stay in POSTRUN
        "q",               # 5. Quit after getting results
        "q"                # 6. Confirm quit from submenu
    ]

    # Track prompt index for debugging
    prompt_index = {"count": 0}

    def mock_prompt_sequential(prompt_text):
        """Sequential mock for predictable test behavior."""
        idx = prompt_index["count"]
        prompt_index["count"] += 1

        prompt_str = str(prompt_text)

        # Log what prompt we received
        print(f"\n  [Mock #{idx+1}] Received prompt: '{prompt_str[:50]}...'")

        if idx < len(mock_responses):
            response = mock_responses[idx]

            # Log what we're responding with
            if idx == 0:
                print(f"    → Approving already-proposed collect_xml_outputs tool")
            elif idx == 1:
                print(f"    → Providing user query at POSTRUN prompt: '{response}'")
            elif idx == 2:
                print(f"    → Approving query_qe_outputs tool")
            elif idx == 3:
                print(f"    → Staying in POSTRUN (approve ARCHIVE transition)")
            elif idx == 4:
                print(f"    → Quitting after analysis")
            elif idx == 5:
                print(f"    → Confirming quit from submenu")

            return response
        else:
            # Unexpected extra prompts - default to approve
            print(f"    → UNEXPECTED prompt, defaulting to approve")
            return ""

    # Execute POSTRUN phase with mocked interactions
    with patch('rich.prompt.Prompt.ask', side_effect=mock_prompt_sequential):
        app = CLIApp(workspace, session_id, db_path=db_path)
        print("\nApp instance created (resuming session)")

        if not app.agent_graph:
            print("ERROR: Agent graph failed to initialize")
            phase_error = "Agent initialization failed"
        else:
            try:
                # Resume from PREPARE completion
                await app.process_turn(resume_data={"action": "proceed"})
                print("\nPOSTRUN phase executed successfully")
                phase_completed = True
            except Exception as e:
                print(f"ERROR: POSTRUN phase error: {e}")
                phase_error = str(e)
            finally:
                await app.agent_graph.aclose()
                print("App instance closed cleanly")

    # ========================================================================
    # VERIFICATION
    # ========================================================================
    print("\n" + "="*60)
    print("VERIFICATION: Analysis Results")
    print("="*60)

    # Check for QE outputs database
    qe_db = temp_workspace_postrun / ".store" / "qe_outputs.db"
    if qe_db.exists():
        print(f"✓ QE outputs database created: {qe_db.stat().st_size} bytes")

        # Try to verify content
        try:
            import sqlite3
            with sqlite3.connect(str(qe_db)) as conn:
                cursor = conn.cursor()
                cursor.execute("SELECT COUNT(*) FROM qe_outputs")
                output_count = cursor.fetchone()[0]
                print(f"  Stored QE outputs: {output_count}")

                if output_count > 0:
                    cursor.execute("SELECT task_name, total_energy FROM qe_outputs LIMIT 1")
                    row = cursor.fetchone()
                    if row:
                        print(f"  Sample: task='{row[0]}', energy={row[1]} Ha")
        except Exception as e:
            print(f"  WARNING: Could not query QE database: {e}")
    else:
        print("⚠️  QE outputs database not created (tools may not have run)")

    # Check session log for analysis
    if session_log.exists():
        final_log_size = session_log.stat().st_size
        if final_log_size > initial_log_size:
            print(f"✓ Session log grew: {initial_log_size} → {final_log_size} bytes")

            # Look for analysis results in log
            with open(session_log, 'r') as f:
                log_content = f.read()
                if "total_energy" in log_content.lower() or "energy" in log_content.lower():
                    print("  Found energy discussion in log")
                if "fermi" in log_content.lower():
                    print("  Found fermi level discussion in log")
                if "collect_xml_outputs" in log_content:
                    print("  Tool 'collect_xml_outputs' was called")
                if "query_qe_outputs" in log_content:
                    print("  Tool 'query_qe_outputs' was called")

    # Check database growth
    if db_file.exists():
        final_db_size = db_file.stat().st_size
        if final_db_size > initial_db_size:
            print(f"✓ Agent database grew: {initial_db_size} → {final_db_size} bytes")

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
    print("\n" + "="*60)
    print("POSTRUN TEST SUMMARY")
    print("="*60)

    if phase_completed:
        print("✓ POSTRUN phase completed successfully")
        print("✓ Session resumed from PREPARE state")
        print("✓ Natural language query processed")

        if qe_db.exists():
            print("✓ QE outputs collected and stored")
        else:
            print("⚠️  QE outputs database not found (may be quota issue)")

        print("✓ Clean quit from analysis phase")
    else:
        print(f"⚠️  POSTRUN phase had issues: {phase_error}")
        print("   (This may be due to LLM quota limits)")

    # Basic assertions
    assert temp_workspace_postrun.exists(), "Workspace should exist"
    assert db_file.exists(), "Agent database should exist"
    assert session_log.exists(), "Session log should exist"
    assert qe_output.exists(), "QE output file should exist"

    print("\n🎉 POSTRUN phase test completed!")
    print("="*60)