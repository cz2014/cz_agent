#!/usr/bin/env python3
"""
Integration test for agent RAG workflow through PlanNode.

Tests the complete RAG retrieval flow:
1. User query triggers router decision="query"
2. RAG retrieval executes (FAISS + evidence gate)
3. Evidence summaries generated and injected into context
4. Plan generation proceeds with RAG context

All events logged to session.log for inspection.
"""

import pytest
from pathlib import Path
from unittest.mock import patch
import shutil
import yaml
import os

from cli.app import CLIApp


@pytest.fixture(scope="session", autouse=True)
def cleanup_before_session():
    """Clean .store directory once before all tests in the session.

    This ensures a fresh start for the test session while allowing
    the FAISS index to be reused across individual tests.
    """
    temp_dir = Path("./temp_workspace").resolve()
    store_dir = temp_dir / ".store"
    if store_dir.exists():
        shutil.rmtree(store_dir)


@pytest.fixture
def temp_workspace():
    """Create temporary workspace for testing.

    Note: Does NOT clean .store directory between tests to allow
    FAISS index reuse. Cleanup happens once per session via
    cleanup_before_session fixture.
    """
    temp_dir = Path("./temp_workspace").resolve()
    temp_dir.mkdir(parents=True, exist_ok=True)

    # Clean artifacts but keep .store for FAISS index reuse
    artifacts = [
        temp_dir / "plan.json",
        temp_dir / "session.log",
        temp_dir / "agent_state.db"
    ]
    for artifact in artifacts:
        if artifact.exists():
            artifact.unlink()

    # Create test-specific llm_config.yaml with custom reference_docs
    profiles_dir = temp_dir / "profiles"
    profiles_dir.mkdir(exist_ok=True)

    # Load main config
    main_config_path = Path("./profiles/llm_config.yaml")
    with open(main_config_path, 'r') as f:
        config = yaml.safe_load(f)

    # Modify reference_docs section
    if 'rag' not in config:
        config['rag'] = {}

    # Get absolute path for PDF file (relative to project root)
    project_root = Path(__file__).parent.parent.resolve()
    pdf_path = str(project_root / ".ref" / "Brumme_2024.pdf")

    config['rag']['reference_docs'] = [
        {
            "name": "QE Input Documentation",
            "type": "url",
            "url": "https://www.quantum-espresso.org/Doc/INPUT_PW.html",
            "description": "Technical details about QE pw.x input parameters; no material-specific paramters."
        },
        {
            "name": "Brumme 2024 Paper",
            "type": "pdf",
            "path": pdf_path,
            "description": "An example of ZrNCl with details for gated DFT calculations, use it only for gated DFT parameters settings."
        }
    ]

    # Write test-specific config
    test_config_path = profiles_dir / "llm_config.yaml"
    with open(test_config_path, 'w') as f:
        yaml.dump(config, f, default_flow_style=False, sort_keys=False)

    yield str(temp_dir)
    # Keep directory after test for inspection


@pytest.mark.asyncio
async def test_agent_rag_query_and_evidence_review(temp_workspace):
    """Test RAG retrieval through agent workflow (PlanNode routing).

    Flow:
    1. User query triggers router decision="query"
    2. RAG retrieval + evidence gate executes
    3. Evidence review interrupt (user proceeds)
    4. Plan generation with RAG context
    """
    # Skip if no API key
    import os
    if not os.environ.get('EMBEDDING_API_KEY'):
        pytest.skip("EMBEDDING_API_KEY not set")

    workspace = str(temp_workspace)
    session_id = "test_rag_session"
    db_path = str(Path(temp_workspace) / "agent_state.db")
    session_log = Path(temp_workspace) / "session.log"

    # Query designed to trigger router decision="query" for RAG retrieval
    # Contains: reference to QE parameter ('gate'), request for documentation lookup,
    # and complex technical question requiring external knowledge
    user_query = "I want to calculate a charged MoS2 monolayer in a gated DFT scheme. Related QE parameters is 'gate', find all related parameters, find how to arrange the relative positions of gate, barrier and 2D materials in the references. The total charge of MoS2 is -0.1e, use the structure file in './MoS2.cif', no relaxation, and use the PPs is under './'"

    # Change to temp_workspace to make config loader find temp_workspace/profiles/llm_config.yaml
    original_cwd = os.getcwd()
    try:
        os.chdir(temp_workspace)

        # Mock user responses:
        # 1. Evidence review: proceed (enter key)
        # 2. Phase transition: quit (interrupt + submenu)
        with patch('rich.prompt.Prompt.ask', side_effect=[
            "Select reasonable values for the rest of calculation parameters. Generate the plan.",  # refine with feedback
            "q", "q"  # Quit after plan generation (interrupt + submenu)
        ]):
            app = CLIApp(workspace, session_id, db_path=db_path)

            if app.agent_graph:
                try:
                    await app.process_turn(user_input=user_query)
                finally:
                    await app.agent_graph.aclose()
    finally:
        # Restore original working directory
        os.chdir(original_cwd)

    verification_results = []

    # 1. Check FAISS index exists
    faiss_index_path = Path(workspace) / ".store" / "faiss_index"
    if faiss_index_path.exists():
        verification_results.append("faiss_index_exists")

    # 2. Check evidence database
    from mcp_tools.store import EvidenceStore
    evidence_store = EvidenceStore(workspace)

    # Query for any evidence records
    try:
        all_evidence = evidence_store.query_evidence()
        if all_evidence:
            verification_results.append("evidence_stored")

            # Check for per-chunk summaries
            has_summaries = all(record.get('summary_text') for record in all_evidence)
            if has_summaries:
                verification_results.append("per_chunk_summaries")

            # Get collective summary for first run_id
            run_ids = list(set(record.get('run_id') for record in all_evidence))
            if run_ids:
                collective = evidence_store.get_collective_summary(run_ids[0])
                if collective:
                    verification_results.append("collective_summary")
    except Exception:
        pass

    # 3. Check session.log for RAG events
    if session_log.exists():
        log_content = session_log.read_text()

        if "Router analysis: decision=ask_references" in log_content or "Router decision: ask_references" in log_content:
            verification_results.append("router_ask_references")

        if "RAG retrieval" in log_content or "Evidence gate" in log_content or "[RAG]" in log_content:
            verification_results.append("rag_events_logged")

        if "Retrieved Documentation Summary" in log_content or "Retrieved" in log_content:
            verification_results.append("summary_in_context")

    # 4. Check plan.json exists (if workflow completed)
    plan_path = Path(workspace) / "plan.json"
    if plan_path.exists():
        verification_results.append("plan_created")

    # Write comprehensive report to workspace
    report_path = Path(workspace) / "report.txt"
    with open(report_path, 'w') as f:
        f.write("RAG Workflow Integration Test Report\n")
        f.write("=" * 60 + "\n\n")

        f.write("Test: test_agent_rag_query_and_evidence_review\n")
        f.write(f"Workspace: {workspace}\n")
        f.write(f"Session ID: {session_id}\n\n")

        f.write("USER QUERY\n")
        f.write("-" * 60 + "\n")
        f.write(f"{user_query}\n\n")

        f.write("VERIFICATION RESULTS\n")
        f.write("-" * 60 + "\n")
        f.write(f"Checks passed: {len(verification_results)}\n")
        for result in verification_results:
            f.write(f"  - {result}\n")
        f.write("\n")

        f.write("FAISS INDEX\n")
        f.write("-" * 60 + "\n")
        f.write(f"Path: {faiss_index_path}\n")
        f.write(f"Exists: {faiss_index_path.exists()}\n\n")

        f.write("EVIDENCE DATABASE\n")
        f.write("-" * 60 + "\n")
        try:
            all_evidence = evidence_store.query_evidence()
            f.write(f"Total evidence records: {len(all_evidence) if all_evidence else 0}\n")
            if all_evidence:
                run_ids = list(set(record.get('run_id') for record in all_evidence))
                f.write(f"Run IDs: {run_ids}\n")
                f.write(f"Has per-chunk summaries: {all(record.get('summary_text') for record in all_evidence)}\n")

                for run_id in run_ids:
                    collective = evidence_store.get_collective_summary(run_id)
                    if collective:
                        f.write(f"\nCollective summary for {run_id}:\n")
                        f.write(f"  {collective[:200]}...\n" if len(collective) > 200 else f"  {collective}\n")
        except Exception as e:
            f.write(f"Error querying evidence: {e}\n")
        f.write("\n")

        f.write("SESSION LOG EXCERPTS\n")
        f.write("-" * 60 + "\n")
        if session_log.exists():
            log_content = session_log.read_text()

            # Extract router decision
            for line in log_content.split('\n'):
                if 'Router' in line and 'decision' in line:
                    f.write(f"Router: {line}\n")

            # Extract RAG events
            for line in log_content.split('\n'):
                if 'RAG' in line or 'Evidence' in line or 'Retrieved Documentation' in line:
                    f.write(f"{line}\n")
        else:
            f.write("Session log not found\n")
        f.write("\n")

        f.write("PLAN OUTPUT\n")
        f.write("-" * 60 + "\n")
        if plan_path.exists():
            import json
            with open(plan_path, 'r') as pf:
                plan_data = json.load(pf)
                f.write(f"Plan exists: True\n")
                f.write(f"Materials: {len(plan_data.get('materials', []))}\n")
                # New schema: ComputationalPlan with immediate_task and deferred_tasks
                has_immediate = 'immediate_task' in plan_data
                deferred_count = len(plan_data.get('deferred_tasks', []))
                f.write(f"Immediate task: {plan_data.get('immediate_task', {}).get('id', 'N/A') if has_immediate else 'N/A'}\n")
                f.write(f"Deferred tasks: {deferred_count}\n")
        else:
            f.write("Plan not generated\n")
        f.write("\n")

        f.write("ASSERTIONS\n")
        f.write("-" * 60 + "\n")
        f.write("Expected to pass:\n")
        f.write("  - Workspace exists\n")
        f.write("  - FAISS index created\n")
        f.write("  - Evidence stored in database\n")
        f.write("  - Collective summary exists\n")
        f.write("  - Router decided 'ask_references'\n")

    print(f"Report written to: {report_path}")

    # Assertions
    assert Path(temp_workspace).exists(), "Workspace should exist"
    assert faiss_index_path.exists(), "FAISS index should be created"
    assert "evidence_stored" in verification_results, "Evidence should be stored in database"
    assert "collective_summary" in verification_results, "Collective summary should exist"
    assert "router_ask_references" in verification_results, "Router should decide 'ask_references'"
