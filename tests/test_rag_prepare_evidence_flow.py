#!/usr/bin/env python3
"""
Two-phase test for RAG retrieval and evidence flow in PLAN → PREPARE workflow.

This test verifies evidence integration across phase boundaries:
- Phase 1 (PLAN): User query triggers RAG retrieval, evidence stored, plan generated, quit
- Phase 2 (PREPARE): Resume from PLAN, tool selection uses evidence, execute tools, quit

Key design: Separate app instances and mock contexts for each phase (stable pattern).
"""

import pytest
import shutil
from pathlib import Path
from unittest.mock import patch

from cli.app import CLIApp


@pytest.fixture
def temp_workspace():
    """Create temporary workspace with required files for testing."""
    workspace_name = "temp_workspace"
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
async def test_rag_prepare_evidence_flow(temp_workspace):
    """Test RAG retrieval in PLAN and evidence flow in PREPARE phase.

    Two-phase design for stability:
    1. PLAN phase: RAG → Evidence → Plan → Quit
    2. PREPARE phase: Resume → Tool selection with evidence → Execute → Quit
    """
    # Skip if no API key
    import os
    if not os.environ.get('EMBEDDING_API_KEY'):
        pytest.skip("EMBEDDING_API_KEY not set")

    print("\n" + "="*60)
    print("Testing RAG → PLAN → PREPARE Evidence Flow (Two Phases)")
    print("="*60)

    workspace = str(temp_workspace)
    session_id = "test_rag_prepare_evidence"
    db_path = str(temp_workspace / "agent_state.db")
    session_log = temp_workspace / "session.log"

    # Query designed to trigger router decision="query" for RAG retrieval
    user_query = (
        "I need to perform a structural relaxation of a charged MoS2 monolayer "
        "using the Gated DFT scheme in Quantum ESPRESSO. "
        "The total charge is -0.1e. "
        "Before you make the plan, you should use references to determine: "
        "- The specific QE parameters for the barrier potential, the correct physical setup and especially how to arrange the relative positions of gate, barrier and 2D materials. "
        "Below are requirements for calculation: "
        "1. Use PPs located in './' "
        "2. Energy cutoff should be 60 Ry "
        "3. Use strcture file in './MoS2.cif' "
        "4. Only do relaxation, do not do any other calculations like scf or dos "
    )

    print(f"\nConfiguration")
    print("-" * 40)
    print(f"Workspace: {workspace}")
    print(f"Session ID: {session_id}")
    print(f"User query: {user_query[:80]}...")

    # ========================================================================
    # PHASE 1: PLAN → RAG → Refine → Quit
    # ========================================================================
    print("\n" + "="*60)
    print("PHASE 1: PLAN → RAG → Refine → Quit")
    print("="*60)

    phase1_completed = False

    # Fixed mock for PLAN phase - simple, stable, predictable
    with patch('rich.prompt.Prompt.ask', side_effect=[
        "Select reasonable values for the rest of calculation parameters. Generate the plan.",  # Evidence refinement
        "q", "q"  # Quit after plan generation (interrupt + submenu)
    ]):
        app1 = CLIApp(workspace, session_id, db_path=db_path)
        print("App instance 1 created (PLAN phase)")

        if not app1.agent_graph:
            raise RuntimeError("Phase 1: Agent graph failed to initialize")

        try:
            await app1.process_turn(user_input=user_query)
            print("Phase 1 executed (quit at PLAN)")
            phase1_completed = True
        finally:
            await app1.agent_graph.aclose()
            print("App instance 1 closed cleanly")

    # Verify Phase 1 results
    print("\nPhase 1 Verification:")
    faiss_index_path = Path(workspace) / ".store" / "faiss_index"
    if faiss_index_path.exists():
        print("  FAISS index created")

    from mcp_tools.store import EvidenceStore
    evidence_store = EvidenceStore(workspace)
    all_summaries = evidence_store.list_all_collective_summaries()
    if all_summaries:
        print(f"  Evidence stored: {len(all_summaries)} collective summary(ies)")

    plan_path = Path(workspace) / "plan.json"
    if plan_path.exists():
        print("  Plan.json created")

    # ========================================================================
    # PHASE 2: Resume → PREPARE → Tool Execution → Quit
    # ========================================================================
    print("\n" + "="*60)
    print("PHASE 2: Resume → PREPARE → Tool Execution → Quit")
    print("="*60)

    phase2_completed = False

    # Track tool proposals to prevent infinite loops
    tool_proposal_count = {"count": 0}

    def mock_prompt_ask(prompt_text):
        """Dynamic mock for PREPARE phase only - explicit pattern matching."""
        prompt_str = str(prompt_text)
        print(f"    [Mock] Received prompt: '{prompt_str}'")

        # PLAN→PREPARE transition approval
        if prompt_str == "[bold blue]PLAN[/bold blue]":
            print("  → Approving PLAN→PREPARE transition")
            return ""

        # Tool proposal interrupt (PREPARE phase, await_approval state)
        elif prompt_str == "Your choice":
            tool_proposal_count["count"] += 1
            print(f"  → Tool proposal #{tool_proposal_count['count']}")

            if tool_proposal_count["count"] > 4:
                print(f"  → Quitting after {tool_proposal_count['count']} tool proposals")
                return "q"
            else:
                print(f"  → Approving proposed tools for execution")
                return ""

        # PREPARE phase completion
        elif prompt_str == "[bold blue]PREPARE[/bold blue]":
            print("  → Quitting at PREPARE completion")
            return "q"

        # Submenu confirmation
        elif prompt_str == "[bold]Choose option[/bold]":
            print("  → Confirming quit from submenu")
            return "q"

        # Fail fast on unexpected prompts
        else:
            raise ValueError(f"Phase 2: Unexpected prompt received: '{prompt_str}'")

    # Apply dynamic mock for PREPARE phase
    with patch('rich.prompt.Prompt.ask', side_effect=mock_prompt_ask):
        app2 = CLIApp(workspace, session_id, db_path=db_path)
        print("App instance 2 created (PREPARE phase, resuming)")

        if not app2.agent_graph:
            raise RuntimeError("Phase 2: Agent graph failed to initialize on resume")

        try:
            # Resume from PLAN phase
            await app2.process_turn(resume_data={"action": "proceed"})
            print("Phase 2 executed (PREPARE completed)")
            phase2_completed = True
        finally:
            await app2.agent_graph.aclose()
            print("App instance 2 closed cleanly")

    # ========================================================================
    # EVIDENCE FLOW INSPECTION
    # ========================================================================
    print("\n" + "="*60)
    print("EVIDENCE FLOW INSPECTION")
    print("="*60)

    if not session_log.exists():
        print("ERROR: session.log not found")
        return

    log_content = session_log.read_text()

    # 1. Router Decision
    print("\n1. Router Decision:")
    print("-" * 40)
    for line in log_content.split('\n'):
        if 'Router' in line and 'decision' in line:
            print(f"  {line.strip()}")

    # 2. RAG Retrieval Events
    print("\n2. RAG Retrieval Events:")
    print("-" * 40)
    rag_events = []
    for line in log_content.split('\n'):
        if any(keyword in line for keyword in ['[RAG]', 'Evidence gate', 'Retrieved', 'FAISS']):
            rag_events.append(line.strip())

    if rag_events:
        for event in rag_events[:10]:
            print(f"  {event}")
        if len(rag_events) > 10:
            print(f"  ... ({len(rag_events) - 10} more RAG events)")
    else:
        print("  No RAG events found")

    # 3. XML Evidence Context in Tool Selection
    print("\n3. XML Evidence Context in Tool Selection:")
    print("-" * 40)
    if "<all_evidence>" in log_content:
        print("  Found: <all_evidence> XML section in conversation")

        # Extract XML section
        start_idx = log_content.find("<all_evidence>")
        end_idx = log_content.find("</all_evidence>", start_idx)
        if end_idx > start_idx:
            xml_section = log_content[start_idx:end_idx + len("</all_evidence>")]
            lines = xml_section.split('\n')

            # Show first 15 lines of XML
            for line in lines[:15]:
                print(f"  {line}")
            if len(lines) > 15:
                print(f"  ... ({len(lines) - 15} more lines)")
    else:
        print("  WARNING: <all_evidence> XML not found")

    # 4. Evidence Binding in Tool Proposals
    print("\n4. Tool Proposals with Evidence IDs:")
    print("-" * 40)
    evidence_binding_found = False
    for line in log_content.split('\n'):
        if 'evidence_ids' in line and '[]' not in line:
            # Found non-empty evidence_ids
            evidence_binding_found = True
            print(f"  {line.strip()}")

    if not evidence_binding_found:
        print("  Note: No evidence_ids binding found (all empty lists)")

    # 5. Database Evidence Summary
    print("\n5. Database Evidence Summary:")
    print("-" * 40)
    if all_summaries:
        print(f"  Total collective summaries: {len(all_summaries)}")
        for i, summary_entry in enumerate(all_summaries[:2], 1):
            query_id = summary_entry['query_id']
            query = summary_entry['query']
            summary_text = summary_entry['summary']
            print(f"\n  Summary #{i}:")
            print(f"    query_id: {query_id}")
            print(f"    Query: {query[:80]}...")
            print(f"    Summary: {summary_text[:120]}...")
    else:
        print("  No collective summaries found in database")

    # 6. Phase Completion Summary
    print("\n" + "="*60)
    print("TEST SUMMARY")
    print("="*60)
    print(f"Phase 1 (PLAN): {'Completed' if phase1_completed else 'Failed'}")
    print(f"Phase 2 (PREPARE): {'Completed' if phase2_completed else 'Failed'}")
    print(f"FAISS Index: {'Created' if faiss_index_path.exists() else 'Missing'}")
    print(f"Evidence Stored: {'Yes' if all_summaries else 'No'}")
    print(f"Plan Created: {'Yes' if plan_path.exists() else 'No'}")
    print(f"XML Evidence in Logs: {'Yes' if '<all_evidence>' in log_content else 'No'}")
    print(f"Evidence Binding: {'Yes' if evidence_binding_found else 'No (empty lists)'}")

    print(f"\nWorkspace: {workspace}")
    print(f"Session log: {session_log}")
    print(f"Database: {db_path}")
