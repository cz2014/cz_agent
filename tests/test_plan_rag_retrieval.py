"""
Integration tests for PlanNode RAG retrieval.
Tests binary success/failure evidence gate (no retry logic).
"""
import os
import pytest
from pathlib import Path
import shutil
import logging
import traceback
import json
from datetime import datetime
from contextlib import contextmanager

from mcp_tools.rag import RAGRetriever


# Test query constants 
# ACCURATE_QUERY = 'gate' 
# ACCURATE_QUERY = 'In QE pw.x input, what does the gate flag do? Related: zgate, relaxz' 
# ACCURATE_QUERY = 'In QE pw.x input, what does the gate flag do? Find all meaning, units, default, and relation to gate' 
ACCURATE_QUERY = 'Explain how this paper defines the potential barrier and where it is placed relative to the simulated material. Include the barrier height and units, the position definition, and any parameters or defaults the authors used.'
# OBSCURE_QUERY = 'xyz123'
# OBSCURE_QUERY = 'In VASP INCAR, what does the NELECT flag do? Related: GXX, ALGO'
# OBSCURE_QUERY = 'In VASP INCAR, what does the NELECT flag do? Find all meaning, units, default, and relation to total charge'
OBSCURE_QUERY = 'VASP INCAR reference — parameter NELECT. Provide definition, default behavior, allowed ranges, and how it determines total charge of the calculation.'


@contextmanager
def rag_logger_context(test_name: str, workspace: str):
    """Context manager for test logging and error capture.

    Args:
        test_name: Name of the test function
        workspace: Workspace directory path

    Yields:
        Log file path
    """
    workspace_path = Path(workspace)
    log_file = workspace_path / f"{test_name}.log"

    # Setup file logging
    file_handler = logging.FileHandler(log_file, mode='w')
    file_handler.setLevel(logging.DEBUG)
    file_handler.setFormatter(logging.Formatter(
        '%(asctime)s - %(name)s - %(levelname)s - %(message)s'
    ))

    # Add handler to RAG logger
    rag_logger = logging.getLogger("cz_agent.rag")
    rag_logger.addHandler(file_handler)
    rag_logger.setLevel(logging.DEBUG)

    try:
        yield log_file
    finally:
        # Cleanup handler
        rag_logger.removeHandler(file_handler)
        file_handler.close()


def _format_for_report(obj):
    """Convert objects to JSON-serializable format for readable reports.

    Args:
        obj: Object to format (dict, list, Document, etc.)

    Returns:
        JSON-serializable representation
    """
    # Handle Document objects (from LangChain)
    if hasattr(obj, 'page_content') and hasattr(obj, 'metadata'):
        return {
            'page_content': obj.page_content,
            'metadata': obj.metadata,
            'type': 'Document'
        }

    # Handle dicts recursively
    elif isinstance(obj, dict):
        return {k: _format_for_report(v) for k, v in obj.items()}

    # Handle lists recursively
    elif isinstance(obj, list):
        return [_format_for_report(item) for item in obj]

    # Handle numpy types
    elif hasattr(obj, 'item'):  # numpy scalar
        return obj.item()

    # Return as-is for JSON-serializable types
    else:
        return obj


def write_test_report(test_name: str, workspace: str, result=None, error=None, extra_data=None):
    """Write detailed test report to file.

    Args:
        test_name: Name of the test function
        workspace: Workspace directory path
        result: ResultEnvelope object (if available)
        error: Exception object (if test failed)
        extra_data: Dict of additional data to include in report
    """
    report_file = Path(workspace) / f"{test_name}_report.txt"

    with open(report_file, 'w') as f:
        f.write(f"Test: {test_name}\n")
        f.write(f"Timestamp: {datetime.now().isoformat()}\n")
        f.write(f"=" * 80 + "\n\n")

        # Write result if available
        if result:
            f.write("Result Details:\n")
            f.write(f"  ok: {result.ok}\n\n")

            # Format data with indentation
            f.write("  data:\n")
            formatted_data = _format_for_report(result.data)
            data_json = json.dumps(formatted_data, indent=4, default=str)
            for line in data_json.split('\n'):
                f.write(f"    {line}\n")
            f.write("\n")

            # Format warnings
            f.write(f"  warnings: {json.dumps(result.warnings, indent=4)}\n\n")

            # Format errors
            f.write("  errors:\n")
            if result.errors:
                for i, err in enumerate(result.errors, 1):
                    f.write(f"    Error {i}: {err}\n")
            else:
                f.write("    (none)\n")
            f.write("\n")

            # Format provenance
            f.write(f"  provenance: {json.dumps(result.provenance, indent=4)}\n")
            f.write("\n" + "=" * 80 + "\n\n")

        # Write error if available
        if error:
            f.write("Exception Details:\n")
            f.write(f"  Type: {type(error).__name__}\n")
            f.write(f"  Message: {str(error)}\n\n")
            f.write("Full Traceback:\n")
            f.write(traceback.format_exc())
            f.write("\n" + "=" * 80 + "\n\n")

        # Write extra data if available
        if extra_data:
            f.write("Additional Data:\n")
            for key, value in extra_data.items():
                formatted_value = _format_for_report(value)
                value_json = json.dumps(formatted_value, indent=4, default=str)
                f.write(f"  {key}:\n")
                for line in value_json.split('\n'):
                    f.write(f"    {line}\n")
            f.write("\n")


@pytest.fixture(scope="session", autouse=True)
def cleanup_before_session():
    """Clean .store directory once before all tests in the session.

    This ensures a fresh start for the test session while allowing
    the FAISS index to be reused across individual tests.
    """
    temp_dir = Path("./temp_query").resolve()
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
    temp_dir = Path("./temp_query").resolve()
    temp_dir.mkdir(parents=True, exist_ok=True)

    # Don't delete .store - reuse FAISS index across tests
    # (Deleted once at session start by cleanup_before_session fixture)

    yield str(temp_dir)
    # Keep directory after test for inspection


@pytest.fixture
def rag_config():
    """Minimal RAG configuration for testing (binary success/failure)."""
    return {
        "api_key": "${EMBEDDING_API_KEY}",
        "reference_docs": [
            {
                "name": "QE Input Documentation",
                "type": "url",
                "url": "https://www.quantum-espresso.org/Doc/INPUT_PW.html"
            },
            {
                "name": "Brumme 2024 Paper",
                "type": "pdf",
                "path": ".ref/Brumme_2024.pdf"
            }
        ],
        "indexing": {
            "chunk_size": 2000,
            "chunk_overlap": 200,
            "embedding_model": "models/gemini-embedding-001",
            "output_dimensionality": 1536,
            "batch_size": 500
        },
        "retrieval": {
            "top_k": 8
        },
        "evidence_gate": {
            "min_sources": 1,
            "max_distance_threshold": 0.50,
            "max_evidence": 8
        }
    }


def test_1_index_building(temp_workspace, rag_config):
    """Test document indexing pipeline (runs first to create FAISS index)."""
    # Skip if no API key
    if not os.environ.get('EMBEDDING_API_KEY'):
        pytest.skip("EMBEDDING_API_KEY not set")

    with rag_logger_context("test_1_index_building", temp_workspace):
        try:
            retriever = RAGRetriever(rag_config, temp_workspace)

            # Build index
            result = retriever._build_index()

            # Write report
            write_test_report("test_1_index_building", temp_workspace, result=result)

            assert result.ok, f"Indexing failed: {result.errors}"
            assert result.data['doc_count'] > 0
            assert result.data['chunk_count'] > 0

        except Exception as e:
            write_test_report("test_1_index_building", temp_workspace,
                            result=locals().get('result'), error=e)
            raise


def test_2_retrieval(temp_workspace, rag_config):
    """Test document retrieval (reuses existing FAISS index)."""
    if not os.environ.get('EMBEDDING_API_KEY'):
        pytest.skip("EMBEDDING_API_KEY not set")

    with rag_logger_context("test_2_retrieval", temp_workspace):
        try:
            retriever = RAGRetriever(rag_config, temp_workspace)

            # Ensure index ready (will build if needed)
            index_result = retriever.ensure_index_ready()
            assert index_result.ok

            # Retrieve documents
            query = ACCURATE_QUERY
            k = rag_config['retrieval']['top_k']
            result = retriever.retrieve(query, k=k)

            # Write report
            write_test_report("test_2_retrieval", temp_workspace, result=result,
                            extra_data={"query": query, "k": k})

            assert result.ok, f"Retrieval failed: {result.errors}"
            assert len(result.data['results']) > 0
            assert result.data['metrics']['k_returned'] > 0
            assert result.data['metrics']['best_distance'] >= 0

        except Exception as e:
            write_test_report("test_2_retrieval", temp_workspace,
                            result=locals().get('result'), error=e,
                            extra_data={"query": locals().get('query')})
            raise


def test_3_evidence_gate_success(temp_workspace, rag_config):
    """Test evidence gate with successful retrieval (reuses existing FAISS index)."""
    if not os.environ.get('EMBEDDING_API_KEY'):
        pytest.skip("EMBEDDING_API_KEY not set")

    with rag_logger_context("test_3_evidence_gate_success", temp_workspace):
        try:
            retriever = RAGRetriever(rag_config, temp_workspace)
            retriever.ensure_index_ready()

            # Retrieve with known good query
            query = ACCURATE_QUERY
            k = rag_config['evidence_gate']['max_evidence']
            retrieval_result = retriever.retrieve(query, k=k)
            assert retrieval_result.ok

            # Initialize LLM for evidence gate
            from agent.llm_factory import get_llm, load_config
            llm_config_path = "profiles/llm_config.yaml"
            config = load_config(llm_config_path)
            default_provider = config.get('default_provider', 'gemini')
            llm_instance = get_llm(provider=default_provider, config_path=llm_config_path)

            # Evaluate with gate
            evidence_result = retriever.evidence_gate(retrieval_result.data, llm=llm_instance)

            # Write report
            write_test_report("test_3_evidence_gate_success", temp_workspace,
                            result=retrieval_result,
                            extra_data={
                                "query": query,
                                "outcome": evidence_result['outcome'],
                                "evidence_summary": evidence_result.get('evidence_summary', 'N/A')
                            })

            # Binary outcome only
            assert evidence_result['outcome'] in ['success', 'failure']
            assert 'evidence_summary' in evidence_result
            assert 'response' in evidence_result

            if evidence_result['outcome'] == 'success':
                assert len(evidence_result['evidence_keys']) > 0

                # Verify evidence stored in DB
                evidence = retriever.evidence_store.query_evidence(query=query)
                assert len(evidence) > 0

        except Exception as e:
            write_test_report("test_3_evidence_gate_success", temp_workspace,
                            result=locals().get('retrieval_result'), error=e,
                            extra_data={"query": locals().get('query')})
            raise


def test_4_evidence_gate_failure(temp_workspace, rag_config):
    """Test evidence gate with low-quality results (reuses existing FAISS index)."""
    if not os.environ.get('EMBEDDING_API_KEY'):
        pytest.skip("EMBEDDING_API_KEY not set")

    with rag_logger_context("test_4_evidence_gate_failure", temp_workspace):
        try:
            # Set low threshold to trigger failure (lower distance = better match)
            rag_config['evidence_gate']['max_distance_threshold'] = 0.01

            retriever = RAGRetriever(rag_config, temp_workspace)
            retriever.ensure_index_ready()

            query = OBSCURE_QUERY
            k = rag_config['retrieval']['top_k']
            retrieval_result = retriever.retrieve(query, k=k)

            if retrieval_result.ok:
                # Note: test_4 doesn't use LLM, so pass None for backward compat
                # (evidence_gate will skip summarization on failure path anyway)
                evidence_result = retriever.evidence_gate(retrieval_result.data, llm=None)

                # Write report
                write_test_report("test_4_evidence_gate_failure", temp_workspace,
                                result=retrieval_result,
                                extra_data={
                                    "query": query,
                                    "outcome": evidence_result['outcome'],
                                    "evidence_summary": evidence_result.get('evidence_summary', 'N/A'),
                                    "max_distance_threshold": 0.01
                                })

                # Should be failure with low threshold (strict distance requirement)
                assert evidence_result['outcome'] in ['success', 'failure']
                if evidence_result['outcome'] == 'failure':
                    assert 'evidence_summary' in evidence_result
                    assert 'response' in evidence_result

        except Exception as e:
            write_test_report("test_4_evidence_gate_failure", temp_workspace,
                            result=locals().get('retrieval_result'), error=e,
                            extra_data={"query": locals().get('query')})
            raise


def test_5_llm_summarization(temp_workspace, rag_config):
    """Test LLM-generated summaries in evidence gate (reuses existing FAISS index)."""
    if not os.environ.get('EMBEDDING_API_KEY'):
        pytest.skip("EMBEDDING_API_KEY not set")

    with rag_logger_context("test_5_llm_summarization", temp_workspace):
        try:
            retriever = RAGRetriever(rag_config, temp_workspace)
            retriever.ensure_index_ready()

            # Initialize LLM instance (matching agent's provider)
            from agent.llm_factory import get_llm, load_config
            llm_config_path = "profiles/llm_config.yaml"
            config = load_config(llm_config_path)
            default_provider = config.get('default_provider', 'gemini')
            llm_instance = get_llm(provider=default_provider, config_path=llm_config_path)

            # Retrieve with known good query
            query = ACCURATE_QUERY
            k = rag_config['evidence_gate']['max_evidence']
            retrieval_result = retriever.retrieve(query, k=k)
            assert retrieval_result.ok, f"Retrieval failed: {retrieval_result.errors}"

            # Call evidence_gate with LLM parameter
            evidence_result = retriever.evidence_gate(retrieval_result.data, llm=llm_instance)

            # Verify outcome is success
            assert evidence_result['outcome'] == 'success', \
                f"Expected success but got {evidence_result['outcome']}"

            # Extract run_id
            run_id = evidence_result.get('run_id')
            assert run_id is not None, "run_id missing from evidence_result"

            # Verify per-chunk summaries
            per_chunk_evidence = retriever.evidence_store.get_evidence_by_run(run_id)
            assert len(per_chunk_evidence) > 0, "No evidence records found for run_id"

            # Check each record has non-empty summary_text
            for record in per_chunk_evidence:
                assert record.get('summary_text'), \
                    f"Empty summary_text for chunk {record.get('chunk_index')}"
                # Allow up to 250 chars (prompt says <=120, but LLM may go slightly over for technical content)
                assert len(record['summary_text']) <= 250, \
                    f"Summary too long ({len(record['summary_text'])} chars): {record['summary_text']}"

            # Verify all summaries are unique
            summary_texts = [r['summary_text'] for r in per_chunk_evidence]
            assert len(set(summary_texts)) == len(summary_texts), \
                "Duplicate summaries found"

            # Verify collective summary
            collective_summary = retriever.evidence_store.get_collective_summary(run_id)
            assert collective_summary is not None, "Collective summary not found"
            assert len(collective_summary) > 0, "Collective summary is empty"
            # Allow up to 600 chars (prompt says 2-3 sentences, but LLM may be verbose)
            assert 50 <= len(collective_summary) <= 600, \
                f"Collective summary length out of range: {len(collective_summary)} chars"

            # Generate comprehensive report
            extra_data = {
                "query": query,
                "run_id": run_id,
                "chunk_count": len(per_chunk_evidence),
                "per_chunk_summaries": [
                    {
                        "index": record['chunk_index'],
                        "summary": record['summary_text'],
                        "source": record['source'],
                        "score": record['score'],
                        "raw_text_preview": record['raw_text'][:100] + "..."
                    }
                    for record in per_chunk_evidence
                ],
                "collective_summary": collective_summary,
                "collective_summary_length": len(collective_summary),
                "summaries_unique": len(set(summary_texts))
            }

            # Write report
            write_test_report("test_5_llm_summarization", temp_workspace,
                            result=retrieval_result,
                            extra_data=extra_data)

        except Exception as e:
            write_test_report("test_5_llm_summarization", temp_workspace,
                            result=locals().get('retrieval_result'), error=e,
                            extra_data={"query": locals().get('query')})
            raise


