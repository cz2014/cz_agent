#!/usr/bin/env python3
"""
Test utilities for tests_fin package.

This module provides reusable helper functions for test setup and mocking.
"""

from pathlib import Path
import shutil


def mock_prompt_ask(tool_proposal_count: dict, max_tools: int = 4) -> callable:
    """Create a dynamic mock for PREPARE phase prompt responses.

    This mock handles three types of prompts during the PREPARE phase:
    1. Tool proposal approval: "Your choice"
    2. Phase completion: "[bold blue]PREPARE[/bold blue]"
    3. Submenu confirmation: "[bold]Choose option[/bold]"

    Args:
        tool_proposal_count: Dict with 'count' key to track tool proposals
                            across multiple calls (mutable state)
        max_tools: Maximum number of tool proposals to approve before quitting (default: 4)

    Returns:
        Callable that takes prompt_text and returns appropriate response

    Example:
        tool_count = {"count": 0}
        mock_fn = mock_prompt_ask(tool_count, max_tools=6)
        with patch('rich.prompt.Prompt.ask', side_effect=mock_fn):
            # Run test
    """
    def _mock_prompt_ask(prompt_text):
        """Dynamic mock for PREPARE phase - explicit pattern matching."""
        prompt_str = str(prompt_text)

        # Tool proposal interrupt (await_approval state)
        if prompt_str == "Your choice":
            tool_proposal_count["count"] += 1

            if tool_proposal_count["count"] > max_tools:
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

    return _mock_prompt_ask


def configure_references(workspace_path: str, reference: str) -> None:
    """Copy pre-built RAG reference configuration and index to workspace.

    This function copies llm_config.yaml and .store/ directory from a pre-built
    reference location to the test workspace, avoiding the need to rebuild
    FAISS indices during test execution.

    Args:
        workspace_path: Workspace directory where files will be copied
        reference: Reference type to use ('qe' or 'vasp')

    Raises:
        ValueError: If reference is not 'qe' or 'vasp'
        FileNotFoundError: If reference path, config, or .store directory not found

    Example:
        configure_references('temp_workspace_fin', 'qe')
        configure_references('temp_workspace_fin', 'vasp')
    """
    # Hardcoded reference paths
    reference_paths = {
        "qe": "/Users/cz/Work/cz_agent/.ref/QEPWinput",
        "vasp": "/Users/cz/Work/cz_agent/.ref/vaspwiki",
        "vasp_U": "/Users/cz/Work/cz_agent/.ref/vaspwiki_U",
        "vasp_sg": "/Users/cz/Work/cz_agent/.ref/vaspwiki_sg"
    }

    # Validate reference parameter
    if reference not in reference_paths:
        print(f"WARNING: Unknown reference type: {reference}. Supported: {list(reference_paths.keys())}. Skipping configuration.")
        return

    # Get paths
    ref_path = Path(reference_paths[reference])
    workspace = Path(workspace_path)

    # Validate source reference path exists
    if not ref_path.exists():
        raise FileNotFoundError(f"Reference path not found: {ref_path}")

    # Validate workspace exists
    if not workspace.exists():
        raise FileNotFoundError(f"Workspace not found: {workspace}")

    # Check for required source directories
    source_profiles = ref_path / 'profiles'
    source_store = ref_path / '.store'

    if not source_profiles.exists():
        raise FileNotFoundError(f"profiles directory not found in reference: {source_profiles}")

    if not source_store.exists():
        raise FileNotFoundError(f".store directory not found in reference: {source_store}")

    # Copy profiles directory to workspace
    dest_profiles = workspace / 'profiles'
    if dest_profiles.exists():
        shutil.rmtree(dest_profiles)  # Remove existing profiles if present
    shutil.copytree(source_profiles, dest_profiles)

    # Copy .store directory to workspace
    dest_store = workspace / '.store'
    if dest_store.exists():
        shutil.rmtree(dest_store)  # Remove existing .store if present
    shutil.copytree(source_store, dest_store)
