#!/usr/bin/env python3
"""
Test utilities for tests_fin package.

This module provides reusable helper functions for test setup and mocking.
"""

from pathlib import Path
import yaml


def mock_prompt_ask(tool_proposal_count: dict) -> callable:
    """Create a dynamic mock for PREPARE phase prompt responses.

    This mock handles three types of prompts during the PREPARE phase:
    1. Tool proposal approval: "Your choice"
    2. Phase completion: "[bold blue]PREPARE[/bold blue]"
    3. Submenu confirmation: "[bold]Choose option[/bold]"

    Args:
        tool_proposal_count: Dict with 'count' key to track tool proposals
                            across multiple calls (mutable state)

    Returns:
        Callable that takes prompt_text and returns appropriate response

    Example:
        tool_count = {"count": 0}
        mock_fn = mock_prompt_ask(tool_count)
        with patch('rich.prompt.Prompt.ask', side_effect=mock_fn):
            # Run test
    """
    def _mock_prompt_ask(prompt_text):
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

    return _mock_prompt_ask


def configure_llm_calculators(calculator_type: str, workspace_path: str, base_config_path: str = "profiles/llm_config.yaml") -> None:
    """Generate a calculator-specific llm_config.yaml in the workspace.

    This function creates a new llm_config.yaml in the workspace with the
    reference_docs section replaced to match the specified calculator type.

    Args:
        calculator_type: Calculator type to configure ('qe' or 'vasp')
        workspace_path: Workspace directory where new config will be written
        base_config_path: Path to base llm_config.yaml template (default: profiles/llm_config.yaml)

    Example:
        configure_llm_calculators('qe', workspace_path='temp_workspace_fin')
        configure_llm_calculators('vasp', workspace_path='temp_workspace_fin')
    """
    config_file = Path(base_config_path)
    workspace = Path(workspace_path)

    if not config_file.exists():
        raise FileNotFoundError(f"Base LLM config not found: {config_file}")

    if not workspace.exists():
        raise FileNotFoundError(f"Workspace not found: {workspace}")

    # Load base config as template
    with open(config_file, 'r') as f:
        config = yaml.safe_load(f)

    # Define reference_docs for each calculator type
    reference_docs_map = {
        'qe': [
            {
                'name': 'QE pw.x input documentation',
                'type': 'url',
                'url': 'https://www.quantum-espresso.org/Doc/INPUT_PW.html',
                'description': 'Technical details about QE pw.x input parameters; use when you need specific parameter definitions, data types, or allowed values.'
            }
        ],
        'vasp': [
            {
                'name': 'VASP INCAR documentation',
                'type': 'url',
                'url': 'https://www.vasp.at/wiki/index.php/Category:INCAR',
                'description': 'Technical details about VASP INCAR parameters; use when you need specific parameter definitions, data types, or allowed values.'
            },
            {
                'name': 'VASP KPOINTS documentation',
                'type': 'url',
                'url': 'https://www.vasp.at/wiki/index.php/KPOINTS',
                'description': 'Technical details about VASP KPOINTS file format and k-point sampling methods.'
            }
        ]
    }

    if calculator_type not in reference_docs_map:
        raise ValueError(f"Unknown calculator type: {calculator_type}. Supported: {list(reference_docs_map.keys())}")

    # Replace reference_docs section
    if 'rag' not in config:
        config['rag'] = {}
    config['rag']['reference_docs'] = reference_docs_map[calculator_type]

    # Write calculator-specific config to workspace
    output_config = workspace / 'llm_config.yaml'

    with open(output_config, 'w') as f:
        yaml.dump(config, f, default_flow_style=False, sort_keys=False)
