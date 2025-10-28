"""
Python code execution tools with extensible plugin and validator system.
"""
import os
import io
import ast
import json
import math
import traceback
from pathlib import Path
from typing import Dict, List, Optional, Any, Union, Tuple, Literal
from contextlib import redirect_stdout, redirect_stderr

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')  # Non-interactive backend
import matplotlib.pyplot as plt

from .core import ResultEnvelope, resolve_path


# ============================================================================
# Plugin Registry System
# ============================================================================

PLUGIN_REGISTRY = {}

def register_plugin(name: str):
    """Decorator to register plugin functions."""
    def decorator(func):
        PLUGIN_REGISTRY[name] = func
        return func
    return decorator


# ============================================================================
# Validator Registry System
# ============================================================================

VALIDATOR_REGISTRY = {}

def register_validator(name: str):
    """Decorator to register validator functions."""
    def decorator(func):
        VALIDATOR_REGISTRY[name] = func
        return func
    return decorator


# ============================================================================
# Core Execution Function
# ============================================================================

def exec_python_code(
    code: str,
    work_dir: str,
    data_keys: Optional[Dict[str, Any]] = None,
    extraction: Optional[Dict[str, Dict[str, str]]] = None,
    validators: Optional[Dict[str, Any]] = None
) -> ResultEnvelope:
    """
    Execute Python code with registered plugins and validators.

    Args:
        code: Python source code to execute
        work_dir: Execution directory (from fs_taskspace or workspace)
        data_keys: Optional binding map to fetch data from database by reference.
                   Pass keys/handles instead of full data to avoid token bloat.

                   Schema:
                   - SingleRef: ["calc_id", "field"]
                   - List wrapper: {"list": [SingleRef, ...]}
                   - Dict wrapper: {"dict": {"key": SingleRef, ...}}

                   Examples:
                   - Single value: {"cell": ["scf", "cell_parameters"]}
                   - Multiple values: {"eigs": ["bands", "eigenvalues"], "kpts": ["bands", "k_points"]}
                   - List: {"cells": {"list": [["scf", "cell_parameters"], ["nscf", "cell_parameters"]]}}
                   - Dict: {"by_stage": {"dict": {"init": ["scf", "cell_parameters"], "final": ["nscf", "cell_parameters"]}}}

                   Available fields: eigenvalues, k_points, fermi_energy, forces, stress,
                                    cell_parameters, atomic_positions, atomic_symbols,
                                    total_energy, converged, pressure

        extraction: Dict specifying required output variables
                   Format: {var_name: {"type": str, "description": str, "format": str, "example": str}}
                   Example: {"structure": {"type": "structure", "description": "...", ...}}
        validators: Dict of {validator_name: params} to run after execution

    Returns:
        ResultEnvelope with:
            - data.stdout/stderr/output: Execution outputs
            - data.artifacts: List of encoded artifacts (type|path)
            - data.extracted: Dict of extracted output variables (if extraction specified)
            - errors: List of error messages if failed
    """
    _envelope_base = {"provenance": {"tool": "python_exec.exec_python_code", "version": "1.0"}}

    # 1. Check code safety
    violations = _check_code_safety(code)
    if violations:
        return ResultEnvelope(ok=False, errors=violations, **_envelope_base)

    # 2. Validate work_dir
    work_path = resolve_path(work_dir)
    if not work_path.parent.exists():
        return ResultEnvelope(ok=False, errors=[f"Parent directory does not exist: {work_path.parent}"], **_envelope_base)

    # 3. Validate validators registry
    if validators:
        for validator_name in validators.keys():
            if validator_name not in VALIDATOR_REGISTRY:
                return ResultEnvelope(ok=False, errors=[f"Unknown validator: {validator_name}"], **_envelope_base)

    # 4. Setup environment
    work_path.mkdir(parents=True, exist_ok=True)
    existing_files = _manage_artifacts(work_path, mode='snapshot')
    stdout_buf = io.StringIO()
    stderr_buf = io.StringIO()

    # 5. Build globals with ALL registered plugins
    from pymatgen.core import Structure as PymatgenStructure, Lattice
    import pymatgen
    import scipy

    exec_globals = {
        'plt': plt,
        'np': np,
        'pd': pd,
        'json': json,
        'math': math,
        'os': os,
        'Path': Path,
        'Structure': PymatgenStructure,  # For structure manipulation
        'Lattice': Lattice,  # For creating lattices
        'pymatgen': pymatgen,  # Full pymatgen access for advanced operations
        'scipy': scipy,  # Scientific computing (optimization, interpolation, etc.)
        '__builtins__': __builtins__
    }

    # Inject all registered plugins
    for plugin_name, plugin_func in PLUGIN_REGISTRY.items():
        exec_globals[plugin_name] = plugin_func

    # 5.1 Resolve data_keys and inject variables (before execution)
    if data_keys:
        try:
            _resolve_and_inject_data_keys(data_keys, exec_globals)
        except Exception as e:
            return ResultEnvelope(
                ok=False,
                errors=[f"Data fetch error: {str(e)}"],
                **_envelope_base
            )

    # 6. Execute code (fail fast)
    try:
        os.chdir(str(work_path))
        with redirect_stdout(stdout_buf), redirect_stderr(stderr_buf):
            exec(code, exec_globals)
    except Exception as e:
        return ResultEnvelope(ok=False, errors=[f"Execution error: {str(e)}", traceback.format_exc()], data={"stdout": stdout_buf.getvalue(), "stderr": stderr_buf.getvalue()}, **_envelope_base)

    # 6.1 Extract required outputs (enforce variable name contract)
    extracted = {}
    if extraction:
        for var_name, spec in extraction.items():
            # Check presence
            if var_name not in exec_globals:
                error_msg = (
                    f"Missing required output variable '{var_name}'. "
                    f"Your code MUST define this variable exactly as specified.\n"
                    f"Expected: {spec.get('description', 'N/A')}\n"
                    f"Format: {spec.get('format', 'N/A')}\n"
                    f"Example: {spec.get('example', 'N/A')}"
                )
                return ResultEnvelope(
                    ok=False,
                    errors=[error_msg],
                    data={
                        "stdout": stdout_buf.getvalue(),
                        "stderr": stderr_buf.getvalue()
                    },
                    **_envelope_base
                )

            # Extract value (no validation - just copy reference)
            value = exec_globals[var_name]
            extracted[var_name] = value

    # 7. Run validators if specified
    if validators:
        for validator_name, validator_params in validators.items():
            validator_func = VALIDATOR_REGISTRY[validator_name]
            # Inject extracted outputs for validators to use
            merged_params = dict(validator_params)
            merged_params['_extracted'] = extracted
            valid, msg = validator_func(exec_globals, merged_params)
            if not valid:
                return ResultEnvelope(ok=False, errors=[msg], data={"stdout": stdout_buf.getvalue(), "stderr": stderr_buf.getvalue() + "\n" + msg}, **_envelope_base)

    # 8. Collect NEW artifacts only
    artifacts = _manage_artifacts(work_path, mode='collect', existing_files=existing_files)

    # 9. Success
    result_data = {
        "stdout": stdout_buf.getvalue(),
        "stderr": stderr_buf.getvalue(),
        "output": str(exec_globals.get('_', '')),
        "artifacts": artifacts
    }

    # Only include extracted if there was an extraction spec
    if extracted:
        result_data["extracted"] = extracted

    return ResultEnvelope(
        ok=True,
        data=result_data,
        **_envelope_base
    )


# ============================================================================
# Plugin Implementations
# ============================================================================

# Plugin disabled: pymatgen provides native supercell operations
# via structure * [[nx,0,0],[0,ny,0],[0,0,nz]] or structure.make_supercell()
# No need for custom plugin wrapper when library has built-in support.
# Keeping registration system for potential future domain-specific plugins.
#
# @register_plugin('plugin_supercell_make')
# def plugin_supercell_make(structure, reps: List[int]):
#     """
#     Create supercell from pymatgen Structure object.
#
#     Args:
#         structure: pymatgen Structure object
#         reps: 3-element list [nx, ny, nz] for repetitions along a, b, c axes
#
#     Returns:
#         pymatgen Structure object with supercell
#     """
#     # Validate reps format
#     if not isinstance(reps, list) or len(reps) != 3:
#         raise ValueError(f"reps must be a 3-element list [nx, ny, nz], got: {reps}")
#     if not all(isinstance(r, int) and r > 0 for r in reps):
#         raise ValueError(f"reps elements must be positive integers, got: {reps}")
#
#     # Build scaling matrix from list
#     scale_matrix = [[reps[0], 0, 0], [0, reps[1], 0], [0, 0, reps[2]]]
#
#     # Make supercell and return
#     return structure * scale_matrix


# ============================================================================
# Validator Implementations
# ============================================================================

@register_validator('validator_structure_min_distance')
def validator_structure_min_distance(
    exec_globals: Dict[str, Any],
    params: Dict[str, Any]
) -> Tuple[bool, str]:
    """
    Validate all atomic distances in 'structure' variable >= min_dist.

    Args:
        exec_globals: Execution globals dict (not used, kept for signature compatibility)
        params: {"min_dist": float, "_extracted": dict with pymatgen Structure object}

    Returns:
        (is_valid, message)
    """
    # Get parameters
    min_dist = params.get('min_dist', 0.4)

    # Get structure from extracted outputs (canonical source)
    extracted = params.get('_extracted', {})
    if 'structure' not in extracted:
        return False, "VALIDATION FAILED: No structure found in extracted outputs"

    structure = extracted['structure']

    # Validate it's a pymatgen Structure
    from pymatgen.core import Structure as PymatgenStructure
    if not isinstance(structure, PymatgenStructure):
        return False, f"VALIDATION FAILED: structure is not a pymatgen Structure object, got {type(structure)}"

    # Check all pairwise distances
    min_found = float('inf')
    for i in range(len(structure)):
        for j in range(i + 1, len(structure)):
            dist = structure[i].distance(structure[j])
            min_found = min(min_found, dist)

    if min_found < min_dist:
        return False, f"VALIDATION FAILED: Minimum distance {min_found:.3f} A < threshold {min_dist:.3f} A"
    return True, f"Validation passed: All distances >= {min_dist:.3f} A (min found: {min_found:.3f} A)"


# ============================================================================
# Helper Functions
# ============================================================================

def _check_code_safety(code: str) -> List[str]:
    """Check code for forbidden constructs using AST analysis."""
    try:
        tree = ast.parse(code)
    except SyntaxError as e:
        return [f"Syntax error: {str(e)}"]

    violations = []

    # Check for forbidden calls
    forbidden_names = {'eval', 'exec', 'compile', '__import__', 'open'}
    forbidden_modules = {'subprocess', 'os.system', 'socket', 'urllib', 'requests'}

    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            if isinstance(node.func, ast.Name) and node.func.id in forbidden_names:
                violations.append(f"Forbidden function: {node.func.id}")
        elif isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name in forbidden_modules:
                    violations.append(f"Forbidden import: {alias.name}")
        elif isinstance(node, ast.ImportFrom):
            if node.module in forbidden_modules:
                violations.append(f"Forbidden import: {node.module}")

    return violations


def _manage_artifacts(
    work_dir: Path,
    mode: Literal['snapshot', 'collect'],
    existing_files: Optional[set] = None
) -> Union[set, List[str]]:
    """
    Unified artifact management: snapshot existing files or collect new ones.

    Args:
        work_dir: Working directory to scan
        mode: 'snapshot' to capture existing files, 'collect' to gather new artifacts
        existing_files: Set of pre-existing files (required for 'collect' mode)

    Returns:
        - 'snapshot' mode: Set of existing file paths
        - 'collect' mode: List of encoded artifacts for new files only
    """
    # Artifact patterns (single source of truth)
    patterns = {
        '*.png': 'plot',
        '*.jpg': 'plot',
        '*.pdf': 'plot',
        '*.cif': 'file',
        '*.xyz': 'file',
        '*.POSCAR': 'file',
        '*.json': 'file',
        '*.csv': 'file'
    }

    if mode == 'snapshot':
        # Snapshot existing files (only scan artifact patterns for efficiency)
        existing = set()
        for pattern in patterns.keys():
            existing.update(work_dir.glob(pattern))
        return existing

    elif mode == 'collect':
        # Collect new artifacts (exclude pre-existing files)
        from agent.state import encode_artifact
        if existing_files is None:
            raise ValueError("existing_files required for 'collect' mode")

        artifacts = []
        for pattern, art_type in patterns.items():
            for file_path in work_dir.glob(pattern):
                if file_path.is_file() and file_path not in existing_files:
                    artifacts.append(encode_artifact(art_type, str(file_path)))
        return artifacts

    else:
        raise ValueError(f"Invalid mode: {mode}. Must be 'snapshot' or 'collect'")


def _resolve_and_inject_data_keys(
    data_keys: Dict[str, Any],
    exec_globals: Dict[str, Any]
) -> None:
    """
    Resolve data_keys binding map and inject variables into exec_globals.

    Args:
        data_keys: Binding map {var_name: fetch_spec}
        exec_globals: Execution namespace to inject variables into

    Raises:
        ValueError: Invalid spec format or missing data

    Fetch spec formats:
        - SingleRef: ["calc_id", "field"]
        - List wrapper: {"list": [SingleRef, ...]}
        - Dict wrapper: {"dict": {"key": SingleRef, ...}}
    """
    from .store import QEOutputStore
    import os

    # Initialize store
    workspace = os.environ.get('AGENT_WORKSPACE', '.')
    store = QEOutputStore(workspace)

    # Allowed fields (from PROPERTY_MAP in query_qe_outputs)
    ALLOWED_FIELDS = {
        'total_energy', 'atomic_positions', 'atomic_symbols',
        'cell_parameters', 'stress', 'forces', 'k_points',
        'eigenvalues', 'converged', 'fermi_energy', 'pressure'
    }

    def _fetch_single(ref: list) -> Any:
        """Fetch single value from database."""
        # Parse ref format (only list format supported)
        if not isinstance(ref, list):
            raise ValueError(f"SingleRef must be list [calc_id, field], got: {type(ref)}")
        if len(ref) != 2:
            raise ValueError(f"SingleRef must be [calc_id, field], got: {ref}")

        calc_id, field = ref

        # Validate field against allowed list
        if field not in ALLOWED_FIELDS:
            raise ValueError(
                f"Field '{field}' not allowed. Allowed fields: {sorted(ALLOWED_FIELDS)}"
            )

        # Fetch from store using new helper method
        value = store.fetch_field(calc_id, field)
        return value

    def _materialize(spec: Any) -> Any:
        """Recursively materialize fetch spec into Python object."""
        # SingleRef: ["calc_id", "field"]
        if isinstance(spec, list):
            return _fetch_single(spec)

        # Wrappers (dict with special keys)
        if isinstance(spec, dict):
            # List wrapper
            if "list" in spec:
                return [_materialize(item_spec) for item_spec in spec["list"]]

            # Dict wrapper
            if "dict" in spec:
                return {key: _materialize(item_spec) for key, item_spec in spec["dict"].items()}

            # Invalid: dict without wrapper keys
            raise ValueError(
                f"Dict spec must have 'list' or 'dict' wrapper key, got keys: {list(spec.keys())}"
            )

        raise ValueError(f"Unsupported data_keys spec type: {type(spec)}")

    # Process all bindings and inject into exec_globals
    for var_name, spec in data_keys.items():
        obj = _materialize(spec)
        exec_globals[var_name] = obj


# ============================================================================
# Wrapper Functions (Phase-Specific Tools)
# ============================================================================

def python_exec_save_structure(
    code: str,
    work_dir: str,
    saved_structure_file: str
) -> ResultEnvelope:
    """
    Execute Python code to read, generate/manipulate and then save atomic structures.

    EXECUTION MODEL:
    - Code executes in sandboxed environment with pymatgen, numpy, scipy pre-imported
    - Output MUST define 'structure' variable as pymatgen Structure object (enforced by extraction)
    - Automatic distance validation prevents overlapping atoms (min 0.85 Angstrom)
    - Structure is automatically saved to saved_structure_file as CIF format

    REQUIRED OUTPUT CONTRACT:
    Your code MUST define a variable named 'structure' as a pymatgen Structure object.

    Example use case: Read Si.cif and create a 3x3x3 supercell for phonon calculations.

    Function call:
    python_exec_save_structure(
        code="<see code block below>",
        work_dir="tasks/1-phonon-si",
        saved_structure_file="Si_3x3x3_supercell.cif"
    )

    Code to execute:
    # Read Si structure from CIF file in work_dir
    structure = Structure.from_file('./Si.cif')

    # Create 3x3x3 supercell using pymatgen's built-in multiplication
    structure = structure * [[3, 0, 0], [0, 3, 0], [0, 0, 3]]

    AUTOMATIC VALIDATION:
    - Minimum interatomic distance >= 0.4 Angstrom (prevents overlapping atoms)

    AVAILABLE PLUGINS:
    None currently enabled. Pymatgen provides comprehensive built-in functionality
    for structure manipulation (supercells, transformations, symmetry operations).

    Args:
        code: Python code to execute
        work_dir: Working directory (from fs_taskspace)
        saved_structure_file: File path to save the structure (CIF format)

    """
    from pymatgen.core import Structure as PymatgenStructure

    # Define required outputs contract
    extraction = {
        "structure": {
            "type": "pymatgen_structure",
            "description": "pymatgen Structure object with atomic positions and lattice",
            "format": "pymatgen.core.Structure object",
            "example": "structure = Structure(lattice=Lattice(...), species=['Mo', 'S'], coords=[...], coords_are_cartesian=False)"
        }
    }

    # Build validators
    validators = {
        'validator_structure_min_distance': {
            'min_dist': 0.85  # Hardcoded - typical covalent bond minimum
        }
    }

    # Execute code with extraction and validation (no data_keys needed)
    result = exec_python_code(code, work_dir, None, extraction, validators)

    # If execution failed, return immediately
    if not result.ok:
        return result

    # Extract structure and save to file
    try:
        structure = result.data.get('extracted', {}).get('structure')
        if structure is None:
            return ResultEnvelope(
                ok=False,
                errors=["Structure extraction failed - no structure in extracted outputs"],
                provenance={"tool": "python_exec.python_exec_save_structure", "version": "2.0"}
            )

        # Resolve save path
        save_path = resolve_path(saved_structure_file)
        save_path.parent.mkdir(parents=True, exist_ok=True)

        # Save structure as CIF
        structure.to(filename=str(save_path), fmt='cif')

        # Encode artifact
        from agent.state import encode_artifact
        structure_artifact = encode_artifact('file', str(saved_structure_file))

        # Add structure file to artifacts
        artifacts = result.data.get('artifacts', [])
        artifacts.append(structure_artifact)

        # Build summary
        formula = structure.composition.reduced_formula
        num_sites = len(structure)
        summary = f"Saved {formula} structure ({num_sites} atoms) to {Path(saved_structure_file).name}"

        # Return updated result
        return ResultEnvelope(
            ok=True,
            data={
                "stdout": result.data.get('stdout', ''),
                "stderr": result.data.get('stderr', ''),
                "output": result.data.get('output', ''),
                "artifacts": artifacts,
                "summary": summary
            },
            provenance={"tool": "python_exec.python_exec_save_structure", "version": "2.0"}
        )

    except Exception as e:
        return ResultEnvelope(
            ok=False,
            errors=[f"Failed to save structure: {str(e)}"],
            data={
                "stdout": result.data.get('stdout', ''),
                "stderr": result.data.get('stderr', '')
            },
            provenance={"tool": "python_exec.python_exec_save_structure", "version": "2.0"}
        )


