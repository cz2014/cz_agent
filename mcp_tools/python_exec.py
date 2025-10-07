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
    exec_globals = {
        'plt': plt,
        'np': np,
        'pd': pd,
        'json': json,
        'math': math,
        'Path': Path,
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

@register_plugin('plugin_supercell_make')
def plugin_supercell_make(structure: Dict, reps: List[int]) -> Dict:
    """
    Create supercell from structure dict.

    Args:
        structure: Structure dict with atoms and cell_parameters
        reps: 3-element list [nx, ny, nz] for repetitions along a, b, c axes

    Returns:
        Supercell structure dict with same format as input
    """
    from pymatgen.core import Structure as PymatgenStructure

    # Validate reps format
    if not isinstance(reps, list) or len(reps) != 3:
        raise ValueError(f"reps must be a 3-element list [nx, ny, nz], got: {reps}")
    if not all(isinstance(r, int) and r > 0 for r in reps):
        raise ValueError(f"reps elements must be positive integers, got: {reps}")

    # Convert dict to pymatgen
    pmg_struct = PymatgenStructure(
        lattice=np.array(structure['cell_parameters']).reshape(3, 3),
        species=[atom['element'] for atom in structure['atoms']],
        coords=[atom['position'] for atom in structure['atoms']],
        coords_are_cartesian=False
    )

    # Build scaling matrix from list
    scale_matrix = [[reps[0], 0, 0], [0, reps[1], 0], [0, 0, reps[2]]]

    # Make supercell
    supercell = pmg_struct * scale_matrix

    # Convert back to dict format
    return {
        'atoms': [
            {'element': str(site.specie), 'position': site.frac_coords.tolist()}
            for site in supercell
        ],
        'cell_parameters': supercell.lattice.matrix.flatten().tolist()
    }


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
        params: {"min_dist": float, "_extracted": dict with structure output}

    Returns:
        (is_valid, message)
    """
    from pymatgen.core import Structure as PymatgenStructure

    # Get parameters
    min_dist = params.get('min_dist', 0.85)

    # Get structure from extracted outputs (canonical source)
    extracted = params.get('_extracted', {})
    if 'structure' not in extracted:
        return False, "VALIDATION FAILED: No structure found in extracted outputs"

    structure = extracted['structure']

    # Convert dict to pymatgen
    try:
        pmg_struct = PymatgenStructure(
            lattice=np.array(structure['cell_parameters']).reshape(3, 3),
            species=[atom['element'] for atom in structure['atoms']],
            coords=[atom['position'] for atom in structure['atoms']],
            coords_are_cartesian=False
        )
    except Exception as e:
        return False, f"VALIDATION FAILED: Cannot parse structure - {str(e)}"

    # Check all pairwise distances
    min_found = float('inf')
    for i in range(len(pmg_struct)):
        for j in range(i + 1, len(pmg_struct)):
            dist = pmg_struct[i].distance(pmg_struct[j])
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

def python_exec_structure(
    code: str,
    work_dir: str,
    data_keys: Optional[Dict[str, Any]] = None
) -> ResultEnvelope:
    """
    Execute Python code to generate/manipulate atomic structures.

    EXECUTION MODEL:
    - Code executes in sandboxed environment with numpy pre-imported as 'np'
    - Access database fields via data_keys (lazy fetching from structure/positions/cell)
    - Output MUST define 'structure' variable with exact format (enforced by extraction)
    - Automatic distance validation prevents overlapping atoms (min 0.85 Angstrom)

    REQUIRED OUTPUT CONTRACT:
    Your code MUST define a variable named 'structure' before completion.

    Structure format (dict):
    {
        'atoms': [{'element': str, 'position': [x, y, z]}, ...],  # Fractional coords
        'cell_parameters': [9 floats]  # Angstrom, flattened 3x3 lattice matrix
    }

    Example:
    structure = {
        'atoms': [{'element': 'Mo', 'position': [0.0, 0.0, 0.5]}],
        'cell_parameters': [3.16, 0, 0, 0, 3.16, 0, 0, 0, 12.3]
    }

    AUTOMATIC VALIDATION:
    - Minimum interatomic distance >= 0.85 Angstrom (prevents overlapping atoms)

    DATA FETCHING (optional):
    IMPORTANT: data_keys only works with existing calculation records in the database.
    Check 'Database context' in system prompt to see available calc_ids BEFORE using data_keys.
    If calc_id not in database, pass data directly in your code instead.

    Bind variables from the QE output store using data_keys = {var_name: fetch_spec}.
    Values are loaded by reference and injected into the exec globals before your code runs.

    SingleRef format:
    ["calc_id", "field"] - A reference to one property from the latest record of a calculation.
    calc_id MUST be an existing task name in the database (check 'Database context' in system prompt),
    field must be one of the allowed names below.

    Wrappers (for multiple values):
    - {"list": [SingleRef, ...]} -> Python list
    - {"dict": {"key": SingleRef, ...}} -> Python dict

    Examples:
    - data_keys={"eigs": ["bands", "eigenvalues"], "kpts": ["bands", "k_points"]}
    - data_keys={"fermi": ["scf", "fermi_energy"], "forces": ["relax", "forces"]}
    - data_keys={"energies": {"list": [["scf", "total_energy"], ["nscf", "total_energy"]]}}

    Available fields: cell_parameters, atomic_positions, atomic_symbols, forces, stress,
                     eigenvalues, k_points, fermi_energy, total_energy, converged, pressure

    Args:
        code: Python code to execute
        work_dir: Working directory (from fs_taskspace)
        data_keys: Optional binding map to fetch database values by reference

    Returns:
        ResultEnvelope with:
            - data.extracted: Dict with canonical 'structure' output
            - data.artifacts: List of saved files (encoded as type|path)
            - data.stdout/stderr/output: Execution outputs
    """
    # Define required outputs contract
    extraction = {
        "structure": {
            "type": "structure",
            "description": "Final atomic structure with Angstrom units and fractional coordinates",
            "format": "{'atoms': [{'element': str, 'position': [x,y,z]}, ...], 'cell_parameters': [9 floats]}",
            "example": "structure = {'atoms': [{'element': 'Mo', 'position': [0.0, 0.0, 0.5]}], 'cell_parameters': [3.16, 0, 0, 0, 3.16, 0, 0, 0, 12.3]}"
        }
    }

    # Build validators (no target_var needed anymore)
    validators = {
        'validator_structure_min_distance': {
            'min_dist': 0.85  # Hardcoded - typical covalent bond minimum
        }
    }

    return exec_python_code(code, work_dir, data_keys, extraction, validators)


def python_exec_plot(
    code: str,
    work_dir: str,
    data_keys: Optional[Dict[str, Any]] = None
) -> ResultEnvelope:
    """
    Execute Python code to create plots from QE output data.

    EXECUTION MODEL:
    - Code executes in sandboxed environment with matplotlib (plt), numpy (np), pandas (pd) pre-imported
    - Access database fields via data_keys (lazy fetching from QE outputs)
    - No output contract enforcement - free-form analysis/visualization
    - Plots saved with plt.savefig() automatically become artifacts
    - No automatic validation - code execution is free-form

    REQUIRED OUTPUT CONTRACT:
    None. Code can perform any analysis/plotting.

    AUTOMATIC VALIDATION:
    None. Code execution is free-form.

    DATA FETCHING (optional):
    IMPORTANT: data_keys only works with existing calculation records in the database.
    Check 'Database context' in system prompt to see available calc_ids BEFORE using data_keys.
    If calc_id not in database, pass data directly in your code instead.

    Use data_keys to bind variables from the local QE output store without embedding large payloads.
    Format: data_keys = {var_name: fetch_spec}. Each var_name is injected into the exec globals.

    SingleRef format (one value):
    ["calc_id", "field"] - A pointer to one property from the latest record of a calculation.
    calc_id MUST be an existing task name in the database (check 'Database context' in system prompt),
    field must be one of the allowed names below.

    Wrappers (group values):
    Use wrappers to fetch multiple SingleRefs into one variable:
    - {"list": [SingleRef, ...]} -> Python list
    - {"dict": {"key": SingleRef, ...}} -> Python dict
    Wrappers can be nested; each SingleRef inside is resolved independently.

    Examples:
    - data_keys={"eigs": ["bands", "eigenvalues"], "kpts": ["bands", "k_points"]}
    - data_keys={"fermi": ["scf", "fermi_energy"], "forces": ["relax", "forces"]}
    - data_keys={"energies": {"list": [["scf", "total_energy"], ["nscf", "total_energy"]]}}

    Allowed fields: eigenvalues, k_points, fermi_energy, forces, stress,
                    cell_parameters, atomic_positions, atomic_symbols,
                    total_energy, converged, pressure

    Args:
        code: Python code to execute
        work_dir: Working directory (sandboxed execution path)
        data_keys: Optional binding map to fetch database values by reference

    Returns:
        ResultEnvelope with:
            - data.stdout/stderr: Execution output streams
            - data.artifacts: List of saved files (plots encoded as 'plot|path')
            - data.output: Last expression value (usually None for plots)

    Convention: Save plots with plt.savefig() - they become artifacts automatically.
    """
    return exec_python_code(code, work_dir, data_keys, extraction=None, validators=None)
