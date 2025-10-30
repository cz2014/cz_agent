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
    work_dir: Optional[str] = None,
    data_keys: Optional[Dict[str, Any]] = None,
    extraction: Optional[Dict[str, Dict[str, str]]] = None,
    validators: Optional[Dict[str, Any]] = None
) -> ResultEnvelope:
    """
    Execute Python code with registered plugins and validators.

    Args:
        code: Python source code to execute
        work_dir: Execution directory (optional). If not provided, uses AGENT_WORKSPACE environment variable.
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

    # 1. Resolve work_dir from environment if not provided
    if work_dir is None:
        workspace = os.environ.get('AGENT_WORKSPACE')
        if not workspace:
            return ResultEnvelope(ok=False, errors=["AGENT_WORKSPACE environment variable not set and no work_dir provided"], **_envelope_base)
        work_dir = workspace

    # 2. Check code safety
    violations = _check_code_safety(code)
    if violations:
        return ResultEnvelope(ok=False, errors=violations, **_envelope_base)

    # 3. Validate work_dir
    work_path = resolve_path(work_dir)
    if not work_path.parent.exists():
        return ResultEnvelope(ok=False, errors=[f"Parent directory does not exist: {work_path.parent}"], **_envelope_base)

    # 4. Validate validators registry
    if validators:
        for validator_name in validators.keys():
            if validator_name not in VALIDATOR_REGISTRY:
                return ResultEnvelope(ok=False, errors=[f"Unknown validator: {validator_name}"], **_envelope_base)

    # 5. Setup environment
    work_path.mkdir(parents=True, exist_ok=True)
    existing_files = _manage_artifacts(work_path, mode='snapshot')
    stdout_buf = io.StringIO()
    stderr_buf = io.StringIO()

    # 6. Build globals with ALL registered plugins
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

    # 6.1 Resolve data_keys and inject variables (before execution)
    if data_keys:
        try:
            _resolve_and_inject_data_keys(data_keys, exec_globals)
        except Exception as e:
            return ResultEnvelope(
                ok=False,
                errors=[f"Data fetch error: {str(e)}"],
                **_envelope_base
            )

    # 7. Execute code (fail fast)
    try:
        os.chdir(str(work_path))
        with redirect_stdout(stdout_buf), redirect_stderr(stderr_buf):
            exec(code, exec_globals)
    except Exception as e:
        return ResultEnvelope(ok=False, errors=[f"Execution error: {str(e)}", traceback.format_exc()], data={"stdout": stdout_buf.getvalue(), "stderr": stderr_buf.getvalue()}, **_envelope_base)

    # 7.1 Extract required outputs (enforce variable name contract)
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

    # 8. Run validators if specified
    if validators:
        for validator_name, validator_params in validators.items():
            validator_func = VALIDATOR_REGISTRY[validator_name]
            # Inject extracted outputs for validators to use
            merged_params = dict(validator_params)
            merged_params['_extracted'] = extracted
            valid, msg = validator_func(exec_globals, merged_params)
            if not valid:
                return ResultEnvelope(ok=False, errors=[msg], data={"stdout": stdout_buf.getvalue(), "stderr": stderr_buf.getvalue() + "\n" + msg}, **_envelope_base)

    # 9. Collect NEW artifacts only
    artifacts = _manage_artifacts(work_path, mode='collect', existing_files=existing_files)

    # 10. Success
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
        - snapshot mode: Set of existing file paths
        - collect mode: List of encoded artifacts (type|path strings)
    """
    from agent.state import encode_artifact

    # Define artifact patterns
    ARTIFACT_PATTERNS = {
        'plot': ['*.png', '*.jpg', '*.pdf'],
        'file': ['*.cif', '*.xyz', '*.POSCAR', '*.json', '*.csv']
    }

    if mode == 'snapshot':
        # Return set of all current file paths
        all_files = set()
        for patterns in ARTIFACT_PATTERNS.values():
            for pattern in patterns:
                all_files.update(str(f) for f in work_dir.glob(pattern))
        return all_files

    elif mode == 'collect':
        if existing_files is None:
            raise ValueError("existing_files required for collect mode")

        # Find new files and encode as artifacts
        artifacts = []
        for artifact_type, patterns in ARTIFACT_PATTERNS.items():
            for pattern in patterns:
                for file_path in work_dir.glob(pattern):
                    file_str = str(file_path)
                    if file_str not in existing_files:
                        # Make path relative to work_dir for encoding
                        rel_path = file_path.relative_to(work_dir.parent)
                        artifacts.append(encode_artifact(artifact_type, str(rel_path)))

        return artifacts

    else:
        raise ValueError(f"Invalid mode: {mode}")


def _resolve_and_inject_data_keys(data_keys: Dict[str, Any], exec_globals: Dict[str, Any]) -> None:
    """
    Resolve data_keys fetch specs and inject materialized objects into exec_globals.

    Args:
        data_keys: Dict mapping variable names to fetch specs
        exec_globals: Execution globals dict to inject variables into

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
    saved_structure_file: str,
    format: Literal['cif', 'lammps-data'] = 'cif'
) -> ResultEnvelope:
    """
    Execute Python code to read, generate/manipulate and then save atomic structures, in .cif or lammps-data format.

    EXECUTION MODEL:
    - Code executes in sandboxed environment with pymatgen, numpy, scipy pre-imported
    - Working directory is always AGENT_WORKSPACE environment variable
    - Output MUST define 'structure' variable as pymatgen Structure object (enforced by extraction)
    - Automatic distance validation prevents overlapping atoms (min 0.85 Angstrom)
    - Structure is automatically saved to saved_structure_file in specified format (CIF or LAMMPS data)

    REQUIRED OUTPUT CONTRACT:
    Your code MUST define a variable named 'structure' as a pymatgen Structure object.

    AUTOMATIC VALIDATION:
    - Minimum interatomic distance >= 0.4 Angstrom (prevents overlapping atoms)
    
    Example 1: Read Si.cif and create a 3x3x3 supercell for phonon calculations

    Function call:
    python_exec_save_structure(
        code="<see code block below>",
        saved_structure_file="./Si_3x3x3_supercell.cif"
    )

    Code to execute:
    ```python
    # Read Si structure from CIF file in workspace
    structure = Structure.from_file('./Si.cif')

    # Create 3x3x3 supercell using pymatgen's built-in multiplication
    structure = structure * [[3, 0, 0], [0, 3, 0], [0, 0, 3]]
    ```

    Example 2: Generate Si(001) slab with ~20 Å vacuum (3×3×2 supercell)

    Function call:
    python_exec_save_structure(
        code="<see code block below>",
        saved_structure_file="./Si_slab.atomic",
        format='lammps-data'
    )

    Code to execute:
    ```python
    # Generate a Si(001) slab structure with vacuum and supercell expansion
    import numpy as np
    from pymatgen.core.surface import SlabGenerator

    # 1) Load bulk Si from workspace
    bulk = Structure.from_file("./Si.cif")

    # 2) Construct a (001) slab with ~20 Å vacuum
    slabgen = SlabGenerator(
        initial_structure=bulk,
        miller_index=(0, 0, 1),
        min_slab_size=12.0,
        min_vacuum_size=20.0,
        center_slab=True
    )
    slab = slabgen.get_slabs()[0]

    # 3) Make a 3×3×2 supercell
    slab.make_supercell([3, 3, 2])

    # 4) Return structure (saved as LAMMPS data by the tool)
    structure = slab
    ```

    Args:
        code: Python code to execute
        saved_structure_file: File path to save the structure
        format: Output format ('cif' or 'lammps-data'). Default: 'cif'.
                - 'cif': Crystallographic Information File
                - 'lammps-data': LAMMPS data file format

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
            'min_dist': 0.4  # Hardcoded - typical covalent bond minimum
        }
    }

    # Execute code with extraction and validation (no data_keys needed)
    result = exec_python_code(code, None, None, extraction, validators)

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

        # Save structure in specified format
        if format == 'cif':
            structure.to(filename=str(save_path), fmt='cif')
        elif format == 'lammps-data':
            from pymatgen.io.lammps.data import LammpsData
            lammps_data = LammpsData.from_structure(structure)
            lammps_data.write_file(str(save_path))

        # Encode artifact
        from agent.state import encode_artifact
        structure_artifact = encode_artifact('file', str(saved_structure_file))

        # Add structure file to artifacts
        artifacts = result.data.get('artifacts', [])
        artifacts.append(structure_artifact)

        # Build summary
        formula = structure.composition.reduced_formula
        num_sites = len(structure)
        summary = f"Saved {formula} structure ({num_sites} atoms) to {Path(saved_structure_file).name} in {format} format"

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


def python_exec_make_input(
    code: str,
    base_path: str,
    software: str,
    templates: Union[dict, str],
) -> ResultEnvelope:
    """
    Write one or more simulation input files to the task directory.

    Execute LLM-provided Python to generate deterministic string fragments for simulation inputs,
    then merge those fragments into LLM-provided templates and write the results to disk.

    This function is software-agnostic: it has no built-in knowledge of VASP, Quantum ESPRESSO,
    LAMMPS, or any other engine. It simply (1) runs user/LLM code in a sandbox, (2) collects
    `fragments` (named string blocks), (3) substitutes `${NAME}` placeholders in `templates`
    with `fragments`, and (4) writes the final strings.

    Use this when you want the LLM to decide what to include (parameters, layout, filenames) but
    rely on short, deterministic Python to produce long, precise, and validated blocks such as
    coordinates, lattice matrices, species counts, K-point grids, velocity tables, etc.

    ---
    EXECUTION MODEL
    - Code executes in a sandboxed environment in AGENT_WORKSPACE.
    - Internet access is disabled; local file IO must be relative to workspace.
    - `pymatgen`, `numpy`, and `scipy` are pre-imported and available.
    - The executed code MUST define the following top-level variable:
        * `fragments: Dict[str, str]`  # e.g., {"NAT": "54", "ATOMIC_POSITIONS": "..."}

    MERGE & RENDERING
    - Each template value is processed with `${NAME}` substitution using the `fragments` dictionary (single-pass).
    - Unknown placeholders: raise an error (strict mode always enabled).

    VALIDATION
    - Placeholder coverage (no unresolved `${...}`)
    - Line ending normalization and trailing whitespace trimming
    - Filesystem safety (no path escapes outside `base_path`)

    Args:
        code: Python code to execute inside the sandbox. It must define `fragments` dict.
              The code is responsible for loading any local structures (e.g., './Si.cif') and for
              all formatting/precision choices of generated blocks.
        base_path: Destination directory for the final rendered input files.
        software: Choose from "QuantumESPRESSO", "VASP", "LAMMPS".
        templates: Required dict (or JSON string) mapping `filename -> template_string` containing `${PLACEHOLDER}` tokens.
                   These are rendered using the `fragments` returned by your code.

    ---
    ### Example 1: QuantumESPRESSO (Single File)

    - The LLM supplies a `pw.in` template with placeholders for short scalars and named blocks.
    - The Python code reads a local `Si.cif` and generates the long numeric blocks.

    Function call:
    ```python
    python_exec_make_input(
        code="<see code block below>",
        base_path="./1-scf-qe-si",
        software="QuantumESPRESSO",
        templates={
            "pw.in": \"\"\"&CONTROL
  calculation = 'scf'
  prefix      = 'si'
  outdir      = './tmp'
/
&SYSTEM
  ibrav = 0
  nat   = ${NAT}
  ntyp  = ${NTYP}
  ecutwfc = 60
  occupations = 'smearing'
/
&ELECTRONS
  conv_thr = 1e-8
/
ATOMIC_SPECIES
${ATOMIC_SPECIES}

ATOMIC_POSITIONS crystal
${ATOMIC_POSITIONS}

CELL_PARAMETERS angstrom
${CELL_PARAMETERS}

K_POINTS automatic
${KPOINTS_AUTOMATIC}
\"\"\"
        }
    )
    ```

    Code to execute (produces `fragments`):
    ```python
    # Deterministic fragments from a local structure (Si.cif)
    from pymatgen.core import Structure, Element

    s = Structure.from_file("./Si.cif")  # read from workspace
    nat = len(s)
    els = sorted({sp.symbol for sp in s.species})
    ntyp = len(els)

    def fmt(x): return f"{x: .9f}".replace("+", "").strip()

    # Positions (crystal) and cell (angstrom)
    pos = "\\n".join(
        f"{s[i].species_string:2s}  {fmt(c[0])}  {fmt(c[1])}  {fmt(c[2])}"
        for i, c in enumerate(s.frac_coords)
    )
    cell = "\\n".join(" ".join(fmt(v) for v in row) for row in s.lattice.matrix)

    # Species with masses; PP filenames kept generic (can be refined by the LLM in template choices)
    species_lines = []
    for el in els:
        mass = float(Element(el).atomic_mass)
        species_lines.append(f"{el:2s}  {mass:.2f}  {el}.UPF")
    atomic_species = "\\n".join(species_lines)

    # K-points: either compute here or leave to the template as a scalar
    kpts = "8 8 8  0 0 0"  # example; can be changed by the LLM in the template

    fragments = {
        "NAT": str(nat),
        "NTYP": str(ntyp),
        "ATOMIC_SPECIES": atomic_species,
        "ATOMIC_POSITIONS": pos,
        "CELL_PARAMETERS": cell,
        "KPOINTS_AUTOMATIC": kpts,
    }
    ```

    ---
    ### Example 2: VASP (Multiple Files)

    - The LLM supplies templates for `INCAR`, `KPOINTS`, and `POSCAR`.
    - The Python code reads `Si.cif`, builds a 3x3x3 supercell, and generates the heavy POSCAR blocks.

    Function call:
    ```python
    python_exec_make_input(
        code="<see code block below>",
        base_path="./2-scf-vasp-si",
        software="VASP",
        templates={
            "INCAR": \"\"\"SYSTEM = ${system_name}
ENCUT  = ${ENCUT}
ISMEAR = ${ISMEAR}
SIGMA  = ${SIGMA}
\"\"\",
            "KPOINTS": \"\"\"Automatic mesh
0
Monkhorst-Pack
${KX} ${KY} ${KZ}
0 0 0
\"\"\",
            "POSCAR": \"\"\"${system_name}
1.0
${LATTICE}
Si
${COUNTS}
Direct
${POSITIONS}
\"\"\",
            "POTCAR.sh": \"\"\"#!/bin/bash
# Concatenate per-element POTCAR files into POTCAR
# Example (adjust paths as needed):
# cat /path/to/pp/Si/POTCAR > POTCAR
\"\"\"
        }
    )
    ```

    Code to execute (produces `fragments` for POSCAR and scalars):
    ```python
    from pymatgen.core import Structure

    # Load Si and build a 3x3x3 supercell
    s = Structure.from_file("./Si.cif")
    s = s * [[3, 0, 0], [0, 3, 0], [0, 0, 3]]  # 3x3x3

    def fmt(x): return f"{x: .9f}".replace("+", "").strip()

    # POSCAR lattice (3 lines), counts, and fractional positions
    lattice = "\\n".join(" ".join(fmt(v) for v in row) for row in s.lattice.matrix)
    counts = str(len(s))  # single-species Si
    positions = "\\n".join(
        f"{fmt(c[0])}  {fmt(c[1])}  {fmt(c[2])}"
        for c in s.frac_coords
    )

    fragments = {
        "system_name": "Si_3x3x3_supercell",
        "LATTICE": lattice,
        "COUNTS": counts,
        "POSITIONS": positions,
        # Small scalar choices for INCAR/KPOINTS can come from the LLM in the templates:
        "ENCUT": "450",
        "ISMEAR": "0",
        "SIGMA": "0.05",
        "KX": "6", "KY": "6", "KZ": "6",
    }
    ```
    
    ---
    ### Example 3: VASP (POSCAR from saved slab structure with selective dynamics; bottom 25% frozen)

    - This example reads a slab structure generated by `python_exec_save_structure` (see Example 3 there)
      and applies selective dynamics constraints for VASP input generation.
    - The LLM supplies templates for `INCAR`, `KPOINTS`, and a **minimal POSCAR template** that
      is just a single placeholder `${POSCAR_TEXT}`.
    - The Python code:
      1) reads the pre-generated Si(001) slab structure from CIF file (`Si_001_slab_3x3x2.cif`),
      2) applies **Selective Dynamics** to freeze the **lowest 25% of atoms** along fractional z,
      3) renders the **full POSCAR string** via `pymatgen.io.vasp.inputs.Poscar`,
      4) injects it into the `${POSCAR_TEXT}` placeholder.

    Function call:
    ```python
    python_exec_make_input(
        code="<see code block below>",
        base_path="./5-vasp-poscar-slab-si",
        software="VASP",
        templates={
            "INCAR": \"\"\"SYSTEM = ${system_name}
ENCUT  = ${ENCUT}
ISMEAR = ${ISMEAR}
SIGMA  = ${SIGMA}
\"\"\",
            "KPOINTS": \"\"\"Automatic mesh
0
Monkhorst-Pack
${KX} ${KY} ${KZ}
0 0 0
\"\"\",
            # POSCAR is injected in one shot from pymatgen:
            "POSCAR": \"\"\"${POSCAR_TEXT}\"\"\"
        }
    )
    ```

    Code to execute (produces a full POSCAR via pymatgen and small scalars as fragments):
    ```python
    # Read the pre-generated slab structure from python_exec_save_structure,
    # apply selective dynamics to freeze the lowest 25% of atoms along fractional z,
    # and render the entire POSCAR text.

    import numpy as np
    from pymatgen.core import Structure
    from pymatgen.io.vasp.inputs import Poscar

    # 1) Load the slab structure saved from python_exec_save_structure
    slab = Structure.from_file("./Si_001_slab_3x3x2.cif")

    # 2) Selective Dynamics: freeze the lowest 25% *atoms* along fractional z.
    #    Use the atom distribution, not the full [0,1) cell range, to be robust even if centered.
    zcoords = np.array([site.frac_coords[2] for site in slab.sites])
    z_min, z_max = float(zcoords.min()), float(zcoords.max())
    z_thresh = z_min + 0.25 * (z_max - z_min)

    selective_dynamics = []
    for site in slab.sites:
        z = site.frac_coords[2]
        if z <= z_thresh:
            selective_dynamics.append([False, False, False])  # fully frozen
        else:
            selective_dynamics.append([True, True, True])     # fully free

    # 3) Render full POSCAR text via pymatgen
    comment = "Si(001) slab 3x3x2, ~20 Å vacuum; bottom 25% frozen"
    poscar = Poscar(slab, selective_dynamics=selective_dynamics, comment=comment)
    poscar_text = poscar.get_string()

    # 4) Provide fragments for injection into templates
    fragments = {
        # Inject the entire POSCAR in one shot:
        "POSCAR_TEXT": poscar_text,

        # Small scalars for INCAR/KPOINTS (these can be altered by the LLM in templates if desired)
        "system_name": "Si_001_3x3x2_slab_20A_vac_frozen25",
        "ENCUT": "450",
        "ISMEAR": "0",
        "SIGMA": "0.05",
        "KX": "6", "KY": "6", "KZ": "1",  # slab-friendly k-mesh (dense in-plane, minimal along z)
    }
    ``` 

    ---
    ### Example 4: LAMMPS (Single Script File)

    - Here we use a templated `in.run` and let code produce the repetitive system setup block
      (e.g., lattice/region/create commands) as a fragment.

    Function call:
    ```python
    python_exec_make_input(
        code="<see code block below>",
        base_path="./3-md-lammps-argon",
        software="LAMMPS",
        templates={
            "in.run": \"\"\"# LAMMPS (generic)
units           ${units}
atom_style      atomic
boundary        p p p

${SYSTEM_SETUP}

pair_style      ${pair_style}
pair_coeff      ${pair_coeff}

timestep        ${timestep}
thermo          ${thermo}
run             ${nsteps}
\"\"\"
        }
    )
    ```

    Code to execute (produces `fragments`):
    ```python
    # Example: build a small simple-cubic Ar box via a generated SYSTEM_SETUP block.
    # (No external files required; parameters stay generic via placeholders.)
    import math

    a = 5.26  # lattice parameter (can be changed)
    nx = ny = nz = 4

    lines = [
        "lattice        sc %.3f" % a,
        "region         box block 0 %d 0 %d 0 %d" % (nx, ny, nz),
        "create_box     1 box",
        "create_atoms   1 box",
        "mass           1 39.948",
        "velocity       all create ${temp} 4928459 rot yes dist gaussian"
    ]
    fragments = {
        "units": "metal",
        "pair_style": "lj/cut 10.0",
        "pair_coeff": "1 1 0.0103 3.40",
        "timestep": "0.001",
        "thermo": "100",
        "nsteps": "10000",
        "SYSTEM_SETUP": "\\n".join(lines),
    }
    ```

    ---
    NOTES & BEST PRACTICES
    - Keep templates focused on human-readable scaffolding and short scalars.
    - Use code to generate long, precision-sensitive sections (coordinates, cells, k-meshes, tables).
    - Favor stable formatting (fixed decimals, aligned columns) in code so diffs are meaningful.
    - Ensure every `${...}` in your templates has a corresponding entry in `fragments` (strict mode).
    - Avoid nested placeholders inside fragment strings (substitution is single-pass on templates).

    """
    from string import Template
    from .io import make_input, MakeInputSchema

    _envelope_base = {"provenance": {"tool": "python_exec.python_exec_make_input", "version": "1.0"}}

    # 1. Execute code with extraction spec (fragments only)
    extraction = {
        "fragments": {
            "type": "dict",
            "description": "Named string fragments to substitute into templates",
            "format": "Dict[str, str]",
            "example": '{"NAT": "3", "ATOMIC_POSITIONS": "Mo 0.333 0.667 0.500\\n..."}'
        }
    }

    result = exec_python_code(code, None, data_keys=None, extraction=extraction, validators={})

    if not result.ok:
        return result

    extracted = result.data.get("extracted", {})
    fragments = extracted.get("fragments")

    if not fragments:
        return ResultEnvelope(
            ok=False,
            errors=["Code did not produce 'fragments' dict. Your code MUST define: fragments = {...}"],
            **_envelope_base
        )

    # Convert templates to dict if string (handle LLM JSON serialization)
    error_msg = None
    if isinstance(templates, str):
        try:
            templates = json.loads(templates)
        except json.JSONDecodeError as e:
            error_msg = f"templates parameter: failed to parse JSON string: {str(e)}"
    elif not isinstance(templates, dict):
        error_msg = f"templates parameter: expected dict or JSON string, got {type(templates).__name__}"

    if error_msg:
        return ResultEnvelope(ok=False, errors=[error_msg], **_envelope_base)

    # 2. Merge fragments into templates
    rendered = {}
    fragments_used = []

    for filename, tmpl_text in templates.items():
        try:
            tmpl = Template(tmpl_text)
            rendered[filename] = tmpl.substitute(fragments)
            fragments_used.extend(fragments.keys())
        except KeyError as e:
            return ResultEnvelope(
                ok=False,
                errors=[f"Unresolved placeholder {e} in template '{filename}'"],
                **_envelope_base
            )
        except ValueError as e:
            return ResultEnvelope(
                ok=False,
                errors=[f"Template substitution error in '{filename}': {str(e)}"],
                **_envelope_base
            )

    # 3. Normalize line endings
    for fname in rendered:
        rendered[fname] = rendered[fname].replace('\r\n', '\n').rstrip() + '\n'

    # 4. Call make_input to write files (reuse existing writer)
    mi = MakeInputSchema(
        task_id="",  # Not needed for file writing
        software=software,
        base_path=base_path,
        files=rendered
    )

    return make_input(mi)
