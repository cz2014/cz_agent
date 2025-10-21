"""
I/O tools for computational workflows: structure reading, input generation, and output parsing.

This module provides:
1. Structured input file generation (make_input) - namelists + cards schema
2. Structure file reading (read_structure) - CIF, POSCAR, etc.
3. Pseudopotential scanning (scan_pseudopotentials)
4. Materials Project integration (search_materials_project)
5. Output parsing and querying (collect_xml_outputs, query_qe_outputs)

Design: Hybrid approach for input generation - LLM generates structured JSON,
Python rendering guarantees correct syntax for QE/VASP/LAMMPS.
"""
import os
import re
import qeschema
import xmltodict
from pathlib import Path
from typing import Dict, List, Optional, Any, Union, Tuple, Literal
from pydantic import BaseModel, Field

from .core import ResultEnvelope, resolve_path, validate_workspace_path


# ============================================================================
# SCHEMAS
# ============================================================================

class Atom(BaseModel):
    """Single atom in the structure."""
    element: str = Field(description="Chemical element symbol (e.g., 'Si', 'Mo', 'S')")
    position: List[float] = Field(description="Atomic position (fractional or cartesian coordinates)")


class Structure(BaseModel):
    """Crystal structure for calculations."""
    atoms: List[Atom] = Field(description="List of atoms in the structure")
    cell_parameters: List[float] = Field(
        description="Flattened 3x3 matrix of lattice vectors in Angstrom (9 values)"
    )


class MaterialQuery(BaseModel):
    """Query parameters for Materials Project search."""
    formula: Optional[str] = Field(None, description="Chemical formula e.g. 'MoS2'")
    material_id: Optional[str] = Field(None, description="MP ID e.g. 'mp-1234', can be found in ComputationalPlan.materials.material_id")
    band_gap: Optional[Tuple[float, float]] = Field(None, description="Band gap range (min, max) in eV")
    energy_above_hull: Optional[Tuple[float, float]] = Field(None, description="Energy above hull range in eV/atom")
    spacegroup_number: Optional[int] = Field(None, description="Space group number")
    crystal_system: Optional[str] = Field(None, description="Crystal system: Triclinic, Monoclinic, Orthorhombic, Tetragonal, Trigonal, Hexagonal, Cubic")


class MakeInputSchema(BaseModel):
    """Schema for writing simulation input files."""
    task_id: str = Field(..., description="The unique ID of the task this input is for (e.g., '1-scf-gated').")
    software: Literal["QuantumESPRESSO", "VASP", "LAMMPS"] = Field(..., description="The simulation package this file is for. This helps validate the input.")
    files: Dict[str, str] = Field(..., description="A dictionary where each key is the filename (e.g., 'pw.in', 'INCAR') and the corresponding value is the *full, exact* string content to be written to that file.")
    base_path: str = Field(".", description="The base directory (taskspace) to write files into.")


# ============================================================================
# STRUCTURE I/O
# ============================================================================

def read_structure(file_path: str) -> ResultEnvelope:
    """
    Read crystal structure from file using pymatgen.

    Args:
        file_path: Path to structure file (absolute or relative to workspace)

    Returns:
        ResultEnvelope containing Structure model
    """
    _envelope_base = {"provenance": {"tool": "io.read_structure", "version": "1.0"}}

    try:
        from pymatgen.core import Structure as PymatgenStructure

        # Resolve path
        resolved_path = resolve_path(file_path)

        # Check existence
        if not resolved_path.exists():
            return ResultEnvelope(ok=False, errors=[f"Structure file not found: {file_path} (resolved to: {resolved_path})"], **_envelope_base)

        # Read structure
        pmg_struct = PymatgenStructure.from_file(str(resolved_path))

        # Convert to our Structure model
        # Flatten cell parameters for Gemini compatibility
        lattice_matrix = pmg_struct.lattice.matrix
        flattened_cell = [float(val) for row in lattice_matrix for val in row]

        structure = Structure(
            atoms=[
                Atom(element=str(site.specie), position=list(site.frac_coords))
                for site in pmg_struct
            ],
            cell_parameters=flattened_cell
        )

        return ResultEnvelope(
            ok=True,
            data={
                "structure": structure.model_dump(),
                "summary": f"Read structure from {Path(file_path).name}"
            },
            **_envelope_base
        )
    except Exception as e:
        return ResultEnvelope(ok=False, errors=[f"Failed to read structure: {str(e)}"], **_envelope_base)


def scan_pseudopotentials(pp_directory: str) -> ResultEnvelope:
    """
    Scan directory for QE pseudopotential files and create element mapping.
    Select appropriate PP directory from plan.pp_paths based on task requirements.

    Args:
        pp_directory: Directory path containing .upf/.UPF files

    Returns:
        ResultEnvelope containing pp_map: Dict[element, filename]
        Example: {"Mo": "Mo_ONCV_PBE-1.2.upf", "S": "S.pbe-n-rrkjus_psl.1.0.0.UPF"}
    """
    try:
        pp_path = resolve_path(pp_directory)
        if not pp_path.exists():
            raise FileNotFoundError(f"Directory {pp_directory} does not exist (resolved to: {pp_path})")

        # Find all .upf and .UPF files
        pp_files = list(pp_path.glob("*.upf")) + list(pp_path.glob("*.UPF"))

        # Create element → filename mapping
        pp_map = {}
        # Pattern matches element at start: Mo.upf, Mo_ONCV_PBE-1.2.upf, Mo.pbe-spn-rrkjus_psl.1.0.0.UPF
        element_pattern = re.compile(r'^([A-Z][a-z]?)[\._\-]')

        for pp_file in pp_files:
            filename = pp_file.name
            match = element_pattern.match(filename)
            if match:
                element = match.group(1)
                # If multiple PPs for same element, prefer shorter names (simpler)
                if element not in pp_map or len(filename) < len(pp_map[element]):
                    pp_map[element] = filename

        # Check if any pseudopotentials were found
        if not pp_map:
            return ResultEnvelope(
                ok=False,
                errors=[f"No pseudopotential files found in directory: {pp_directory}"],
                warnings=["Ensure directory contains .upf or .UPF files with element prefixes (e.g., Mo.upf, S_ONCV.UPF)"],
                provenance={"tool": "io.scan_pseudopotentials", "version": "1.0"}
            )

        return ResultEnvelope(
            ok=True,
            data={
                "pp_map": pp_map,
                "summary": f"Found {len(pp_map)} pseudopotentials"
            },
            provenance={"tool": "io.scan_pseudopotentials", "version": "1.0"}
        )
    except Exception as e:
        return ResultEnvelope(
            ok=False,
            errors=[f"Failed to scan pseudopotentials: {str(e)}"],
            provenance={"tool": "io.scan_pseudopotentials", "version": "1.0"}
        )


def search_materials_project(
    query: Union[Dict[str, Any], str],
    output_path: str
) -> ResultEnvelope:
    """
    Search Materials Project and download the most stable structure.

    Args:
        query: Search parameters - Dict or string representation with these fields:
            - material_id: Direct MP ID lookup (e.g., 'mp-1234', 'mvc-5678')
            - formula: Chemical formula (e.g., 'MoS2', 'Fe2O3')
            - band_gap: Band gap range in eV, tuple (min, max)
            - energy_above_hull: Energy range in eV/atom, tuple (min, max)
            - spacegroup_number: Space group number (1-230)
            - crystal_system: Triclinic, Monoclinic, Orthorhombic, Tetragonal,
                             Trigonal, Hexagonal, or Cubic
        output_path: Where to save CIF structure file

    Examples:
        query={'material_id': 'mp-1023924'}
        query="{'formula': 'MoS2', 'band_gap': (1.0, 2.0)}"

    Returns:
        ResultEnvelope with structure metadata and file path
    """
    from mp_api.client import MPRester
    from .core import ensure_dict
    import yaml

    try:
        # Handle string representations of dict parameters
        query = ensure_dict(query, "query")
        if query is None:
            return ResultEnvelope(
                ok=False,
                errors=["Invalid query format. Expected dict with MaterialQuery fields."],
                provenance={"tool": "io.search_materials_project", "version": "1.0"}
            )

        # Convert dict to MaterialQuery
        query = MaterialQuery(**query)

        # Load configuration
        config_path = Path(__file__).parent.parent / "profiles" / "llm_config.yaml"
        with open(config_path) as f:
            config = yaml.safe_load(f)

        # Get API key
        mp_config = config.get('materials_project', {})
        api_key_str = mp_config.get('api_key')
        max_results = mp_config.get('max_results', 5)

        # Resolve environment variable
        if api_key_str and api_key_str.startswith('${') and api_key_str.endswith('}'):
            env_var = api_key_str[2:-1]
            api_key = os.environ.get(env_var)
        else:
            api_key = api_key_str

        # Build search parameters
        search_params = {}

        # Handle direct material_id lookup
        if query.material_id:
            search_params['material_ids'] = [query.material_id]
        else:
            # Build search criteria
            if query.formula:
                search_params['formula'] = query.formula
            if query.band_gap:
                search_params['band_gap'] = query.band_gap
            if query.energy_above_hull:
                search_params['energy_above_hull'] = query.energy_above_hull
            if query.spacegroup_number:
                search_params['spacegroup_number'] = query.spacegroup_number
            if query.crystal_system:
                search_params['crystal_system'] = query.crystal_system

        # Limit results
        search_params['num_chunks'] = 1
        search_params['chunk_size'] = max_results

        # Execute search
        with MPRester(api_key) as mpr:
            materials = mpr.materials.summary.search(**search_params)

        if not materials:
            return ResultEnvelope(
                ok=False,
                errors=["No structures found matching the search criteria"],
                provenance={"tool": "io.search_materials_project", "version": "1.0"}
            )

        # Select most stable structure (lowest energy_above_hull)
        if len(materials) > 1:
            materials.sort(key=lambda m: m.energy_above_hull if m.energy_above_hull is not None else float('inf'))

        selected = materials[0]
        structure = selected.structure

        # Resolve output path using common pattern
        full_path = resolve_path(output_path)
        full_path.parent.mkdir(parents=True, exist_ok=True)

        # Save as CIF
        structure.to(filename=str(full_path), fmt="cif")

        # Return success with metadata (following pattern from other MCP tools)
        return ResultEnvelope(
            ok=True,
            data={
                "material_id": str(selected.material_id),
                "formula": selected.formula_pretty,
                "band_gap": selected.band_gap,
                "energy_above_hull": selected.energy_above_hull,
                "is_stable": selected.is_stable,
                "num_sites": selected.nsites,
                "file_path": str(output_path),
                "file_type": "structure",
                "summary": f"Downloaded {selected.formula_pretty} structure (mp-id: {selected.material_id})"
            },
            provenance={"tool": "io.search_materials_project", "version": "1.0"}
        )

    except Exception as e:
        return ResultEnvelope(
            ok=False,
            errors=[f"API request failed: {str(e)}"],
            provenance={"tool": "io.search_materials_project", "version": "1.0"}
        )


# ============================================================================
# INPUT FILE GENERATION
# ============================================================================


def make_input(input_data: MakeInputSchema) -> ResultEnvelope:
    """
    Writes one or more simulation input files to the task directory.

    This function takes a dictionary of filenames and their complete string
    content and writes them to disk in the specified `base_path`.

    You are responsible for generating the *full, exact, and syntactically
    correct* content for each file required by the specified `software`.
    All parameters must be inferred from the ComputationalPlan and directives.

    **CRITICAL:** For structural data (e.g., `ATOMIC_POSITIONS`,
    `CELL_PARAMETERS`, `ATOMIC_SPECIES`, `POSCAR` data) and
    pseudopotential information, you MUST use the data provided by
    previous tool calls (like `read_structure` and `scan_pseudopotentials`).
    Do not invent this data; embed it directly into the file strings.

    Args:
        input_data: MakeInputSchema containing task_id, software, base_path,
                    and the 'files' dictionary.

    Returns:
        ResultEnvelope with the paths of the files that were written.

    ---
    ### Example 1: QuantumESPRESSO (Single File)

    - All namelists (`&CONTROL`, `&SYSTEM`, etc.) and cards
      (`ATOMIC_POSITIONS`, etc.) are formatted into a single string
      for the `pw.in` file.

    ```python
    MakeInputSchema(
        task_id="1-scf-qe",
        software="QuantumESPRESSO",
        base_path="tasks/1-scf-qe",
        files={
            "pw.in": \"\"\"&CONTROL
  calculation = 'scf'
  prefix = 'mos2'
  restart_mode = 'from_scratch'
  outdir = './tmp'
/
&SYSTEM
  ibrav = 0
  nat = 3
  ntyp = 2
  ecutwfc = 60
  ecutrho = 240
  occupations = 'smearing'
  smearing = 'gaussian'
  degauss = 0.01
/
&ELECTRONS
  conv_thr = 1e-8
  mixing_beta = 0.7
/
ATOMIC_SPECIES
Mo  95.96  Mo.pbe-n-kjpaw_psl.1.0.0.UPF
S   32.06  S.pbe-n-kjpaw_psl.1.0.0.UPF
ATOMIC_POSITIONS crystal
Mo   0.333333333   0.666666667   0.500000000
S    0.333333333   0.666666667   0.621000000
S    0.333333333   0.666666667   0.379000000
CELL_PARAMETERS angstrom
 3.180000000   0.000000000   0.000000000
-1.590000000   2.753960784   0.000000000
 0.000000000   0.000000000  20.000000000
K_POINTS automatic
12 12 1 0 0 0
\"\"\"
        }
    )
    ```

    ---
    ### Example 2: VASP (Multiple Files)

    - The `files` dictionary contains separate entries for `INCAR`,
      `KPOINTS`, and `POSCAR`.

    ```python
    MakeInputSchema(
        task_id="1-scf-vasp",
        software="VASP",
        base_path="tasks/1-scf-vasp",
        files={
            "INCAR": \"\"\"SYSTEM = MoS2
ENCUT = 450
ISMEAR = 0
SIGMA = 0.05
\"\"\",
            "KPOINTS": \"\"\"Automatic mesh
0
Monkhorst-Pack
12 12 1
0 0 0
\"\"\",
            "POSCAR": \"\"\"MoS2 Monolayer
1.0
 3.180000000   0.000000000   0.000000000
-1.590000000   2.753960784   0.000000000
 0.000000000   0.000000000  20.000000000
Mo S
1 2
Direct
 0.333333333   0.666666667   0.500000000
 0.333333333   0.666666667   0.621000000
 0.333333333   0.666666667   0.379000000
\"\"\"
        }
    )
    ```

    ---
    ### Example 3: LAMMPS (Single Script File)

    - Variables and commands are combined into one script file
      (e.g., `in.run`).

    ```python
    MakeInputSchema(
        task_id="1-md-lammps",
        software="LAMMPS",
        base_path="tasks/1-md-lammps",
        files={
            "in.run": \"\"\"# Simulation variables
variable temp equal 300
variable press equal 1.0
variable timestep_val equal 0.001

# Setup
units           metal
neighbor        2.0 bin
neigh_modify    delay 10

# Setup potential
pair_style      eam/alloy
pair_coeff      * * Al-Cu.eam.alloy Al Cu

# Run
timestep        ${timestep_val}
fix             1 all npt temp ${temp} ${temp} 0.5 iso ${press} ${press} 5.0
run             10000
\"\"\"
        }
    )
    ```
    """
    _envelope_base = {"provenance": {"tool": "io.make_input", "version": "4.0"}}

    try:
        # Validate base_path is within workspace
        resolved_base = resolve_path(input_data.base_path)
        valid, error = validate_workspace_path(str(resolved_base), "base_path")
        if not valid:
            return ResultEnvelope(ok=False, errors=[error or "Base path validation failed"], **_envelope_base)

        # Write files to disk
        written_files = []
        resolved_base.mkdir(parents=True, exist_ok=True)

        for filename, content in input_data.files.items():
            file_path = resolved_base / filename
            with open(file_path, "w") as f:
                f.write(content)
            written_files.append(filename)

        return ResultEnvelope(
            ok=True,
            data={
                "file_paths": [str(resolved_base / f) for f in written_files],
                "file_type": f"{input_data.software.lower()}_input",
                "summary": f"Wrote {len(written_files)} input file(s) for task {input_data.task_id}: {', '.join(written_files)}"
            },
            **_envelope_base
        )

    except Exception as e:
        return ResultEnvelope(
            ok=False,
            errors=[f"Error writing files to {input_data.base_path}: {str(e)}"],
            **_envelope_base
        )


# ============================================================================
# OUTPUT PARSING
# ============================================================================

def collect_xml_outputs() -> ResultEnvelope:
    """
    Collect QE XML outputs and store in workspace-local SQLite database.
    Database location: workspace/.store/qe_outputs.db

    Args:
        None - automatically searches in AGENT_WORKSPACE

    Returns:
        ResultEnvelope with collected results and artifacts
    """
    from .store import QEOutputStore
    import sys
    # Import encode_artifact from agent module
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    from agent.state import encode_artifact

    # qeschema is required for this function
    # (imports are at module level now)

    # Initialize workspace-local store (uses AGENT_WORKSPACE automatically)
    workspace_path = resolve_path(".")
    store = QEOutputStore()

    # Find all data-file-schema.xml files
    xml_files = list(workspace_path.glob("**/*.save/data-file-schema.xml"))

    if not xml_files:
        return ResultEnvelope(
            ok=True,
            data={
                "collected": [],
                "total_stored": 0,
                "database": str(store.db_path),
                "artifacts": []
            },
            warnings=["No QE XML output files found"],
            provenance={"tool": "io.collect_xml_outputs", "version": "2.0"}
        )

    artifacts = []
    stored_results = []
    warnings = []

    for xml_path in xml_files:
        try:
            # Read raw XML text
            with open(xml_path, 'r', encoding='utf-8') as f:
                raw_xml = f.read()

            # Parse with qeschema (skip validation for compatibility with all QE versions)
            pw_document = qeschema.PwDocument()
            pw_document.read(str(xml_path), validation='skip')

            # Extract task name from path structure
            # Examples:
            # workspace/scf/MoS2.save/data-file-schema.xml -> task_name = "scf"
            # workspace/MoS2.save/data-file-schema.xml -> task_name = "main"
            try:
                relative = xml_path.relative_to(workspace_path)
                parts = relative.parts
                if len(parts) > 2:  # Has subdirectory
                    task_name = parts[0]
                else:  # Direct in workspace
                    task_name = "main"
            except:
                task_name = "unknown"

            # Extract computational results using PwDocument built-in methods
            parsed_data = {}

            # Get total energy (in Hartree units)
            try:
                parsed_data['total_energy'] = pw_document.get_total_energy()
            except:
                parsed_data['total_energy'] = None

            # Get atomic positions and symbols
            try:
                symbols, positions = pw_document.get_atomic_positions()
                parsed_data['atomic_symbols'] = symbols
                parsed_data['atomic_positions'] = positions
            except:
                parsed_data['atomic_symbols'] = None
                parsed_data['atomic_positions'] = None

            # Get cell parameters (in Bohr units)
            try:
                parsed_data['cell_parameters'] = pw_document.get_cell_parameters()
            except:
                parsed_data['cell_parameters'] = None

            # Get stress tensor
            try:
                stress = pw_document.get_stress()
                parsed_data['stress'] = stress
                # Calculate pressure from stress tensor (pressure = -trace(stress)/3) in kbar
                if stress is not None:
                    # Stress is a 3x3 matrix, calculate trace
                    trace = stress[0][0] + stress[1][1] + stress[2][2]
                    parsed_data['pressure'] = -trace / 3.0
                else:
                    parsed_data['pressure'] = None
            except:
                parsed_data['stress'] = None
                parsed_data['pressure'] = None

            # Get forces
            try:
                symbols_f, forces = pw_document.get_forces()
                parsed_data['forces'] = forces
                # Update symbols if not already set
                if not parsed_data['atomic_symbols']:
                    parsed_data['atomic_symbols'] = symbols_f
            except:
                parsed_data['forces'] = None

            # Get k-points
            try:
                parsed_data['k_points'] = pw_document.get_k_points()
            except:
                parsed_data['k_points'] = None

            # Get KS eigenvalues (in Hartree units)
            try:
                parsed_data['eigenvalues'] = pw_document.get_ks_eigenvalues()
            except:
                parsed_data['eigenvalues'] = None

            # Extract convergence status and Fermi energy
            # These properties don't have built-in methods in PwDocument
            try:
                parsed_dict = pw_document.to_dict(validation='skip')
                output = parsed_dict.get('qes:espresso', {}).get('output', {})

                # Get SCF convergence status
                conv_info = output.get('convergence_info', {})
                scf_conv = conv_info.get('scf_conv', {})
                parsed_data['converged'] = scf_conv.get('convergence_achieved', False)

                # Get Fermi energy (in eV)
                band_structure = output.get('band_structure', {})
                parsed_data['fermi_energy'] = band_structure.get('fermi_energy')

                # Note: pressure can be calculated from stress tensor if needed (pressure = -trace(stress)/3)
                # The stress tensor is already extracted via get_stress() method above
            except Exception as e:
                # Fallback if XML structure is different or parsing fails
                parsed_data['converged'] = None  # Use None instead of False to indicate unknown
                parsed_data['fermi_energy'] = None

            # Store in SQLite
            record_id = store.store_output(
                task_name=task_name,
                file_path=str(xml_path),
                raw_xml=raw_xml,
                parsed_data=parsed_data
            )

            # Add to results
            artifacts.append(encode_artifact("qe_xml", str(xml_path)))
            stored_results.append({
                'task': task_name,
                'converged': parsed_data['converged'],
                'energy': parsed_data['total_energy'],
                'stored_id': record_id
            })

        except Exception as e:
            warnings.append(f"Failed to process {xml_path}: {str(e)}")
            continue

    return ResultEnvelope(
        ok=True,
        data={
            "collected": stored_results,
            "total_stored": len(stored_results),
            "database": str(store.db_path),
            "artifacts": artifacts,
            "summary": f"Collected {len(stored_results)} QE outputs"
        },
        warnings=warnings,
        provenance={"tool": "io.collect_xml_outputs", "version": "2.0"}
    )


def extract_field_paths(obj, prefix=""):
    """Extract all navigable field paths from nested dict/list structure.

    Returns sorted unique paths with markers:
    - '[]' for list elements that can be indexed
    - '$' for XML text content
    - '@name' for XML attributes
    """
    paths = []

    if isinstance(obj, dict):
        for key, value in obj.items():
            current_path = f"{prefix}.{key}" if prefix else key

            if isinstance(value, (list, tuple)) and value:
                paths.append(f"{current_path}[]")
                if isinstance(value[0], (dict, list)):
                    paths.extend(extract_field_paths(value[0], f"{current_path}[]"))
            elif isinstance(value, dict):
                paths.extend(extract_field_paths(value, current_path))
            else:
                paths.append(current_path)

    return paths


def query_qe_outputs(
    task_ids: Union[str, List[str]],
    key: str,
    show_fields: bool = False
) -> ResultEnvelope:
    """
    Query stored QE outputs from workspace database with intelligent extraction.

    This function implements a 2-tier extraction strategy:
    1. Database lookup: Try to retrieve from SQLite columns (for predefined properties)
    2. Path-based XML extraction: Extract from parsed XML using dot-notation paths (for custom properties)

    When show_fields=True, returns all available field paths instead of extracting a specific key

    Available predefined properties (stored in database):
    PROPERTY_MAP = {
        'total_energy': 'Total energy (hartree) - scalar float',
        'atomic_positions': 'Atomic positions (crystal) - (symbols, positions) tuple, Nx3 array',
        'atomic_symbols': 'Element symbols - list of N strings',
        'cell_parameters': 'Cell vectors (bohr) - 3x3 array [a1, a2, a3]',
        'stress': 'Stress tensor (kbar) - 3x3 symmetric matrix',
        'forces': 'Forces on atoms (Ry/bohr) - (symbols, forces) tuple, Nx3 array',
        'k_points': 'K-point coordinates (crystal) - Mx3 array',
        'eigenvalues': 'KS eigenvalues (hartree) - MxN array (M k-points, N bands)',
        'converged': 'SCF convergence status (boolean)',
        'fermi_energy': 'Fermi level (eV) - scalar or None',
        'pressure': 'Pressure from stress (kbar) - scalar'
    }

    Custom path examples (extracted from XML):
    - 'qes:espresso.output.band_structure.nbnd': Number of bands
    - 'qes:espresso.output.band_structure.nbnd_up': Spin-up bands (if magnetic)
    - 'qes:espresso.output.basis_set.ecutwfc': Wavefunction cutoff (Ry)
    - 'qes:espresso.output.magnetization.total': Total magnetization

    Path navigation supports:
    - Dot notation for nested dicts: 'output.parallel_info.nprocs'
    - Numeric indices for arrays: 'eigenvalues.0.5' (6th eigenvalue of 1st k-point)
    - Mixed paths: 'output.atomic_species.species.1.mass' (mass of 2nd species)

    Args:
        task_ids: Single task ID or list of task IDs to query
        key: Property key (predefined) or dot-notation path (custom)
        show_fields: If True, return list of all available field paths instead of extracting key

    Examples:
        # Predefined property query
        query_qe_outputs("scf", "total_energy")
        # Returns: {"scf": {"value": -152.34, "description": "Total energy (hartree) - scalar float", ...}}

        # Custom path query for parallel info
        query_qe_outputs("scf", "qes:espresso.output.parallel_info.nprocs")
        # Returns: {"scf": {"value": 24, "description": "Custom property: ...", "source": "xml_path", ...}}

        # Array indexing example
        query_qe_outputs("bands", "qes:espresso.output.band_structure.ks_energies.k_point.0.vector")
        # Returns k-point vector for first k-point

        # Discover available fields
        query_qe_outputs("scf", "any_key", show_fields=True)
        # Returns: {"scf": {"field_paths": [...], "usage": "...", ...}}
    """
    from .store import QEOutputStore
    import numpy as np

    # Property mappings with descriptions (unit included in description)
    PROPERTY_MAP = {
        'total_energy': 'Total energy (hartree) - scalar float',
        'atomic_positions': 'Atomic positions (crystal) - (symbols, positions) tuple, Nx3 array',
        'atomic_symbols': 'Element symbols - list of N strings',
        'cell_parameters': 'Cell vectors (bohr) - 3x3 array [a1, a2, a3]',
        'stress': 'Stress tensor (kbar) - 3x3 symmetric matrix',
        'forces': 'Forces on atoms (Ry/bohr) - (symbols, forces) tuple, Nx3 array',
        'k_points': 'K-point coordinates (crystal) - Mx3 array',
        'eigenvalues': 'KS eigenvalues (hartree) - MxN array (M k-points, N bands)',
        'converged': 'SCF convergence status (boolean)',
        'fermi_energy': 'Fermi level (eV) - scalar or None',
        'pressure': 'Pressure from stress (kbar) - scalar'
    }

    def navigate_dict_path(data: Dict, path: str) -> Any:
        """Navigate dict using dot notation path.

        Examples:
            'parallel_info.nprocs' → data['parallel_info']['nprocs']
            'bands.0.eigenvalues' → data['bands'][0]['eigenvalues']
            'qes:espresso.output.timing_info.total.wall' → nested dict navigation

        Args:
            data: Dictionary to navigate
            path: Dot-separated path with optional array indices

        Returns:
            Value at path or None if not found
        """
        try:
            parts = path.split('.')
            current = data

            for part in parts:
                if part.isdigit():
                    # Array index
                    current = current[int(part)]
                else:
                    # Dict key
                    current = current[part]

            return current
        except (KeyError, IndexError, TypeError):
            return None

    def extract_property(row_data, prop_key, property_info):
        """Extract property from database or XML using path-based access."""
        # Tier 1: Database column lookup (for predefined properties)
        value = row_data.get(prop_key)  # Use prop_key directly
        if value is not None:
            result = {
                'value': value,
                'description': property_info if isinstance(property_info, str) else f'Property: {prop_key}'
            }
            # Add shape info for arrays
            if isinstance(value, (list, np.ndarray)):
                try:
                    shape = np.array(value).shape
                    result['shape'] = list(shape)
                except:
                    pass
            return result

        # Tier 2: Path-based extraction from parsed XML (for custom paths)
        # Always have raw_xml from collect_xml_outputs, let it fail naturally if not
        try:
            # Parse XML to dict using xmltodict (no validation issues)
            parsed_dict = xmltodict.parse(row_data['raw_xml'])

            # Navigate using dot-notation path
            value = navigate_dict_path(parsed_dict, prop_key)

            if value is not None:
                result = {
                    'value': value,
                    'description': f'Custom property: {prop_key}',
                    'source': 'xml_path'
                }

                # Add shape info for arrays
                if isinstance(value, (list, np.ndarray)):
                    try:
                        shape = np.array(value).shape
                        result['shape'] = list(shape)
                    except:
                        pass

                return result
        except Exception:
            # XML parsing or path navigation failed
            pass

        # Extraction failed
        return None

    # Initialize store
    store = QEOutputStore()

    # Ensure task_ids is a list
    if isinstance(task_ids, str):
        task_ids = [task_ids]

    # Handle field discovery request (only for first task)
    if show_fields:
        first_task = task_ids[0]
        latest = store.get_latest(first_task)

        if not latest:
            return ResultEnvelope(
                ok=False,
                errors=[f"Task '{first_task}' not found in database"],
                warnings=["Check task name or run collect_xml_outputs first"],
                data={'task_id': first_task},
                provenance={"tool": "io.query_qe_outputs", "version": "1.0"}
            )

        # Parse XML using xmltodict
        parsed_dict = xmltodict.parse(latest.get('raw_xml'))
        field_paths = sorted(set(extract_field_paths(parsed_dict)))

        # Return immediately with field paths
        return ResultEnvelope(
            ok=True,
            data={
                'task_id': first_task,
                'field_paths': field_paths,
                'total_fields': len(field_paths),
                'usage': (
                    "Field paths for QE XML navigation: use dot notation to traverse nested structure. "
                    "Markers: '[]'=list (use index), '#text'=XML text content, '@name'=XML attribute. "
                    "Example: 'output.atoms[].position' → data['output']['atoms'][0]['position']"
                ),
                'timestamp': latest.get('timestamp')
            },
            provenance={"tool": "io.query_qe_outputs", "version": "1.0"}
        )

    # Process normal property extraction queries
    results = {}
    tasks_found = 0

    for task_id in task_ids:
        # Get latest entry for task
        latest = store.get_latest(task_id)

        if not latest:
                # Task not found in database
            return ResultEnvelope(
                ok=False,
                errors=[f"Task '{task_id}' not found in database"],
                warnings=["Check task name or run collect_xml_outputs first"],
                data={
                    'task_id': task_id,
                    'available_tasks': store.get_task_list() if hasattr(store, 'get_task_list') else []
                },
                provenance={"tool": "io.query_qe_outputs", "version": "1.0"}
            )

        tasks_found += 1

        # Get property description (simple string now)
        property_info = PROPERTY_MAP.get(key, f'Custom property: {key}')

        # Extract the property using 2-tier strategy
        extracted = extract_property(latest, key, property_info)

        if extracted:
            extracted['timestamp'] = latest.get('timestamp')
            results[task_id] = extracted
        else:
            # Extraction failed from both database and XML path - return immediately
            return ResultEnvelope(
                ok=False,
                errors=[f"Unable to extract '{key}' from task '{task_id}'"],
                warnings=[
                    "The requested field could not be found in database or XML.",
                    "Use show_fields=True to see all available field paths."
                ],
                data={
                    'task_id': task_id,
                    'requested_key': key,
                    'suggestion': f"query_qe_outputs('{task_id}', key='any', show_fields=True)"
                },
                provenance={"tool": "io.query_qe_outputs", "version": "1.0"}
            )

    # Only reached when show_fields=False (show_fields returns early)
    return ResultEnvelope(
        ok=True,
        data={
            'results': results,
            'query': {
                'key': key,
                'tasks_found': tasks_found
            },
            'summary': f"Retrieved '{key}' for {tasks_found} task(s)"
        },
        provenance={"tool": "io.query_qe_outputs", "version": "1.0"}
    )
