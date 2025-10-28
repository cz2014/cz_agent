"""
I/O tools for computational workflows: structure reading, input generation, and output parsing.

This module provides:
1. Structured input file generation (make_input) - namelists + cards schema
2. File reading (read_files) - read any file with safety guards
3. Pseudopotential scanning (scan_pseudopotentials)
4. Materials Project integration (search_materials_project)
5. Output parsing and querying (collect_xml_outputs, query_qe_outputs)

Design: Hybrid approach for input generation - LLM generates structured JSON,
Python rendering guarantees correct syntax for QE/VASP/LAMMPS.
"""
import os
import re
from pathlib import Path
from typing import Dict, List, Optional, Any, Union, Tuple, Literal
from pydantic import BaseModel, Field

from .core import ResultEnvelope, resolve_path, validate_workspace_path


# ============================================================================
# SCHEMAS
# ============================================================================

class MaterialQuery(BaseModel):
    """Query parameters for Materials Project search."""
    formula: Optional[str] = Field(None, description="Chemical formula e.g. 'MoS2'")
    material_id: Optional[str] = Field(None, description="MP ID e.g. 'mp-1234', can be found in ComputationalPlan.materials.material_id")
    band_gap: Optional[Tuple[float, float]] = Field(None, description="Band gap range (min, max) in eV")
    energy_above_hull: Optional[Tuple[float, float]] = Field(None, description="Energy above hull range in eV/atom")
    spacegroup_number: Optional[int] = Field(None, description="Space group number")
    crystal_system: Optional[str] = Field(None, description="Crystal system: Triclinic, Monoclinic, Orthorhombic, Tetragonal, Trigonal, Hexagonal, Cubic")


class ScanPseudopotentialsSchema(BaseModel):
    """Schema for scanning pseudopotential files."""
    pp_directory: str = Field(..., description="Root directory path containing pseudopotential files")
    element_list: List[str] = Field(..., description="List of chemical element symbols to search for (e.g., ['Mo', 'S'])")


class MakeInputSchema(BaseModel):
    """Schema for writing simulation input files."""
    task_id: str = Field(..., description="The unique ID of the task this input is for (e.g., '1-scf-gated').")
    software: Literal["QuantumESPRESSO", "VASP", "LAMMPS"] = Field(..., description="The simulation package this file is for. This helps validate the input.")
    files: Dict[str, str] = Field(..., description="A dictionary where each key is the filename (e.g., 'pw.in', 'INCAR') and the corresponding value is the *full, exact* string content to be written to that file.")
    base_path: str = Field(".", description="The base directory (taskspace) to write files into.")


# ============================================================================
# FILE I/O
# ============================================================================

def read_files(file_path: str) -> ResultEnvelope:
    """
    Read small file (< 5000 chars) and return string content. 

    Args:
        file_path: Path to file (absolute or relative to workspace)

    Example:
        Reading MoS2.cif structure file: read_files('./MoS2.cif')
    """
    _envelope_base = {"provenance": {"tool": "io.read_files", "version": "1.0"}}

    try:
        # Resolve path
        resolved_path = resolve_path(file_path)

        # Check existence
        if not resolved_path.exists():
            return ResultEnvelope(
                ok=False,
                errors=[f"File not found: {file_path} (resolved to: {resolved_path})"],
                **_envelope_base
            )

        # Check if file is binary by reading first chunk
        with open(resolved_path, 'rb') as f:
            chunk = f.read(8192)
            if b'\x00' in chunk:
                return ResultEnvelope(
                    ok=False,
                    errors=[f"Cannot read binary file: {file_path}"],
                    **_envelope_base
                )

        # Read full file as text
        with open(resolved_path, 'r', encoding='utf-8') as f:
            content = f.read()

        # Check size limit
        if len(content) > 5000:
            # Count lines for metadata
            line_count = content.count('\n') + 1
            file_size = len(content)
            file_ext = resolved_path.suffix

            return ResultEnvelope(
                ok=True,
                data={
                    "file_path": str(file_path),
                    "file_info": {
                        "size_chars": file_size,
                        "lines": line_count,
                        "extension": file_ext,
                        "name": resolved_path.name
                    },
                    "summary": f"File too large ({file_size} chars). Returning metadata only."
                },
                warnings=[f"File exceeds 5000 character limit ({file_size} chars). Only metadata returned."],
                **_envelope_base
            )

        # Return full content for small files
        return ResultEnvelope(
            ok=True,
            data={
                "content": content,
                "file_path": str(file_path),
                "size": len(content),
                "summary": f"Read {len(content)} characters from {resolved_path.name}"
            },
            **_envelope_base
        )

    except Exception as e:
        return ResultEnvelope(
            ok=False,
            errors=[f"Failed to read file: {str(e)}"],
            **_envelope_base
        )


def scan_pseudopotentials(query: Union[Dict[str, Any], str]) -> ResultEnvelope:
    """
    Scan directory recursively for QE and VASP pseudopotential files.

    Searches for pseudopotentials matching the requested element list:
    - QE format: *.upf, *.UPF files with element prefix (e.g., Mo_ONCV_PBE.upf, S.pbe.UPF)
    - VASP format: POTCAR or POTCAR.Z files in element-named subdirectories (e.g., Mo/POTCAR.Z)

    Returns all matching files for each element (no priority filtering).

    Args:
        query: Search parameters - Dict or string representation with these fields:
            - pp_directory: Root directory path containing pseudopotential files
            - element_list: List of chemical element symbols (e.g., ['Mo', 'S'])

    Returns:
        ResultEnvelope containing:
            - pp_files: Dict mapping element to list of absolute path strings
            - summary: Description of found files

    Examples:
        query={'pp_directory': '/path/to/pps', 'element_list': ['Mo', 'S']}
        Result: pp_files={'Mo': ['/path/to/pps/Mo_ONCV.upf'], 'S': ['/path/to/pps/S.pbe.UPF']}

        query={'pp_directory': '/vasp/pps', 'element_list': ['Mo', 'S']}
        Result: pp_files={'Mo': ['/vasp/pps/Mo/POTCAR.Z'], 'S': ['/vasp/pps/S/POTCAR.Z']}

        Multiple matches per element:
        Result: pp_files={'Mo': ['/path/Mo.upf', '/path/Mo/POTCAR.Z'], 'S': ['/path/S.upf']}
    """
    from .core import ensure_dict

    _envelope_base = {"provenance": {"tool": "io.scan_pseudopotentials", "version": "2.0"}}

    try:
        # Convert query to schema
        query_dict = ensure_dict(query, "query")
        if query_dict is None:
            return ResultEnvelope(
                ok=False,
                errors=["Invalid query format. Expected dict with ScanPseudopotentialsSchema fields."],
                **_envelope_base
            )

        scan_query = ScanPseudopotentialsSchema(**query_dict)

        # Resolve and validate directory
        pp_path = resolve_path(scan_query.pp_directory)
        if not pp_path.exists():
            return ResultEnvelope(
                ok=False,
                errors=[f"Directory {scan_query.pp_directory} does not exist (resolved to: {pp_path})"],
                **_envelope_base
            )

        # Build regex pattern for element matching (e.g., "Mo|S")
        elements_pattern = '|'.join(re.escape(el) for el in scan_query.element_list)
        qe_pattern = re.compile(rf'^({elements_pattern})[\._\-].*\.(upf|UPF)$')

        # Store all matching files: element → list of absolute paths
        pp_files_dict = {el: [] for el in scan_query.element_list}

        # Search for QE pseudopotentials recursively
        for pp_file in pp_path.rglob("*"):
            if not pp_file.is_file():
                continue
            match = qe_pattern.match(pp_file.name)
            if match:
                element = match.group(1)
                pp_files_dict[element].append(str(pp_file.resolve()))

        # Search for VASP pseudopotentials in element subdirectories
        for element in scan_query.element_list:
            # Look for directories matching element name
            for elem_dir in pp_path.rglob(element):
                if not elem_dir.is_dir():
                    continue
                # Check for POTCAR.Z (compressed)
                potcar_z = elem_dir / "POTCAR.Z"
                if potcar_z.is_file():
                    pp_files_dict[element].append(str(potcar_z.resolve()))
                # Check for POTCAR (uncompressed)
                potcar = elem_dir / "POTCAR"
                if potcar.is_file():
                    pp_files_dict[element].append(str(potcar.resolve()))

        # Check for missing elements
        missing_elements = []
        total_files = 0

        for element in scan_query.element_list:
            if not pp_files_dict[element]:
                missing_elements.append(element)
            else:
                total_files += len(pp_files_dict[element])

        # Check if all elements were found
        if missing_elements:
            return ResultEnvelope(
                ok=False,
                errors=[f"No pseudopotentials found for elements: {', '.join(missing_elements)}"],
                warnings=[
                    f"Searched recursively in: {pp_path}",
                    "Expected formats: Element*.upf/UPF (QE) or Element/POTCAR[.Z] (VASP)"
                ],
                **_envelope_base
            )

        return ResultEnvelope(
            ok=True,
            data={
                "pp_files": pp_files_dict,
                "summary": f"Found {total_files} pseudopotential file(s) for {len(scan_query.element_list)} element(s)"
            },
            **_envelope_base
        )

    except Exception as e:
        return ResultEnvelope(
            ok=False,
            errors=[f"Failed to scan pseudopotentials: {str(e)}"],
            **_envelope_base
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

        # Generate CIF content as string
        cif_content = structure.to(fmt="cif")

        # Save CIF to file
        with open(full_path, 'w') as f:
            f.write(cif_content)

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
                "cif_content": cif_content,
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
      `KPOINTS`, `POSCAR`, and a shell script to generate POTCAR.
    - POTCAR files must be concatenated from individual element
      pseudopotential files using the provided script.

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
\"\"\",
            "POTCAR.sh": \"\"\"#!/bin/bash
# Generate POTCAR from pseudopotential files
# For compressed POTCAR files:
zcat /path/to/pp/Mo/POTCAR.Z /path/to/pp/S/POTCAR.Z > POTCAR

# OR for uncompressed POTCAR files:
# cat /path/to/pp/Mo/POTCAR /path/to/pp/S/POTCAR > POTCAR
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
