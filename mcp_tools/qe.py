"""
Quantum ESPRESSO input generation and output parsing tools.
"""
import os
import re
import yaml
import numpy as np
from pathlib import Path
from typing import Dict, List, Optional, Any, Union, Tuple
from pydantic import BaseModel, Field

from .core import ResultEnvelope


class Atom(BaseModel):
    """Single atom in the structure."""
    element: str = Field(description="Chemical element symbol (e.g., 'Si', 'Mo', 'S')")
    position: List[float] = Field(description="Atomic position (fractional or cartesian coordinates)")
    

class Structure(BaseModel):
    """Crystal structure for QE calculations using general lattice (ibrav=0)."""
    atoms: List[Atom] = Field(description="List of atoms in the structure")

    # Lattice specification
    ibrav: int = Field(default=0, description="Bravais lattice index (0 for general lattice)")

    # Mandatory cell parameters - flattened 3x3 matrix to avoid nested list schema issues
    cell_parameters: List[float] = Field(
        description="Flattened 3x3 matrix of lattice vectors in Angstrom (9 values)"
    )

    # For ibrav>0: provide lattice parameters
    A: Optional[float] = Field(default=None, description="Lattice parameter A in Angstrom")
    B: Optional[float] = Field(default=None, description="Lattice parameter B in Angstrom")
    C: Optional[float] = Field(default=None, description="Lattice parameter C in Angstrom")
    cosAB: Optional[float] = Field(default=None, description="Cosine of angle between A and B")
    cosAC: Optional[float] = Field(default=None, description="Cosine of angle between A and C")
    cosBC: Optional[float] = Field(default=None, description="Cosine of angle between B and C")

    # Optional metadata
    formula: Optional[str] = Field(default=None, description="Chemical formula (e.g., 'MoS2')")
    source: Optional[str] = Field(default=None, description="Source of structure (file path or database ID)")


class MaterialQuery(BaseModel):
    """Query parameters for Materials Project search."""
    formula: Optional[str] = Field(None, description="Chemical formula e.g. 'MoS2'")
    material_id: Optional[str] = Field(None, description="MP ID e.g. 'mp-1234', can be found in WorkflowPlan.materials.material_id")
    band_gap: Optional[Tuple[float, float]] = Field(None, description="Band gap range (min, max) in eV")
    energy_above_hull: Optional[Tuple[float, float]] = Field(None, description="Energy above hull range in eV/atom")
    spacegroup_number: Optional[int] = Field(None, description="Space group number")
    crystal_system: Optional[str] = Field(None, description="Crystal system: Triclinic, Monoclinic, Orthorhombic, Tetragonal, Trigonal, Hexagonal, Cubic")


def read_structure(file_path: str) -> ResultEnvelope:
    """
    Read crystal structure from file using pymatgen.
    
    Args:
        file_path: Path to structure file (absolute or relative to workspace)
        
    Returns:
        ResultEnvelope containing Structure model
    """
    try:
        from pymatgen.core import Structure as PymatgenStructure
        from .core import resolve_path
        
        # Resolve path
        resolved_path = resolve_path(file_path)
        
        # Check existence
        if not resolved_path.exists():
            return ResultEnvelope(
                ok=False,
                errors=[f"Structure file not found: {file_path} (resolved to: {resolved_path})"],
                provenance={"tool": "qe.read_structure", "version": "1.0"}
            )
        
        # Read structure
        pmg_struct = PymatgenStructure.from_file(str(resolved_path))
        
        # Convert to our Structure model with ibrav=0
        # Flatten cell parameters for Gemini compatibility
        lattice_matrix = pmg_struct.lattice.matrix
        flattened_cell = [float(val) for row in lattice_matrix for val in row]
        
        structure = Structure(
            atoms=[
                Atom(element=str(site.specie), position=list(site.frac_coords))
                for site in pmg_struct
            ],
            ibrav=0,
            cell_parameters=flattened_cell,
            formula=str(pmg_struct.composition.reduced_formula),
            source=file_path
        )
        
        return ResultEnvelope(
            ok=True,
            data={
                "structure": structure.model_dump(),
                "summary": f"Read structure from {Path(file_path).name}"
            },
            provenance={"tool": "qe.read_structure", "version": "1.0"}
        )
    except Exception as e:
        # Single catch-all for any error
        return ResultEnvelope(
            ok=False,
            errors=[f"Failed to read structure: {str(e)}"],
            provenance={"tool": "qe.read_structure", "version": "1.0"}
        )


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
        from .core import resolve_path
        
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
                provenance={"tool": "scan_pseudopotentials", "version": "1.0"}
            )
        
        return ResultEnvelope(
            ok=True,
            data={
                "pp_map": pp_map,
                "summary": f"Found {len(pp_map)} pseudopotentials"
            },
            provenance={"tool": "scan_pseudopotentials", "version": "1.0"}
        )
    except Exception as e:
        return ResultEnvelope(
            ok=False,
            errors=[f"Failed to scan pseudopotentials: {str(e)}"],
            provenance={"tool": "scan_pseudopotentials", "version": "1.0"}
        )



class QEOutputParser:
    """Parse Quantum ESPRESSO output files."""
    
    def parse_scf_output(self, output_content: str) -> Dict[str, Any]:
        """Parse SCF calculation output."""
        results = {
            "converged": False,
            "final_energy": None,
            "iterations": 0,
            "forces": [],
            "stress": None,
            "timing": {},
            "errors": []
        }
        
        lines = output_content.split('\n')
        
        for i, line in enumerate(lines):
            # Check convergence
            if "convergence has been achieved" in line:
                results["converged"] = True
            
            # Extract final energy
            if "!" in line and "total energy" in line.lower():
                try:
                    energy_match = re.search(r'!\s*total energy\s*=\s*([-+]?\d*\.?\d+)', line)
                    if energy_match:
                        results["final_energy"] = float(energy_match.group(1))
                except ValueError:
                    pass
            
            # Count SCF iterations
            if "iteration #" in line:
                results["iterations"] += 1
            
            # Extract forces
            if "Forces acting on atoms" in line:
                forces = []
                j = i + 2  # Skip header
                while j < len(lines) and lines[j].strip() and "atom" in lines[j]:
                    force_match = re.findall(r'([-+]?\d*\.?\d+)', lines[j])
                    if len(force_match) >= 6:  # atom number + 3 force components
                        forces.append([float(force_match[3]), float(force_match[4]), float(force_match[5])])
                    j += 1
                results["forces"] = forces
            
            # Extract timing information
            if "PWSCF" in line and "CPU" in line:
                time_match = re.search(r'CPU\s+([\d.]+)s', line)
                if time_match:
                    results["timing"]["cpu_time"] = float(time_match.group(1))
        
        # Check for common errors
        error_patterns = [
            "convergence NOT achieved",
            "too many bands are not converged",
            "charge is wrong",
            "negative rho"
        ]
        
        for pattern in error_patterns:
            if pattern.lower() in output_content.lower():
                results["errors"].append(pattern)
        
        return results


def make_input(
    task: str,
    structure: Structure,
    params: Optional[Union[Dict, str]] = None,
    pp_map: Optional[Union[Dict[str, str], str]] = None,
    taskspace: str = "./",
    filename: str = "scf.in"
) -> ResultEnvelope:
    """
    Generate QE input file for given task and structure.
    Priority: input params > template file > hardcoded defaults.
    Mandatory params: prefix (use formula), pseudo_dir (select one from pp_paths), ecutwfc, nat (number of atoms), ntyp (number of species)

    Args:
        task: Calculation type ('scf', 'bands', 'relax', etc.)
        structure: Crystal structure for the calculation
        params: Override default parameters (optional)
        pp_map: Pseudopotential mapping element->filename (optional)
        taskspace: Output directory (default: current dir)
        filename: Output filename (default: 'scf.in')

    Returns:
        ResultEnvelope with file path and metadata
    """
    try:
        from pymatgen.io.pwscf import PWInput
        from pymatgen.core import Structure as PymatgenStructure
        from .core import resolve_path, ensure_dict
        import yaml
        
        # Handle string representations of dict parameters
        try:
            # Handle structure - convert from dict if needed
            if isinstance(structure, dict):
                structure = Structure(**structure)
            
            # Handle params and pp_map that might be strings
            params = ensure_dict(params, "params") if params else {}
            pp_map = ensure_dict(pp_map, "pp_map") if pp_map else None
        except (ValueError, SyntaxError) as e:
            return ResultEnvelope(
                ok=False,
                errors=[f"Failed to parse parameters: {str(e)}"],
                provenance={"tool": "qe.make_input", "version": "2.0"}
            )
        
        # Load config to get default template path
        config_path = Path("profiles/llm_config.yaml")
        if not config_path.exists():
            raise FileNotFoundError(f"Configuration file {config_path} does not exist")
        
        with open(config_path) as f:
            config = yaml.safe_load(f)
        default_inputs = config.get("default_qe_inputs", {})
        template_path = default_inputs.get(task, ".ref/scf.in")
        
        # Convert our Structure to pymatgen Structure
        # Validate and reshape flattened cell parameters to 3x3 matrix
        if len(structure.cell_parameters) != 9:
            raise ValueError(f"cell_parameters must have exactly 9 values, got {len(structure.cell_parameters)}")

        lattice_matrix = np.array(structure.cell_parameters).reshape(3, 3)
        pmg_struct = PymatgenStructure(
            lattice=lattice_matrix,
            species=[atom.element for atom in structure.atoms],
            coords=[atom.position for atom in structure.atoms],
            coords_are_cartesian=False
        )
        
        # Add pseudopotential properties to structure sites
        for site in pmg_struct:
            element = str(site.specie)
            # Use pp_map if provided, otherwise default
            if pp_map and element in pp_map:
                site.properties["pseudo"] = pp_map[element]
            else:
                site.properties["pseudo"] = f"{element}.UPF"  # Default
        
        # Step 1: ALWAYS start with hardcoded defaults (lowest priority)
        prefix = structure.formula or 'qe'
        pw_input = PWInput(
            structure=pmg_struct,
            control={
                'calculation': task,
                'prefix': prefix,
                'pseudo_dir': './',
                'outdir': './',
                'verbosity': 'low'
            },
            system={
                'ecutwfc': 60.0,
                'occupations': 'smearing',
                'smearing': 'Gaussian',
                'degauss': 0.01
            },
            kpoints_grid=(12, 12, 1)
        )

        # Step 2: Merge template parameters if template exists (medium priority)
        if Path(template_path).exists():
            try:
                template_input = PWInput.from_file(template_path)
                # Merge each section from template (template overrides hardcoded)
                for section in ['control', 'system', 'electrons', 'ions', 'cell']:
                    if section in template_input.sections and template_input.sections[section]:
                        pw_input.sections[section].update(template_input.sections[section])
                # Update k-points if template has them
                if hasattr(template_input, 'kpoints_grid') and template_input.kpoints_grid:
                    pw_input.kpoints_grid = template_input.kpoints_grid
                # Restore task and structure after merge (these should come from function args, not template)
                pw_input.sections['control']['calculation'] = task
                pw_input.structure = pmg_struct
            except Exception:
                # If template fails to load, keep hardcoded defaults
                pass
        
        # Apply user parameters (priority 3: user params - highest priority)
        if params:
            # Update sections with user params
            for section in ['control', 'system', 'electrons', 'ions', 'cell']:
                if section in params:
                    pw_input.sections[section].update(params[section])
            
            # Handle k_grid specially
            if 'k_grid' in params:
                pw_input.kpoints_grid = params['k_grid']
            
            # Single-level params go to system section
            system_params = {k: v for k, v in params.items() 
                            if k not in ['control', 'system', 'electrons', 
                                       'ions', 'cell', 'k_grid', 'prefix']}
            if system_params:
                pw_input.sections['system'].update(system_params)
            
            # Allow prefix override if explicitly provided by user
            if 'prefix' in params:
                pw_input.sections['control']['prefix'] = params['prefix']
        
        # Write file
        taskspace_path = resolve_path(taskspace)
        input_path = taskspace_path / filename
        
        input_path.parent.mkdir(parents=True, exist_ok=True)
        pw_input.write_file(str(input_path))
        
        return ResultEnvelope(
            ok=True,
            data={
                "file_path": str(input_path),
                "file_type": "qe_input",
                "summary": f"Generated {input_path.name}"
            },
            provenance={"tool": "qe.make_input", "version": "2.0"}
        )
        
    except Exception as e:
        return ResultEnvelope(
            ok=False,
            errors=[f"Failed to generate QE input: {str(e)}"],
            provenance={"tool": "qe.make_input", "version": "2.0"}
        )


def collect(workdir_or_files: Union[str, List[str]]) -> ResultEnvelope:
    """
    Collect and parse QE output files.
    
    Args:
        workdir_or_files: Directory path or list of output files
    
    Returns:
        ResultEnvelope with parsed results
    """
    try:
        from .core import resolve_path
        
        parser = QEOutputParser()
        results = {}
        
        if isinstance(workdir_or_files, str):
            # Scan directory for output files
            workdir = resolve_path(workdir_or_files)
            output_files = list(workdir.glob("*.out"))
        else:
            output_files = [resolve_path(f) for f in workdir_or_files]
        
        for output_file in output_files:
            if output_file.exists():
                with open(output_file, 'r') as f:
                    content = f.read()
                
                file_results = parser.parse_scf_output(content)
                results[output_file.name] = file_results
        
        # Check if any results were collected
        if not results:
            return ResultEnvelope(
                ok=False,
                errors=["No output files found or parsed successfully"],
                warnings=[f"Searched for *.out files in: {workdir_or_files}"],
                provenance={"tool": "qe.collect", "version": "1.0"}
            )
        
        return ResultEnvelope(
            ok=True,
            data={
                **results,
                "summary": f"Collected {len(results)} output files"
            },
            provenance={"tool": "qe.collect", "version": "1.0"}
        )
        
    except Exception as e:
        return ResultEnvelope(
            ok=False,
            errors=[f"Failed to collect QE outputs: {str(e)}"],
            provenance={"tool": "qe.collect", "version": "1.0"}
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
    from pymatgen.core import Structure as PymatgenStructure
    from .core import resolve_path, ensure_dict

    try:
        # Handle string representations of dict parameters
        query = ensure_dict(query, "query")
        if query is None:
            return ResultEnvelope(
                ok=False,
                errors=["Invalid query format. Expected dict with MaterialQuery fields."],
                provenance={"tool": "qe.search_materials_project", "version": "1.0"}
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
                provenance={"tool": "qe.search_materials_project", "version": "1.0"}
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
            provenance={"tool": "qe.search_materials_project", "version": "1.0"}
        )

    except Exception as e:
        return ResultEnvelope(
            ok=False,
            errors=[f"API request failed: {str(e)}"],
            provenance={"tool": "qe.search_materials_project", "version": "1.0"}
        )