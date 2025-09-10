"""
Quantum ESPRESSO input generation and output parsing tools.
"""
import re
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
    """Crystal structure for QE calculations.
    
    Supports both ibrav>0 (standard lattices) and ibrav=0 (general lattice).
    For ibrav=0, cell_parameters must be provided. 
    For some ibrav, lattice parameters except A are optional. Please provide minimal lattice parameters.
    """
    atoms: List[Atom] = Field(description="List of atoms in the structure")
    
    # Lattice specification
    ibrav: int = Field(default=0, description="Bravais lattice index (0 for general lattice)")
    
    # For ibrav=0: provide cell_parameters (flattened 3x3 matrix of lattice vectors)
    # Using flat list to avoid nested list schema issues with Gemini
    cell_parameters: Optional[List[float]] = Field(
        default=None,
        description="Flattened 3x3 matrix of lattice vectors in Angstrom (9 values: a1x,a1y,a1z,a2x,a2y,a2z,a3x,a3y,a3z)"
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
    taskspace: str = "./"
) -> ResultEnvelope:
    """
    Generate QE input file for given task and structure.
    Priority: user params > template (.ref/scf.in) > defaults.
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
        if structure.ibrav == 0 and structure.cell_parameters:
            # Use provided cell parameters for ibrav=0
            # Reshape flattened cell parameters back to 3x3 matrix
            if len(structure.cell_parameters) != 9:
                raise ValueError(f"cell_parameters must have exactly 9 values, got {len(structure.cell_parameters)}")
            lattice_matrix = np.array(structure.cell_parameters).reshape(3, 3)
            pmg_struct = PymatgenStructure(
                lattice=lattice_matrix,
                species=[atom.element for atom in structure.atoms],
                coords=[atom.position for atom in structure.atoms],
                coords_are_cartesian=False
            )
        else:
            # For ibrav>0 or missing cell_parameters, we need lattice parameters
            # This is a limitation - pymatgen requires lattice matrix
            # For now, use cell_parameters if available, otherwise raise error
            if not structure.cell_parameters:
                raise ValueError(f"No cell_parameters provided for structure")
            # Reshape flattened cell parameters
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
        
        # Try to read default template file (priority 2: default file params)
        if Path(template_path).exists():
            try:
                # Load template as base
                pw_input = PWInput.from_file(template_path)
                # Update structure from user input
                pw_input.structure = pmg_struct
                
                # Update calculation type based on task
                pw_input.sections['control']['calculation'] = task
                
                # Use chemical formula as default prefix
                prefix = structure.formula or 'qe'
                pw_input.sections['control']['prefix'] = prefix
            except Exception:
                # Template parsing failed (e.g., ibrav>0 templates), create from scratch
                pw_input = None
        else:
            pw_input = None
            
        if pw_input is None:
            # No template - use hardcoded defaults (priority 1: hardcoded params)
            prefix = structure.formula or 'qe'
            control = {'calculation': task, 'prefix': prefix}
            system = {'ecutwfc': 60.0}
            electrons = {}
            k_grid = (12, 12, 1)
            
            pw_input = PWInput(
                structure=pmg_struct,
                control=control,
                system=system,
                electrons=electrons,
                kpoints_grid=k_grid
            )
        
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
        prefix = pw_input.sections.get('control', {}).get('prefix', 'qe')
        input_filename = f"{prefix}.in"
        taskspace_path = resolve_path(taskspace)
        input_path = taskspace_path / input_filename
        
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