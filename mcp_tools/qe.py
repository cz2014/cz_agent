"""
Quantum ESPRESSO input generation and output parsing tools.
"""
import os
import re
import json
import hashlib
from pathlib import Path
from typing import Dict, List, Optional, Any, Union, Tuple, Literal

from .core import ResultEnvelope


class QEInputGenerator:
    """Generate Quantum ESPRESSO input files."""
    
    # Standard pseudopotentials mapping
    PP_MAPPING = {
        "H": {"file": "H.upf", "mass": 1.008},
        "Li": {"file": "Li.upf", "mass": 6.941},
        "C": {"file": "C.upf", "mass": 12.011},
        "N": {"file": "N.upf", "mass": 14.007},
        "O": {"file": "O.upf", "mass": 15.999},
        "S": {"file": "S.upf", "mass": 32.060},
        "Mo": {"file": "Mo.upf", "mass": 95.940},
        "Te": {"file": "Te.upf", "mass": 127.600},
        "W": {"file": "W.upf", "mass": 183.840},
        "Se": {"file": "Se.upf", "mass": 78.960},
    }
    
    # Common crystal structures
    STRUCTURES = {
        "mos2_monolayer": {
            "ibrav": 4,
            "A": 3.16,
            "C": 20.0,
            "atoms": [
                {"element": "Mo", "pos": [0.333333, 0.666667, 0.5]},
                {"element": "S", "pos": [0.666667, 0.333333, 0.421]},
                {"element": "S", "pos": [0.666667, 0.333333, 0.579]},
            ]
        }
    }
    
    def generate_scf_input(
        self,
        structure: str,
        prefix: str = "pwscf",
        ecutwfc: float = 60.0,
        k_grid: Tuple[int, int, int] = (12, 12, 1),
        xc_functional: str = "pbe",
        **kwargs
    ) -> str:
        """Generate SCF input file content."""
        
        if structure not in self.STRUCTURES:
            raise ValueError(f"Unknown structure: {structure}")
        
        struct = self.STRUCTURES[structure]
        
        # Control section
        control = f"""&control
 calculation = 'scf'
 prefix = '{prefix}'
 pseudo_dir = './'
 outdir = './'
 verbosity = 'low'
 etot_conv_thr = 1.0D-6
 forc_conv_thr = 1.0D-5
/"""
        
        # System section
        nat = len(struct["atoms"])
        ntyp = len(set(atom["element"] for atom in struct["atoms"]))
        
        system = f"""&system
 ibrav = {struct["ibrav"]}
 A = {struct["A"]}
 C = {struct["C"]}
 nat = {nat}
 ntyp = {ntyp}
 ecutwfc = {ecutwfc}
"""
        
        # Add DFT+D2 for layered materials
        if "mos2" in structure.lower():
            system += " vdw_corr = 'grimme-d2'\n"
        
        system += "/"
        
        # Electrons section
        electrons = """&electrons
 electron_maxstep = 300
 mixing_beta = 0.7d0
 conv_thr = 1.0e-8
 diagonalization = 'david'
/"""
        
        # Atomic species
        species = set(atom["element"] for atom in struct["atoms"])
        species_section = "\nATOMIC_SPECIES\n"
        for element in sorted(species):
            if element in self.PP_MAPPING:
                pp_info = self.PP_MAPPING[element]
                species_section += f"{element:<4} {pp_info['mass']:<10.3f} {pp_info['file']}\n"
        
        # Atomic positions
        positions_section = "\nATOMIC_POSITIONS crystal\n"
        for atom in struct["atoms"]:
            elem = atom["element"]
            x, y, z = atom["pos"]
            positions_section += f"{elem:<4} {x:15.9f} {y:15.9f} {z:15.9f}\n"
        
        # K-points
        kx, ky, kz = k_grid
        kpoints_section = f"\nK_POINTS automatic\n{kx} {ky} {kz} 0 0 0\n"
        
        # Combine all sections
        input_content = f"{control}\n{system}\n{electrons}\n{species_section}{positions_section}{kpoints_section}"
        
        return input_content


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
    structure: Union[str, Dict],
    params: Optional[Dict] = None,
    workspace: str = "./",
    mode: Literal["plan", "execute"] = "execute"
) -> ResultEnvelope:
    """
    Generate QE input files and manifest.
    
    Args:
        task: Type of calculation ('scf', 'relax', 'nscf', 'bands')
        structure: Structure identifier or custom structure dict
        params: Calculation parameters (ecutwfc, k-grid, etc.)
        workspace: Working directory path
        mode: 'plan' for validation/preview only, 'execute' for actual file creation
    
    Returns:
        ResultEnvelope with input file information or preview
    """
    try:
        generator = QEInputGenerator()
        params = params or {}
        
        # Set default parameters
        defaults = {
            "ecutwfc": 60.0,
            "k_grid": (12, 12, 1),
            "prefix": "pwscf",
            "xc_functional": "pbe"
        }
        defaults.update(params)
        
        if task == "scf":
            if isinstance(structure, str):
                input_content = generator.generate_scf_input(structure, **defaults)
            else:
                raise ValueError("Custom structure dict not implemented yet")
        else:
            raise ValueError(f"Task '{task}' not implemented yet")
        
        # Determine output filename
        prefix = defaults.get("prefix", "pwscf")
        input_filename = f"{prefix}.in"
        input_path = Path(workspace) / "inputs" / input_filename
        
        # Create manifest
        manifest = {
            "task": task,
            "structure": structure,
            "parameters": defaults,
            "input_file": input_filename,
            "input_path": str(input_path),
            "input_hash": hashlib.md5(input_content.encode()).hexdigest(),
            "pseudopotentials": {}
        }
        
        # Add PP information if structure is known
        if isinstance(structure, str) and structure in QEInputGenerator.STRUCTURES:
            struct = QEInputGenerator.STRUCTURES[structure]
            species = set(atom["element"] for atom in struct["atoms"])
            for element in species:
                if element in QEInputGenerator.PP_MAPPING:
                    manifest["pseudopotentials"][element] = QEInputGenerator.PP_MAPPING[element]
        
        # Handle mode-specific behavior
        if mode == "plan":
            # Plan mode: return preview without writing files
            return ResultEnvelope(
                ok=True,
                data={
                    "mode": "plan",
                    "preview": {
                        "input_file": input_filename,
                        "input_path": str(input_path),
                        "input_content": input_content[:500] + "..." if len(input_content) > 500 else input_content,
                        "manifest": manifest,
                        "files_to_create": [str(input_path), str(Path(workspace) / "manifests" / f"{prefix}_manifest.json")]
                    }
                },
                provenance={"tool": "qe.make_input", "version": "1.0", "mode": mode}
            )
        
        # Execute mode: actually create files
        # Create inputs directory if needed
        input_path.parent.mkdir(parents=True, exist_ok=True)
        
        # Write input file
        with open(input_path, 'w') as f:
            f.write(input_content)
        
        # Save manifest
        manifest_path = Path(workspace) / "manifests" / f"{prefix}_manifest.json"
        manifest_path.parent.mkdir(parents=True, exist_ok=True)
        with open(manifest_path, 'w') as f:
            json.dump(manifest, f, indent=2)
        
        return ResultEnvelope(
            ok=True,
            data={
                "mode": "execute",
                "input_file": input_filename,
                "input_path": str(input_path),
                "manifest_path": str(manifest_path),
                "manifest": manifest
            },
            provenance={"tool": "qe.make_input", "version": "1.0", "mode": mode}
        )
        
    except Exception as e:
        return ResultEnvelope(
            ok=False,
            errors=[f"Failed to generate QE input: {str(e)}"],
            provenance={"tool": "qe.make_input", "version": "1.0"}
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
        parser = QEOutputParser()
        results = {}
        
        if isinstance(workdir_or_files, str):
            # Scan directory for output files
            workdir = Path(workdir_or_files)
            output_files = list(workdir.glob("*.out")) + list(workdir.glob("outputs/*.out"))
        else:
            output_files = [Path(f) for f in workdir_or_files]
        
        for output_file in output_files:
            if output_file.exists():
                with open(output_file, 'r') as f:
                    content = f.read()
                
                file_results = parser.parse_scf_output(content)
                results[output_file.name] = file_results
        
        return ResultEnvelope(
            ok=True,
            data=results,
            provenance={"tool": "qe.collect", "version": "1.0"}
        )
        
    except Exception as e:
        return ResultEnvelope(
            ok=False,
            errors=[f"Failed to collect QE outputs: {str(e)}"],
            provenance={"tool": "qe.collect", "version": "1.0"}
        )