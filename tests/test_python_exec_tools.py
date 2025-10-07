#!/usr/bin/env python3
"""
Test python_exec_structure and python_exec_plot with data_keys API.
Tests the new lazy data fetching mechanism that avoids token bloat.
"""

import os
import shutil
from pathlib import Path
import sys
import numpy as np

# Add parent directory to path for imports
sys.path.insert(0, str(Path(__file__).parent.parent))

from mcp_tools.python_exec import python_exec_structure, python_exec_plot
from mcp_tools.qe import collect_xml_outputs
from mcp_tools.store import QEOutputStore


def setup_test_workspace():
    """Setup test workspace at ./temp_xml_db with bands.save XML file and initialize database."""
    # Use fixed directory ./temp_xml_db
    test_workspace = Path(__file__).parent.parent / "temp_xml_db"

    # Clean existing workspace if it exists
    if test_workspace.exists():
        shutil.rmtree(test_workspace)
        print(f"Cleaned existing workspace: {test_workspace}")

    # Create fresh workspace
    test_workspace.mkdir(parents=True, exist_ok=True)
    print(f"Created test workspace: {test_workspace}")

    # Copy bands.save XML file to test workspace
    source_xml = Path(__file__).parent.parent / ".ref" / "bands.save" / "data-file-schema.xml"

    # Create bands.save directory in test workspace
    bands_save_dir = test_workspace / "bands.save"
    bands_save_dir.mkdir(exist_ok=True)

    # Copy XML file
    dest_xml = bands_save_dir / "data-file-schema.xml"
    shutil.copy2(source_xml, dest_xml)
    print(f"Copied XML file to: {dest_xml}")

    # Set workspace environment variable
    os.environ['AGENT_WORKSPACE'] = str(test_workspace)
    print(f"Set AGENT_WORKSPACE to: {test_workspace}")

    # Initialize database by collecting outputs
    print("\nInitializing database...")
    result = collect_xml_outputs()
    if not result.ok:
        raise RuntimeError(f"Failed to collect outputs: {result.errors}")

    print(f"Database initialized: {result.data['database']}")
    print(f"Collected tasks: {result.data['summary']}")

    return test_workspace


def cleanup_workspace(workspace):
    """Clean up test workspace (optional - workspace is cleared on next run)."""
    # Workspace is ./temp_xml_db and will be cleared on next run
    # So cleanup is optional, but we can still do it for tidiness
    if workspace.exists():
        print(f"\nWorkspace location: {workspace}")
        print(f"  (Workspace will be cleared automatically on next test run)")


def test_python_exec_structure_supercell_vacancy():
    """Test structure manipulation with data_keys: create 3x3x1 supercell with S vacancy."""
    print("\n" + "="*60)
    print("TEST 1: python_exec_structure - Supercell with Vacancy")
    print("="*60)

    workspace = Path(os.environ['AGENT_WORKSPACE'])

    # Step 1: Define data_keys to fetch structure data from database
    data_keys = {
        "atoms": ["main", "atomic_symbols"],
        "positions": ["main", "atomic_positions"],
        "cell": ["main", "cell_parameters"]
    }

    # Step 2: Write Python code (mimicking LLM output)
    # Note: np, plt, etc. are already in exec_globals - DO NOT import
    code = """
# np is already available in globals - DO NOT import

# Convert database format to structure dict
# atoms and positions are separate arrays from database
# positions are in Bohr units (Cartesian coordinates)

# Convert cell from Bohr to Angstrom (0.529177 Å/Bohr)
BOHR_TO_ANG = 0.529177
cell_bohr = np.array(cell).reshape(3, 3)
cell_ang = (cell_bohr * BOHR_TO_ANG).flatten().tolist()

# Convert positions from Cartesian (Bohr) to fractional coordinates (Angstrom cell)
pos_bohr = np.array(positions)  # Cartesian in Bohr
pos_ang = pos_bohr * BOHR_TO_ANG  # Cartesian in Angstrom
cell_ang_matrix = cell_bohr * BOHR_TO_ANG

# Convert to fractional coordinates
pos_frac = np.linalg.solve(cell_ang_matrix.T, pos_ang.T).T

# Build unit cell structure dict
unit_cell = {
    'atoms': [{'element': atoms[i], 'position': pos_frac[i].tolist()}
              for i in range(len(atoms))],
    'cell_parameters': cell_ang
}

print(f"Unit cell: {len(unit_cell['atoms'])} atoms")

# Create 3x3x1 supercell using available plugin
supercell = plugin_supercell_make(unit_cell, [3, 3, 1])
print(f"Supercell (3x3x1): {len(supercell['atoms'])} atoms")

# Remove one S atom (create sulfur vacancy)
s_indices = [i for i, atom in enumerate(supercell['atoms'])
             if atom['element'] == 'S']
if len(s_indices) > 0:
    removed_idx = s_indices[0]
    del supercell['atoms'][removed_idx]
    print(f"Removed S atom at index {removed_idx}")
    print(f"Defect supercell: {len(supercell['atoms'])} atoms (Mo: {sum(1 for a in supercell['atoms'] if a['element'] == 'Mo')}, S: {sum(1 for a in supercell['atoms'] if a['element'] == 'S')})")

# Assign to required output variable
structure = supercell
"""

    # Step 3: Call python_exec_structure
    print("\nCalling python_exec_structure...")
    result = python_exec_structure(
        code=code,
        work_dir=str(workspace),
        data_keys=data_keys
    )

    # Step 4: Assertions
    print("\nValidating results...")

    # Print result for debugging
    if not result.ok:
        print(f"ERROR: {result.errors}")
        print(f"STDERR: {result.data.get('stderr', '')}")
        print(f"STDOUT: {result.data.get('stdout', '')}")

    assert result.ok, f"Function failed: {result.errors}"
    assert 'extracted' in result.data, "No extracted data"
    assert 'structure' in result.data['extracted'], "No structure in extracted data"

    defect_structure = result.data['extracted']['structure']
    num_atoms = len(defect_structure['atoms'])
    num_mo = sum(1 for a in defect_structure['atoms'] if a['element'] == 'Mo')
    num_s = sum(1 for a in defect_structure['atoms'] if a['element'] == 'S')

    assert num_atoms == 26, f"Expected 26 atoms, got {num_atoms}"
    assert num_mo == 9, f"Expected 9 Mo atoms, got {num_mo}"
    assert num_s == 17, f"Expected 17 S atoms (18-1), got {num_s}"

    # Check validation passed (check stderr for validation message)
    validation_msg = result.data.get('stderr', '') + result.data.get('stdout', '')
    if "Validation passed" not in validation_msg and "VALIDATION FAILED" in validation_msg:
        print(f"\nValidation output: {validation_msg}")
        assert False, "Validation failed - check stderr output above"

    print(f"  Atoms: {num_atoms} total (Mo: {num_mo}, S: {num_s})")
    print(f"  Cell parameters: {len(defect_structure['cell_parameters'])} values")
    print(f"  Validation: PASSED")

    # Step 5: Save CIF file using pymatgen
    print("\nSaving defect structure as CIF...")
    from pymatgen.core import Structure as PymatgenStructure

    pmg_struct = PymatgenStructure(
        lattice=np.array(defect_structure['cell_parameters']).reshape(3, 3),
        species=[atom['element'] for atom in defect_structure['atoms']],
        coords=[atom['position'] for atom in defect_structure['atoms']],
        coords_are_cartesian=False
    )

    # Save as CIF file directly in workspace
    cif_path = workspace / "MoS2_defect.cif"
    pmg_struct.to(filename=str(cif_path), fmt="cif")

    print(f"  Saved to: {cif_path}")
    print(f"  Structure: Mo{num_mo}S{num_s} (3x3x1 supercell with 1 S vacancy)")
    print(f"  File size: {cif_path.stat().st_size} bytes")

    # Verify file exists and is valid CIF
    assert cif_path.exists(), "CIF file not created"
    assert cif_path.stat().st_size > 500, "CIF file too small (likely empty)"

    # Read back and verify
    pmg_read = PymatgenStructure.from_file(str(cif_path))
    assert len(pmg_read) == 26, f"Expected 26 atoms in CIF, got {len(pmg_read)}"
    print(f"  Verification: CIF file valid (26 atoms)")

    # Step 6: Print full ResultEnvelope
    print("\n" + "="*60)
    print("RESULT ENVELOPE:")
    print("="*60)
    print(f"ok: {result.ok}")
    print(f"\nstdout:")
    print(result.data.get('stdout', ''))
    print(f"\nstderr: {result.data.get('stderr', '(empty)')}")
    print(f"\nartifacts: {result.data.get('artifacts', [])}")
    print(f"\nextracted.structure:")
    print(f"  num_atoms: {len(result.data['extracted']['structure']['atoms'])}")
    print(f"  cell_parameters: {len(result.data['extracted']['structure']['cell_parameters'])} values")

    print("\n TEST 1 PASSED")


def test_python_exec_plot_band_structure():
    """Test plotting with data_keys: band structure plot."""
    print("\n" + "="*60)
    print("TEST 2: python_exec_plot - Band Structure")
    print("="*60)

    workspace = Path(os.environ['AGENT_WORKSPACE'])

    # Step 1: Define data_keys to fetch band structure data
    data_keys = {
        "eigenvalues": ["main", "eigenvalues"],
        "k_points": ["main", "k_points"],
        "fermi_energy": ["main", "fermi_energy"]
    }

    # Step 2: Write Python code for band structure plot
    # Note: plt and np are already in exec_globals - DO NOT import
    code = """
# plt and np are already available in globals - DO NOT import

# Constants
HA_TO_EV = 27.211386  # Hartree to eV conversion

# Convert eigenvalues from Hartree to eV
eigs_ev = np.array(eigenvalues) * HA_TO_EV
kpts = np.array(k_points)

print(f"Eigenvalues shape: {eigs_ev.shape}")
print(f"K-points shape: {kpts.shape}")

# Calculate k-path length (cumulative distance)
k_distances = [0]
for i in range(1, len(kpts)):
    dk = np.linalg.norm(kpts[i] - kpts[i-1])
    k_distances.append(k_distances[-1] + dk)

# Create plot
plt.figure(figsize=(8, 6))

# Plot each band
num_bands = eigs_ev.shape[1]
for band_idx in range(num_bands):
    plt.plot(k_distances, eigs_ev[:, band_idx], 'b-', linewidth=0.8)

# Add Fermi level if available
if fermi_energy is not None:
    plt.axhline(y=fermi_energy, color='r', linestyle='--',
                linewidth=1, label=f'E_F = {fermi_energy:.2f} eV')
    plt.legend()

plt.xlabel('k-path length (1/Å)', fontsize=12)
plt.ylabel('Energy (eV)', fontsize=12)
plt.title('MoS2 Band Structure', fontsize=14)
plt.grid(True, alpha=0.3)
plt.tight_layout()

# Save plot
plt.savefig('band_structure.png', dpi=150, bbox_inches='tight')
print(f"Band structure plot saved: {num_bands} bands, {len(k_distances)} k-points")
"""

    # Step 3: Call python_exec_plot
    print("\nCalling python_exec_plot...")
    result = python_exec_plot(
        code=code,
        work_dir=str(workspace),
        data_keys=data_keys
    )

    # Step 4: Assertions
    print("\nValidating results...")
    assert result.ok, f"Function failed: {result.errors}"
    assert 'artifacts' in result.data, "No artifacts in result"

    artifacts = result.data['artifacts']
    print(f"  Artifacts: {artifacts}")

    # Check for plot artifact
    plot_artifacts = [a for a in artifacts if 'band_structure.png' in a]
    assert len(plot_artifacts) > 0, "No band_structure.png artifact found"

    # Extract file path from artifact encoding
    artifact_str = plot_artifacts[0]
    artifact_type, artifact_path = artifact_str.split('|')
    assert artifact_type == 'plot', f"Expected artifact type 'plot', got '{artifact_type}'"

    plot_path = Path(artifact_path)
    print(f"  Plot file: {plot_path}")
    print(f"  File size: {plot_path.stat().st_size} bytes")

    # Verify plot file exists and has reasonable size
    assert plot_path.exists(), f"Plot file not found: {plot_path}"
    assert plot_path.stat().st_size > 5000, f"Plot file too small: {plot_path.stat().st_size} bytes"

    # Check stdout contains success message
    assert "bands" in result.data['stdout'], "Stdout missing band info"
    assert "k-points" in result.data['stdout'], "Stdout missing k-point info"

    # Step 5: Print full ResultEnvelope
    print("\n" + "="*60)
    print("RESULT ENVELOPE:")
    print("="*60)
    print(f"ok: {result.ok}")
    print(f"\nstdout:")
    print(result.data.get('stdout', ''))
    print(f"\nstderr: {result.data.get('stderr', '(empty)')}")
    print(f"\nartifacts:")
    for artifact in artifacts:
        print(f"  {artifact}")

    print("\n TEST 2 PASSED")


def main():
    """Run all tests."""
    print("\n" + "="*60)
    print("PYTHON_EXEC TOOLS TEST SUITE (with data_keys API)")
    print("="*60)

    try:
        # Setup workspace
        workspace = setup_test_workspace()

        # Run test suites
        test_python_exec_structure_supercell_vacancy()
        test_python_exec_plot_band_structure()

        print("\n" + "="*60)
        print("ALL TESTS PASSED SUCCESSFULLY!")
        print("="*60)

        return 0

    except AssertionError as e:
        print(f"\n\nTEST FAILED: {e}")
        import traceback
        traceback.print_exc()
        return 1

    except Exception as e:
        print(f"\n\nUNEXPECTED ERROR: {e}")
        import traceback
        traceback.print_exc()
        return 1

    finally:
        # Cleanup
        if 'workspace' in locals():
            cleanup_workspace(workspace)


if __name__ == "__main__":
    exit(main())
