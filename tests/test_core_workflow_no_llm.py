"""
Core Workflow Test (No LLM Required)

This test verifies the basic functionality of the cz_agent system by:
1. Creating workspace directory structure
2. Generating QE input files for MoS2 monolayer SCF calculation
3. Creating SLURM batch scripts
4. Validating the generated artifacts
5. Testing error handling

This is a minimal end-to-end test that doesn't require LLM APIs or actual HPC execution.
All tests work offline with deterministic, hardcoded data.
"""

import pytest
import json
import tempfile
import shutil
from pathlib import Path

# Import cz_agent components
from agent.graph import create_agent_graph
from agent.state import create_initial_state
from mcp_tools.qe import make_input
from mcp_tools.slurm import emit_single
from mcp_tools.core import fs_workspace


class TestCoreWorkflow:
    """Test suite for single SCF calculation workflow."""
    
    @pytest.fixture
    def temp_workspace(self):
        """Create temporary workspace for testing."""
        temp_dir = tempfile.mkdtemp(prefix="cz_agent_test_")
        workspace = Path(temp_dir)
        
        # Setup workspace structure
        result = fs_workspace(str(workspace))
        assert result.ok, f"Failed to setup workspace: {result.errors}"
        
        yield workspace
        
        # Cleanup
        shutil.rmtree(temp_dir)
    
    @pytest.fixture
    def test_plan(self):
        """Sample plan for MoS2 monolayer calculation."""
        return {
            "task": "scf",
            "structure": "mos2_monolayer",
            "parameters": {
                "ecutwfc": 60.0,
                "k_grid": [12, 12, 1],
                "prefix": "mos2_test",
                "xc_functional": "pbe"
            },
            "resources": {
                "nodes": 1,
                "ntasks_per_node": 48,
                "time": "01:00:00"
            }
        }
    
    def test_workspace_setup(self, temp_workspace):
        """Test workspace directory setup."""
        expected_dirs = ["inputs", "outputs", "scripts", "figures", "manifests"]
        
        for dirname in expected_dirs:
            dir_path = temp_workspace / dirname
            assert dir_path.exists(), f"Directory {dirname} was not created"
            assert dir_path.is_dir(), f"{dirname} is not a directory"
    
    def test_qe_input_generation(self, temp_workspace, test_plan):
        """Test Quantum ESPRESSO input file generation."""
        result = make_input(
            task=test_plan["task"],
            structure=test_plan["structure"],
            params=test_plan["parameters"],
            workspace=str(temp_workspace)
        )
        
        assert result.ok, f"QE input generation failed: {result.errors}"
        assert result.data is not None
        
        # Check that input file was created
        input_path = result.data["input_path"]
        assert Path(input_path).exists(), "QE input file was not created"
        
        # Check input file content
        with open(input_path, 'r') as f:
            content = f.read()
        
        # Verify key sections
        assert "&control" in content
        assert "&system" in content
        assert "&electrons" in content
        assert "ATOMIC_SPECIES" in content
        assert "ATOMIC_POSITIONS" in content
        assert "K_POINTS" in content
        
        # Verify specific parameters
        assert "ecutwfc = 60.0" in content
        assert "12 12 1" in content  # k-grid
        assert "'mos2_test'" in content  # prefix
        assert "vdw_corr = 'grimme-d2'" in content  # VdW correction for layered materials
        
        # Verify MoS2 structure
        assert "Mo" in content
        assert "S" in content
        assert "nat = 3" in content  # MoS2 has 3 atoms
        assert "ntyp = 2" in content  # Mo and S types
        
        # Check manifest was created
        manifest_path = result.data["manifest_path"]
        assert Path(manifest_path).exists(), "Manifest file was not created"
        
        with open(manifest_path, 'r') as f:
            manifest = json.load(f)
        
        assert manifest["task"] == "scf"
        assert manifest["structure"] == "mos2_monolayer"
        assert "pseudopotentials" in manifest
        assert "Mo" in manifest["pseudopotentials"]
        assert "S" in manifest["pseudopotentials"]
    
    def test_slurm_script_generation(self, temp_workspace, test_plan):
        """Test SLURM batch script generation."""
        profile = {
            "job_name": "mos2_test",
            "partition": "normal",
            "time": test_plan["resources"]["time"],
            "nodes": test_plan["resources"]["nodes"],
            "ntasks_per_node": test_plan["resources"]["ntasks_per_node"],
            "modules": ["quantum-espresso/7.0"],
            "qe_executable": "pw.x",
            "launcher": "mpirun",
            "continue_on_error": True,
            "cleanup": True
        }
        
        script_path = str(temp_workspace / "scripts" / "run_mos2.sbatch")
        
        result = emit_single(
            commands=[],  # Use default loop over inputs
            profile=profile,
            save_path=script_path
        )
        
        assert result.ok, f"SLURM script generation failed: {result.errors}"
        assert result.data is not None
        
        # Check that script file was created
        assert Path(script_path).exists(), "SLURM script was not created"
        
        # Check script content
        with open(script_path, 'r') as f:
            content = f.read()
        
        # Verify SLURM directives
        assert "#SBATCH --job-name=mos2_test" in content
        assert "#SBATCH --nodes=1" in content
        assert "#SBATCH --ntasks-per-node=48" in content
        assert "#SBATCH --time=01:00:00" in content
        assert "#SBATCH --partition=normal" in content
        
        # Verify modules and environment
        assert "module load quantum-espresso/7.0" in content
        
        # Verify execution logic
        assert "for input_file in inputs/*.in" in content
        assert "mpirun pw.x" in content
        assert "outputs/" in content
        
        # Verify error handling and cleanup
        assert "if [ $? -ne 0 ]" in content  # Error checking
        assert "rm -rf *.save" in content     # Cleanup
        
        # Check instructions
        instructions = result.data["instructions"]
        assert any("sbatch" in inst for inst in instructions)
        assert any("squeue" in inst for inst in instructions)
    
    def test_input_and_script_compatibility(self, temp_workspace, test_plan):
        """Test that generated input and script work together."""
        # Generate QE input
        input_result = make_input(
            task=test_plan["task"],
            structure=test_plan["structure"],
            params=test_plan["parameters"],
            workspace=str(temp_workspace)
        )
        assert input_result.ok
        
        # Generate SLURM script
        profile = {
            "job_name": "mos2_test",
            "partition": "normal",
            "time": "01:00:00",
            "nodes": 1,
            "ntasks_per_node": 48,
            "modules": ["quantum-espresso/7.0"],
            "qe_executable": "pw.x",
            "launcher": "mpirun"
        }
        
        script_path = str(temp_workspace / "scripts" / "run_all.sbatch")
        script_result = emit_single(commands=[], profile=profile, save_path=script_path)
        assert script_result.ok
        
        # Verify the script will find the input file
        input_file = Path(input_result.data["input_path"])
        inputs_dir = temp_workspace / "inputs"
        
        assert input_file.parent == inputs_dir
        assert input_file.suffix == ".in"
        
        # Verify script logic matches input location
        with open(script_path, 'r') as f:
            script_content = f.read()
        
        assert "inputs/*.in" in script_content
        assert "outputs/" in script_content
    
    def test_agent_state_initialization(self, temp_workspace):
        """Test agent state initialization without LLM dependency."""
        # Create initial state
        state = create_initial_state(
            workspace=str(temp_workspace),
            llm_provider="local"
        )
        
        # Test state validation
        from agent.state import validate_state
        errors = validate_state(state)
        assert len(errors) == 0, f"Initial state validation failed: {errors}"
        
        # Verify state structure
        assert state["phase"] == "PLAN"
        assert state["workspace"] == str(temp_workspace)
        assert state["llm_provider"] == "local"
        assert isinstance(state["messages"], list)
        assert isinstance(state["artifacts"], list)
        assert isinstance(state["errors"], list)
        assert isinstance(state["context"], dict)
    
    def test_file_validation_and_structure(self, temp_workspace, test_plan):
        """Test detailed validation of generated files."""
        # Generate input file
        input_result = make_input(
            task=test_plan["task"],
            structure=test_plan["structure"],
            params=test_plan["parameters"],
            workspace=str(temp_workspace)
        )
        
        assert input_result.ok
        input_path = Path(input_result.data["input_path"])
        
        # Parse and validate input file structure
        with open(input_path, 'r') as f:
            lines = f.readlines()
        
        # Find sections
        sections = {}
        current_section = None
        
        for line in lines:
            line = line.strip()
            if line.startswith('&'):
                current_section = line
                sections[current_section] = []
            elif current_section and line and not line.startswith('/'):
                sections[current_section].append(line)
        
        # Validate control section
        assert '&control' in sections
        control_params = ' '.join(sections['&control'])
        assert "calculation = 'scf'" in control_params
        assert "prefix = 'mos2_test'" in control_params
        
        # Validate system section
        assert '&system' in sections
        system_params = ' '.join(sections['&system'])
        assert "ecutwfc = 60.0" in system_params
        assert "ibrav = 4" in system_params  # Hexagonal for MoS2
        assert "nat = 3" in system_params     # 1 Mo + 2 S atoms
        assert "ntyp = 2" in system_params    # Mo and S types
        
        # Check for VdW correction (important for layered materials)
        assert "vdw_corr = 'grimme-d2'" in system_params
        
        # Validate that atomic positions are in crystal coordinates
        with open(input_path, 'r') as f:
            content = f.read()
        
        pos_section = content.split('ATOMIC_POSITIONS')[1].split('\n')
        assert 'crystal' in pos_section[0].lower()
        
        # Count atoms in positions section
        atom_lines = []
        for line in pos_section[1:]:
            line = line.strip()
            if not line:
                continue
            if line.startswith('K_POINTS'):
                break  # Stop at K_POINTS section
            atom_lines.append(line)
        
        assert len(atom_lines) == 3, f"Expected 3 atoms, found {len(atom_lines)}: {atom_lines}"
        
        # Verify k-points
        assert "K_POINTS automatic" in content
        kpoint_line = content.split('K_POINTS automatic')[1].split('\n')[1].strip()
        assert "12 12 1 0 0 0" in kpoint_line
    
    def test_error_handling(self, temp_workspace):
        """Test error handling in tool functions."""
        # Test with invalid structure
        result = make_input(
            task="scf",
            structure="invalid_structure",
            workspace=str(temp_workspace)
        )
        assert not result.ok
        assert len(result.errors) > 0
        assert "Unknown structure" in result.errors[0]
        
        # Test with invalid task
        result = make_input(
            task="invalid_task",
            structure="mos2_monolayer",
            workspace=str(temp_workspace)
        )
        assert not result.ok
        assert "not implemented" in result.errors[0]


if __name__ == "__main__":
    # Run tests with pytest
    pytest.main([__file__, "-v"])