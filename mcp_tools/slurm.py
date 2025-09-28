"""
SLURM script generation tool.
"""
import os
from typing import Dict, List, Optional, Any, Union

from .core import ResultEnvelope
from agent.llm_factory import resolve_config_path


def emit_single(
    commands: Union[List[str], str],
    resources: Optional[Union[Dict[str, Any], str, Any]] = None,
    save_path: str = "submit.sh"
) -> ResultEnvelope:
    """
    Emit a single SLURM batch script that runs all QE calculations sequentially.
    
    Args:
        commands: List of commands or single command string to execute (include mpi launcher if applicable)
        resources: Task-specific resource requirements (dict or Resources model)
        save_path: Path where to save the SLURM script (default: 'submit.sh')
    
    Returns:
        ResultEnvelope with script information
    """
    try:
        # Load default profile (using same pattern as qe.py)
        import yaml
        from pathlib import Path
        
        profile_path = Path(resolve_config_path("default.yaml"))
        if not profile_path.exists():
            return ResultEnvelope(
                ok=False,
                errors=[f"Profile file {profile_path} does not exist"],
                provenance={"tool": "slurm.emit_single", "version": "1.0"}
            )
            
        with open(profile_path, 'r') as f:
            profile = yaml.safe_load(f)
        
        # Add workspace validation for save_path
        from .core import resolve_path, validate_workspace_path, ensure_dict
        
        # Resolve the save_path first
        resolved_save_path = resolve_path(save_path)
        
        # Then validate the resolved path
        valid, error = validate_workspace_path(str(resolved_save_path), "save_path")
        if not valid:
            return ResultEnvelope(
                ok=False,
                errors=[error or "Save path validation failed"],
                provenance={"tool": "slurm.emit_single", "version": "1.0"}
            )
        
        # Convert resources if it's a string representation
        try:
            resources = ensure_dict(resources, "resources") if resources else None
        except ValueError as e:
            return ResultEnvelope(
                ok=False,
                errors=[str(e)],
                provenance={"tool": "slurm.emit_single", "version": "1.0"}
            )
        
        # Convert single command to list
        if isinstance(commands, str):
            commands = [commands]
        
        # Generate SLURM header
        script_lines = ["#!/bin/bash"]
        
        # Priority layering: hardcoded → profile → resources
        # Layer 1: Start with hardcoded minimal critical defaults
        slurm_directives = {
            "nodes": 1,                    # Minimum 1 node
            "ntasks-per-node": 1,          # Minimum 1 task
            "time": "01:00:00",            # Default 1 hour
            "output": "slurm_%j.out",      # For job tracking
            "error": "slurm_%j.err",       # For error tracking
            "job-name": "qe_job"           # Basic identification
        }
        
        # Layer 2: Override with profile's slurm section
        if "slurm" in profile:
            slurm_directives.update(profile["slurm"])
        
        # Layer 3: Override with task-specific resources (highest priority)
        if resources:
            if hasattr(resources, 'model_dump'):
                # Pydantic model
                resource_dict = resources.model_dump()
            else:
                # Plain dict
                resource_dict = resources
            
            # Resources override everything
            slurm_directives.update(resource_dict)
        
        # Add SLURM directives to script
        for key, value in slurm_directives.items():
            directive_name = key.replace("_", "-")
            script_lines.append(f"#SBATCH --{directive_name}={value}")
        
        script_lines.append("")  # Empty line after SLURM directives
        
        # Add environment setup from profile
        if "environment" in profile:
            env_config = profile["environment"]
            
            if "modules" in env_config:
                script_lines.append("# Load required modules")
                for module in env_config["modules"]:
                    script_lines.append(f"module load {module}")
                script_lines.append("")
            
            if "variables" in env_config:
                script_lines.append("# Set environment variables")
                for key, value in env_config["variables"].items():
                    script_lines.append(f"export {key}={value}")
                script_lines.append("")
        
        # Add taskspace setup
        script_lines.append("# Initialize taskspace")
        script_lines.append("date")
        script_lines.append('echo "Starting QE calculations..."')
        script_lines.append("")
        
        # Add QE executable and launcher info from profile
        qe_config = profile.get("quantum_espresso", {})
        qe_executable = qe_config.get("executable", "pw.x")
        launcher = qe_config.get("launcher", "mpirun")
        nk_pools = qe_config.get("nk_pools", 1)
        
        script_lines.append("# QE calculation commands")
        
        # If no specific commands provided, create default loop over inputs
        if not commands or (len(commands) == 1 and not commands[0].strip()):
            script_lines.append("# Process all input files in taskspace directory")
            script_lines.append("for input_file in *.in; do")
            script_lines.append("    if [ -f \"$input_file\" ]; then")
            script_lines.append("        base_name=$(basename \"$input_file\" .in)")
            script_lines.append("        echo \"Running $input_file...\"")
            
            if nk_pools > 1:
                run_cmd = f"        {launcher} {qe_executable} -nk {nk_pools} < \"$input_file\" > \"${{base_name}}.out\""
            else:
                run_cmd = f"        {launcher} {qe_executable} < \"$input_file\" > \"${{base_name}}.out\""
            
            script_lines.append(run_cmd)
            script_lines.append("        if [ $? -ne 0 ]; then")
            script_lines.append("            echo \"ERROR: $input_file failed\"")
            
            # Check if we should continue on error
            execution_config = profile.get("execution", {})
            if execution_config.get("continue_on_error", True):
                script_lines.append("            echo \"Continuing with next calculation...\"")
            else:
                script_lines.append("            exit 1")
            
            script_lines.append("        else")
            script_lines.append("            echo \"SUCCESS: $input_file completed\"")
            script_lines.append("        fi")
            script_lines.append("    fi")
            script_lines.append("done")
        else:
            # Use provided commands
            execution_config = profile.get("execution", {})
            for i, cmd in enumerate(commands):
                script_lines.append(f"# Command {i+1}")
                script_lines.append(cmd)
                script_lines.append("if [ $? -ne 0 ]; then")
                script_lines.append(f"    echo \"ERROR: Command {i+1} failed\"")
                
                if execution_config.get("continue_on_error", True):
                    script_lines.append("    echo \"Continuing...\"")
                else:
                    script_lines.append("    exit 1")
                
                script_lines.append("fi")
                script_lines.append("")
        
        # Add cleanup and completion
        script_lines.append("")
        if execution_config.get("cleanup", True):
            script_lines.append("# Cleanup temporary files")
            script_lines.append("rm -rf *.save *.wfc* *.igk*")
            script_lines.append("")
        
        script_lines.append('echo "All calculations completed"')
        script_lines.append("date")
        
        # Join all lines
        script_content = "\n".join(script_lines)
        
        # Create script
        script_path = resolved_save_path
        script_path.parent.mkdir(parents=True, exist_ok=True)
        
        with open(script_path, 'w') as f:
            f.write(script_content)
        
        # Make script executable
        os.chmod(script_path, 0o755)
        
        return ResultEnvelope(
            ok=True,
            data={
                "file_path": str(script_path),
                "file_type": "slurm_script",
                "summary": f"Wrote SLURM script {script_path.name}"
            },
            provenance={"tool": "slurm.emit_single", "version": "1.0"}
        )
        
    except Exception as e:
        return ResultEnvelope(
            ok=False,
            errors=[f"Failed to generate SLURM script: {str(e)}"],
            provenance={"tool": "slurm.emit_single", "version": "1.0"}
        )