"""
SLURM script generation tool.
"""
import os
from pathlib import Path
from typing import Dict, List, Optional, Any, Union, Literal

from .core import ResultEnvelope


def emit_single(
    commands: Union[List[str], str],
    profile: Dict[str, Any],
    resources: Optional[Dict[str, Any]] = None,
    save_path: str = "run_all.sbatch",
    mode: Literal["plan", "execute"] = "execute"
) -> ResultEnvelope:
    """
    Emit a single SLURM batch script that runs all QE calculations sequentially.
    
    Args:
        commands: List of commands or single command string to execute
        profile: HPC profile with SLURM settings
        resources: Optional resource overrides
        save_path: Path where to save the SLURM script
        mode: 'plan' for preview only, 'execute' for actual script creation
    
    Returns:
        ResultEnvelope with script information or preview
    """
    try:
        # Add workspace validation for save_path
        from .core import validate_workspace_path
        valid, error = validate_workspace_path(save_path, "save_path")
        if not valid:
            return ResultEnvelope(
                ok=False,
                errors=[error or "Save path validation failed"],
                provenance={"tool": "slurm.emit_single", "version": "1.0"}
            )
        # Convert single command to list
        if isinstance(commands, str):
            commands = [commands]
        
        # Merge profile defaults with resource overrides
        config = profile.copy()
        if resources:
            config.update(resources)
        
        # Generate SLURM header
        script_lines = ["#!/bin/bash"]
        
        # Required SLURM directives
        slurm_directives = {
            "job_name": config.get("job_name", "qe_calculation"),
            "output": config.get("output", "qe_%j.out"),
            "error": config.get("error", "qe_%j.err"),
            "nodes": config.get("nodes", 1),
            "ntasks_per_node": config.get("ntasks_per_node", 48),
            "cpus_per_task": config.get("cpus_per_task", 1),
            "partition": config.get("partition", "normal"),
            "time": config.get("time", "02:00:00"),
        }
        
        # Optional directives
        if "account" in config:
            slurm_directives["account"] = config["account"]
        if "qos" in config:
            slurm_directives["qos"] = config["qos"]
        if "memory" in config:
            slurm_directives["mem"] = config["memory"]
        
        # Add SLURM directives to script
        for key, value in slurm_directives.items():
            directive_name = key.replace("_", "-")
            script_lines.append(f"#SBATCH --{directive_name}={value}")
        
        script_lines.append("")  # Empty line after SLURM directives
        
        # Add environment setup
        if "modules" in config:
            script_lines.append("# Load required modules")
            for module in config["modules"]:
                script_lines.append(f"module load {module}")
            script_lines.append("")
        
        if "environment" in config:
            script_lines.append("# Set environment variables")
            for key, value in config["environment"].items():
                script_lines.append(f"export {key}={value}")
            script_lines.append("")
        
        # Add taskspace setup
        script_lines.append("# Initialize taskspace")
        script_lines.append("date")
        script_lines.append('echo "Starting QE calculations..."')
        script_lines.append("")
        
        # Add QE executable and launcher info
        qe_executable = config.get("qe_executable", "pw.x")
        launcher = config.get("launcher", "mpirun")
        nk_pools = config.get("nk_pools", 1)
        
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
            if config.get("continue_on_error", True):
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
            for i, cmd in enumerate(commands):
                script_lines.append(f"# Command {i+1}")
                script_lines.append(cmd)
                script_lines.append("if [ $? -ne 0 ]; then")
                script_lines.append(f"    echo \"ERROR: Command {i+1} failed\"")
                
                if config.get("continue_on_error", True):
                    script_lines.append("    echo \"Continuing...\"")
                else:
                    script_lines.append("    exit 1")
                
                script_lines.append("fi")
                script_lines.append("")
        
        # Add cleanup and completion
        script_lines.append("")
        if config.get("cleanup", True):
            script_lines.append("# Cleanup temporary files")
            script_lines.append("rm -rf *.save *.wfc* *.igk*")
            script_lines.append("")
        
        script_lines.append('echo "All calculations completed"')
        script_lines.append("date")
        
        # Join all lines
        script_content = "\n".join(script_lines)
        
        # Generate submission instructions
        script_path = Path(save_path)
        instructions = [
            f"SLURM script path: {script_path}",
            f"To submit: sbatch {script_path}",
            f"To monitor: squeue -u $USER",
            f"To cancel: scancel <job_id>",
        ]
        
        # Handle mode-specific behavior
        if mode == "plan":
            # Plan mode: return preview without writing files
            return ResultEnvelope(
                ok=True,
                data={
                    "mode": "plan",
                    "preview": {
                        "script_path": str(script_path),
                        "script_content": script_content,
                        "instructions": instructions,
                        "config_used": config,
                        "resource_summary": {
                            "nodes": config.get("nodes", 1),
                            "ntasks_per_node": config.get("ntasks_per_node", 48),
                            "time": config.get("time", "02:00:00"),
                            "partition": config.get("partition", "normal")
                        }
                    }
                },
                provenance={"tool": "slurm.emit_single", "version": "1.0", "mode": mode}
            )
        
        # Execute mode: actually create script
        script_path.parent.mkdir(parents=True, exist_ok=True)
        
        with open(script_path, 'w') as f:
            f.write(script_content)
        
        # Make script executable
        os.chmod(script_path, 0o755)
        
        return ResultEnvelope(
            ok=True,
            data={
                "mode": "execute",
                "script_path": str(script_path),
                "script_content": script_content,
                "instructions": instructions,
                "config_used": config
            },
            provenance={"tool": "slurm.emit_single", "version": "1.0", "mode": mode}
        )
        
    except Exception as e:
        return ResultEnvelope(
            ok=False,
            errors=[f"Failed to generate SLURM script: {str(e)}"],
            provenance={"tool": "slurm.emit_single", "version": "1.0"}
        )