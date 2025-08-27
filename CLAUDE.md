# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

This is a single-agent, chat-style CLI system for running first-principles studies with Quantum ESPRESSO (QE). The agent helps users through a natural language interface to plan calculations, generate inputs, and analyze results after HPC job execution.

## Project Schedule Summary

The project delivers a single-agent CLI for Quantum ESPRESSO calculations with a 4-phase lifecycle:

1. **PLAN** - User request intake, plan proposal, and approval gate
2. **PREPARE** - Generate QE inputs and emit a single sbatch script
3. **POSTRUN** - Parse outputs, analyze, and visualize results
4. **ARCHIVE** - Optional bundling and cleanup

Key features:
- 8 minimal MCP tools (core, QE, visualization, SLURM, user extensions)
- Natural language interaction (no command memorization)
- User-extensible functions via docstring-described tools
- Non-linear phase transitions for iterative workflows
- Reproducible with JSON schemas for all artifacts

See @PLANS.md for complete specifications.

## Important Notes

- `/vaspilot` is a reference project directory that should only be read when necessary for understanding similar implementations
- `/ref/` contains example QE input files and job scripts for reference of default values
- Focus is on Quantum ESPRESSO (QE) for first-principles calculations
- Manual HPC job submission by user (agent provides single sbatch script)
- All tools return ResultEnvelope: `{ ok, data, warnings, errors, provenance }`

## Project Structure

```
project-root/
├── agent/           # Single agent with 4-phase lifecycle
├── cli/             # Natural language interactive loop
├── mcp_tools/       # Core, QE, viz, SLURM tools
├── user_tools/      # User-extensible functions
├── profiles/        # HPC profile configurations
└── schemas/         # JSON schemas for reproducibility
```

## Deferred Features

Features planned for future development beyond MVP:
- Multi-agent routing
- SLURM job arrays/dependencies
- Remote submission/monitoring
- Additional calculation engines beyond QE
- XML deep parsing for QE outputs
- Comprehensive documentation, tests, and examples