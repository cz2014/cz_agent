# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

This is a single-agent, chat-style CLI system powered by **LangGraph** for running first-principles studies with Quantum ESPRESSO (QE). The agent uses configurable LLM providers (Gemini, DeepSeek, local models) to help users through a natural language interface to plan calculations, generate inputs, and analyze results after HPC job execution.

## Project Schedule Summary

The project delivers a single-agent CLI for Quantum ESPRESSO calculations with a 4-phase lifecycle:

1. **PLAN** - User request intake, plan proposal, and approval gate
2. **PREPARE** - Generate QE inputs and emit a single sbatch script
3. **POSTRUN** - Parse outputs, analyze, and visualize results
4. **ARCHIVE** - Optional bundling and cleanup

Key features:
- **LangGraph state machine** with automatic checkpointing and streaming responses
- **Multi-LLM support**: Gemini (default), DeepSeek, and local models
- 9 minimal MCP tools (core, QE, visualization, SLURM, LLM, user extensions)
- Natural language interaction with streaming responses (no command memorization)
- User-extensible functions via docstring-described tools
- Non-linear phase transitions for iterative workflows
- Reproducible with JSON schemas for all artifacts
- State persistence across sessions via LangGraph checkpoints

See @PLANS.md for complete specifications.

## Important Notes

- `/vaspilot` is a reference project directory that should only be read when necessary for understanding similar implementations
- `/ref/` contains example QE input files and job scripts for reference of default values
- Focus is on Quantum ESPRESSO (QE) for first-principles calculations
- Manual HPC job submission by user (agent provides single sbatch script)
- All tools return ResultEnvelope: `{ ok, data, warnings, errors, provenance }`
- LLM providers configured via environment variables and profiles/llm_config.yaml

## Project Structure

```
project-root/
├── agent/           # LangGraph-powered single agent with 4-phase lifecycle
│   ├── graph.py     # LangGraph state machine definition
│   ├── nodes.py     # Graph nodes for each phase
│   ├── llm_config.py # LLM provider configuration & switching
│   └── ...
├── cli/             # Streaming natural language interactive loop
│   ├── app.py       # Main CLI with LangGraph integration
│   └── context.py   # Context management
├── mcp_tools/       # Core, QE, viz, SLURM, LLM tools
│   ├── llm.py       # Multi-provider LLM interface
│   └── ...
├── user_tools/      # User-extensible functions
├── profiles/        # HPC profile configurations
│   ├── default.yaml # HPC settings
│   └── llm_config.yaml # LLM provider settings
└── schemas/         # JSON schemas for reproducibility
    ├── state.schema.json # LangGraph state schema
    └── ...
```

## LLM Configuration

The system supports multiple LLM providers:

- **Gemini** (default): Google AI API, fast responses, good function calling
- **DeepSeek**: Cost-effective, OpenAI-compatible API
- **Local models**: Via Ollama or inference servers, privacy-focused

API keys are managed via environment variables:
```bash
export GOOGLE_API_KEY="your-gemini-key"
export DEEPSEEK_API_KEY="your-deepseek-key"
```

Provider selection and model settings are configured in `profiles/llm_config.yaml`.

## Deferred Features

Features planned for future development beyond MVP:
- Multi-agent routing (easier with LangGraph subgraphs)
- SLURM job arrays/dependencies
- Remote submission/monitoring
- Additional calculation engines beyond QE
- XML deep parsing for QE outputs
- Comprehensive documentation, tests, and examples