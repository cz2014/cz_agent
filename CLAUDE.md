# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

This is a single-agent, chat-style CLI system powered by **LangGraph** for running first-principles studies with Quantum ESPRESSO (QE). The agent uses configurable LLM providers (Gemini, DeepSeek, local models) to help users through a natural language interface to plan calculations, generate inputs, and analyze results after HPC job execution.

## Project Schedule Summary

The project delivers a single-agent CLI for Quantum ESPRESSO calculations with a 4-phase lifecycle:

1. **PLAN** - User request intake, structured plan generation, and approval with unified phase transition
2. **PREPARE** - Determine required tools from plan, generate QE inputs and emit a single sbatch script with interrupt-based HPC wait and unified phase transition
3. **POSTRUN** - Parse outputs, analyze, and visualize results with unified phase transition
4. **ARCHIVE** - Optional bundling and cleanup

Key features:
- **LangGraph state machine and interactive** nonlinear state transition, unified phase transitions for user interaction, refine the plan and prepare the input, then can return to the plan if input not fit
- **Native interrupt-based human-in-the-loop**: Uses LangGraph's `interrupt()` and `Command(resume=...)`, system pauses for manual job submission, resumes after completion
- **Multi-LLM support**: Gemini (default), DeepSeek, and local models
- **Automatic tool calling**: PREPARE phase determines tools from structured plan
- **Node-specific tool access**: Different phases access different tool subsets

## Important Notes

- `/.vaspilot` is a reference project directory that should only be read when necessary for understanding similar implementations
- `/.ref/` contains example QE input files and job scripts for reference of default values
- All tools return ResultEnvelope: `{ ok, data, warnings, errors, provenance }`
- LLM providers configured via environment variables and profiles/llm_config.yaml
- AGENT_WORKSPACE environment variable controls all file operations
- fs_taskspace now only accepts task_id parameter (root is always AGENT_WORKSPACE)
- All MCP tools validate paths to prevent operations outside workspace

## Environment Variables

Required environment variables for operation:

- **AGENT_WORKSPACE**: Root directory for all file operations (auto-set by CLI to workspace path)
- **GOOGLE_API_KEY**: API key for Gemini LLM provider
- **DEEPSEEK_API_KEY**: API key for DeepSeek LLM provider (optional, only if using DeepSeek)
- **MATERIALS_PROJECT_API_KEY**: API key for Materials Project structure downloads (optional, only if using MP)

Configuration in `profiles/llm_config.yaml` uses `${VAR}` syntax to reference environment variables.

## Development Philosophy

- **Always prefer built-in functionality**: Use built-in functions and classes from packages (LangGraph, LangChain, etc.) instead of creating custom implementations
- **Follow LangGraph best practices**: use context7 to fetch the documents and examples
- **Avoid unnecessary abstractions**: Don't create wrapper classes or custom providers when the underlying framework already provides the functionality
- **Keep it simple**: Custom code should only be added when the built-in functionality is insufficient for the specific requirements
- **Fail-fast approach**: Remove fallback functions and defensive layers - let LLM failures propagate cleanly rather than masking them
- **Message management**: Implement two-tier system - global conversation state for user interaction, local context for tool execution
- **Clean logging**: Streamlined logging with clear source identification and reduced verbosity
- **No backward compatibility compromises**: When refactoring, prioritize clean design over backward compatibility. Update all affected code immediately rather than maintaining multiple code paths or fallback mechanisms. If existing code conflicts with the new design, revise the existing code.
- **No emojis in code**: Do not use emojis in any code files, comments, logging output, or test output. Use plain text descriptions instead (e.g., "ERROR:" instead of "❌", "WARNING:" instead of "⚠️", "DONE" instead of "✅")

## LangGraph best practices
- **State management**: No direct state mutation - build update dictionaries and let LangGraph reducers handle merging. 
- **State update**: Nodes return partial state updates (dict) instead of full state objects; trust reducers to handle merging

## Project Structure

```
project-root/
├── agent/           # LangGraph-powered single agent with 4-phase lifecycle
│   ├── graph.py     # LangGraph state machine definition and phase-based routing
│   ├── nodes.py     # Graph nodes for each phase (BaseNode subclasses) and single GateNode for control flow
│   ├── tools.py     # Ultra-simple @tool decorator wrappers for MCP functions
│   ├── state.py     # LangGraph state schema with reducers and artifact encoding
│   └── schemas.py   # Pydantic models for structured data (WorkflowPlan, PlanAnalysis)
├── cli/             # Streaming natural language interactive loop
│   ├── app.py       # Main CLI with LangGraph integration
│   └── context.py   # Context management
├── mcp_tools/       # Core, QE, viz, SLURM tools (wrapped by @tool decorator)
│   ├── core.py      # fs_taskspace, ResultEnvelope, path validation
│   ├── qe.py        # make_input, collect_xml_outputs, query_qe_outputs, read_structure, scan_pseudopotentials, search_materials_project
│   ├── slurm.py     # emit_single
│   ├── store.py     # QEOutputStore for parsed QE results
│   └── viz.py       # plot with StyleManager
├── user_tools/      # User-extensible functions
└── profiles/        # HPC profile configurations
    ├── default.yaml # HPC settings
    └── llm_config.yaml # LLM provider settings
```

## MCP Tools Reference

All tools return `ResultEnvelope` with `{ok, data, warnings, errors, provenance}` format.

### Core Tools (mcp_tools/core.py)
- **fs_taskspace(task_id)**: Create task-specific subdirectory under AGENT_WORKSPACE
- **validate_workspace_path()**: Security validation preventing operations outside workspace
- **ensure_dict()**: Runtime conversion for LLM-serialized dict parameters

### QE Tools (mcp_tools/qe.py)
- **make_input(task_id, structure, params, pp_map)**: Generate QE input files from structured plan
- **read_structure(file_path)**: Parse structure files (CIF, POSCAR, etc.) using pymatgen
- **scan_pseudopotentials(pp_directory)**: Scan directory and create element→filename mapping
- **search_materials_project(query, output_path)**: Search MP database and download CIF structure
- **collect_xml_outputs()**: Parse QE XML outputs using qeschema and store in database
- **query_qe_outputs(query, task_ids)**: Natural language queries against stored calculation results

### SLURM Tools (mcp_tools/slurm.py)
- **emit_single(commands, resources, save_path)**: Generate batch script for sequential task execution

### Visualization Tools (mcp_tools/viz.py)
- **plot(series, config, save_path)**: Create publication-quality plots with StyleManager

### Phase-Specific Tool Access
- **PLAN**: No tools (structured LLM output only)
- **PREPARE**: read_structure, scan_pseudopotentials, search_materials_project, make_input, emit_single, fs_taskspace
- **POSTRUN**: collect_xml_outputs, query_qe_outputs, plot
- **ARCHIVE**: fs_taskspace

## Database Storage Infrastructure

**QEOutputStore** (`mcp_tools/store.py`) provides workspace-local SQLite database for parsed QE outputs:

- **Location**: `{workspace}/.store/qe_outputs.db`
- **Purpose**: Enables efficient querying of calculation results without re-parsing XML
- **Schema**: Scalar fields (total_energy, converged, fermi_energy, pressure) + JSON fields (forces, stress, k_points, eigenvalues, cell_parameters)
- **Usage**: `collect_xml_outputs()` writes parsed data; `query_qe_outputs()` reads with natural language queries
- **Benefits**: Fast queries, preserves full XML, supports task-based retrieval

## Message Management Architecture

Two-tier system prevents token explosion:
- **Global Messages**: User inputs and phase transition summaries (JSON format), persisted via checkpoints with `add_messages` reducer
- **Local Messages**: Tool execution context (system prompts, tool calls, intermediate steps), cleared after phase transitions to prevent pollution
- **Phase Summaries**: GateNode generates structured summaries: `=== HISTORICAL PHASE TRANSITION: {CURRENT} → {TARGET} ===` with PhaseSummary JSON

## Compute/Gate Routing Pattern

Efficient interrupt/resume with two node types:
- **Compute Nodes** (PlanNode, PrepareNode, PostrunNode, ArchiveNode): Execute heavy LLM calls and tools, store pending updates
- **Single GateNode**: Handles all phase transitions (PLAN→PREPARE→POSTRUN→ARCHIVE), generates summaries, processes user responses, supports back navigation

## Unified Tool Execution Pattern

All tool-using phases (PREPARE, POSTRUN, ARCHIVE) share a unified execution flow implemented in BaseNode.

### Three-Action State Machine

BaseNode.execute() implements three actions controlled by _decide_action():

1. **"propose"** - LLM generates tool calls, stores in phase_proposed_calls, sets phase_step="await_approval", creates interrupt
2. **"run"** - Executes approved tools with retry logic and automatic fixes, extracts artifacts, updates phase_step
3. **"finalize"** - Calls _format_phase_finalization() for custom messages, clears phase state, prepares transition

### Phase State Flow

```
None → propose tools → "await_approval" → user approves → None → run tools → "finalize" → phase transition
                          ↑                                           |
                          └── user requests changes ←────────────────┘
```

## Streamlined Logging System

The system provides comprehensive but efficient logging in `session.log` with clear source identification:

Three types of logging implemented, from different sources of code:
- **[USER]**: `agent/graph.py` - Logs user input when processing begins
- **[CALLBACK]**: `agent/graph.py` - SessionFileCallbackHandler class that logs LLM interactions
- **[INVOKING]**: `agent/nodes.py` - BaseNode._invoke_structured_llm and _invoke_tool_llm methods for LLM output logging

```
[USER] === INPUT: scf calculation for MoS2 monolayer ===
[CALLBACK] === CHAT MODEL INPUT START ===
[CALLBACK] Model: ChatGoogleGenerativeAI
[CALLBACK] Message batch 1:
[CALLBACK]   Message 1 [SystemMessage]: [Phase-specific system prompt]
[CALLBACK]   Message 2 [HumanMessage]: [User request]
[CALLBACK] === CHAT MODEL INPUT END ===
[INVOKING] === LLM OUTPUT ===
[INVOKING] Tool calls: [Detailed function calls with arguments]
[INVOKING] Parsed: [Parsed structured output ready for workflow processing]
```

## Artifact Handling

Artifacts use string encoding (`"type|path"`) to survive LangGraph checkpoint/resume cycles:
- **Format**: `encode_artifact(type, path)` → `"slurm_script|workspace/job.sbatch"`
- **Decoding**: `decode_artifact(artifact)` → `(type, path)` tuple
- **Benefits**: Hashable, serialization-proof, works with `add_unique` reducer
- **Valid types**: `qe_input`, `slurm_script`, `plot`, `plan`, `file`
