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

### Fail-Fast and Error Handling Principles

Follow these guidelines to ensure clear, debuggable error handling:

**1. Fail-fast on user configuration errors**
- Missing API keys, configuration values, or required files should raise exceptions immediately at function entry
- Use `ValueError` or `KeyError` with clear messages identifying the exact missing requirement
- Example: `raise ValueError("EMBEDDING_API_KEY environment variable not set")`
- **Why**: User errors should be caught before any expensive operations (API calls, file I/O)

**2. No defensive try-except wrappers**
- Do NOT wrap entire functions in broad `try-except` blocks that return `ok=False`
- Errors should propagate naturally to the caller
- Exception: Keep specific try-except blocks for intentional fallback logic (see #3)
- **Why**: Broad exception handlers mask real errors and make debugging harder

**3. Hoist shared logic to function tops**
- Config retrieval, API key validation, and shared setup should happen once at function entry
- If logic is needed by multiple branches (if/else), move it before the branch point
- **Why**: Eliminates code duplication, ensures validation happens early, makes control flow clearer

**4. Only catch exceptions for specific fallback behavior**
- Keep try-except blocks ONLY when you have intentional fallback/retry logic
- Add comments explaining the fallback strategy
- Example: Try to load cached index → if fails, rebuild from scratch
- **Why**: Makes intentional error handling explicit and separates it from bugs

**5. Clear error messages with context**
- Include the missing key path: `Configuration key 'indexing -> chunk_size' not found`
- Reference where to fix it: `Please verify your configuration file at profiles/llm_config.yaml`
- Specify the environment variable: `EMBEDDING_API_KEY environment variable not set`
- **Why**: Users can immediately identify and fix the issue

**Example from mcp_tools/rag.py:**

```python
# GOOD: Fail-fast with clear error
def _build_index(self):
    # Get API key at function entry (needed by all branches)
    api_key = resolve_env_var(self._get_config('api_key'))
    if not api_key:
        raise ValueError("EMBEDDING_API_KEY environment variable not set")

    embedding_model = self._get_config('indexing', 'embedding_model')
    output_dim = self._get_config('indexing', 'output_dimensionality')

    # Try to load existing index (specific fallback logic)
    if self._index_path.exists():
        try:
            self._vectorstore = FAISS.load_local(...)
            return ResultEnvelope(ok=True, ...)
        except Exception as e:
            logger.warning(f"Failed to load index: {e}. Rebuilding...")
            # Fall through to rebuild

    # Build index (no wrapper - let errors propagate)
    embedder = GoogleGenerativeAIEmbeddings(...)
    self._vectorstore = FAISS.from_documents(...)
    return ResultEnvelope(ok=True, ...)

# BAD: Defensive wrapper that masks errors
def _build_index(self):
    try:
        # ... entire function logic
        return ResultEnvelope(ok=True, ...)
    except Exception as e:
        logger.exception("Index building failed")
        return ResultEnvelope(ok=False, errors=[str(e)])
```

**Benefits:**
- Clearer errors: Missing API keys and config issues fail immediately with precise messages
- Simpler code: Eliminates defensive error handling and code duplication
- Better debuggability: Errors show exact source instead of being masked by broad exception handlers
- Faster failure: User errors detected at function entry, not deep in execution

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
│   └── schemas.py   # Pydantic models for structured data (ComputationalPlan, RouterResult, ClarifyResult, ToolSelectionReAct, ActItem, DeferredItem)
├── cli/             # Streaming natural language interactive loop
│   ├── app.py       # Main CLI with LangGraph integration
│   └── context.py   # Context management
├── mcp_tools/       # Core, QE, SLURM, python_exec tools (wrapped by @tool decorator)
│   ├── core.py      # fs_taskspace, ResultEnvelope, path validation
│   ├── qe.py        # make_input, collect_xml_outputs, query_qe_outputs, read_structure, scan_pseudopotentials, search_materials_project
│   ├── slurm.py     # emit_single
│   ├── store.py     # QEOutputStore for parsed QE results
│   └── python_exec.py  # python_exec_structure, python_exec_plot, plugin/validator systems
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

### Python Execution Tools (mcp_tools/python_exec.py)
- **python_exec_structure(code, work_dir, data_keys)**: Execute code to generate/manipulate structures (PREPARE phase)
  - Automatic validation: minimum distance >= 0.85 Angstrom
  - Required output: `structure` variable with `{'atoms': [...], 'cell_parameters': [9 floats]}`
  - Available plugin: `plugin_supercell_make(structure, reps)`
  - **data_keys**: Optional binding map to fetch database values by reference (see schema below)

- **python_exec_plot(code, work_dir, data_keys)**: Execute code for custom plots/analysis (POSTRUN phase)
  - No automatic validation
  - Convention: Save plots with `plt.savefig()` to create artifacts
  - **data_keys**: Optional binding map to fetch QE outputs from database

#### Data Keys Schema
Pass keys instead of full data to avoid token bloat:
- **SingleRef**: `["calc_id", "field"]`
- **List wrapper**: `{"list": [SingleRef, ...]}`
- **Dict wrapper**: `{"dict": {"key": SingleRef, ...}}`

Examples:
- Single value: `data_keys={"cell": ["scf", "cell_parameters"]}`
- Multiple values: `data_keys={"eigs": ["bands", "eigenvalues"], "kpts": ["bands", "k_points"]}`
- List: `data_keys={"cells": {"list": [["scf", "cell_parameters"], ["nscf", "cell_parameters"]]}}`
- Tuple: `data_keys={"pair": {"tuple": [["init", "cell_parameters"], ["final", "cell_parameters"]]}}`
- Dict: `data_keys={"by_stage": {"dict": {"init": ["scf", "cell_parameters"], "final": ["nscf", "cell_parameters"]}}}`

Available fields: `eigenvalues`, `k_points`, `fermi_energy`, `forces`, `stress`, `cell_parameters`, `atomic_positions`, `atomic_symbols`, `total_energy`, `converged`, `pressure`

#### Python Execution Tool Docstring Pattern

All python execution tools (`python_exec_structure`, `python_exec_plot`) follow a standardized docstring pattern with mandatory sections:

**1. First Line Description**
- Brief one-line summary of what the function does
- Example: "Execute Python code to generate/manipulate atomic structures."

**2. EXECUTION MODEL**
- Explains HOW the function works
- What happens during execution (sandboxing, pre-imported libs, plugins, validation)
- What each subsequent section means for the user
- Required for all execution tools

**3. REQUIRED OUTPUT CONTRACT**
- Variables that MUST be defined by user's code
- Format specification for each variable
- **If none required, explicitly state**: `REQUIRED OUTPUT CONTRACT: None`

**4. AUTOMATIC VALIDATION**
- Validators that run automatically after code execution
- Validation rules and thresholds (e.g., min distance >= 0.85 Angstrom)
- **If none, explicitly state**: `AUTOMATIC VALIDATION: None`

**5. AVAILABLE PLUGINS**
- Plugin functions available in execution namespace
- Function signatures and descriptions
- **If none, explicitly state**: `AVAILABLE PLUGINS: None`

**6. DATA FETCHING (optional)**
- Explanation of data_keys parameter
- Always includes: Schema, Examples, Available fields
- This section is ALWAYS present (parameter is optional, documentation is not)

**7. Args**
- Function parameters with descriptions
- Brief explanation of each parameter

**8. Returns**
- ResultEnvelope structure
- What's included in data dict (stdout, stderr, artifacts, extracted)

**Why this pattern?**
- **Clarity**: Users know exactly what to expect from each tool
- **Contracts**: REQUIRED OUTPUT enforces variable naming consistency
- **Safety**: AUTOMATIC VALIDATION prevents invalid outputs from propagating
- **Discoverability**: AVAILABLE PLUGINS shows what helper functions are accessible
- **Efficiency**: DATA FETCHING explains lazy loading mechanism to avoid token bloat
- **Consistency**: All execution tools follow identical documentation structure

**Section Meanings:**
- **EXECUTION MODEL**: What happens when code runs, what's in the environment, what's enforced
- **REQUIRED OUTPUT CONTRACT**: Variable naming contract that execution framework enforces (or None)
- **AUTOMATIC VALIDATION**: Safety/correctness checks that run without user request (or None)
- **AVAILABLE PLUGINS**: Helper functions injected into execution namespace (or None)
- **DATA FETCHING**: How to efficiently access database without passing large payloads (always present)

### Phase-Specific Tool Access
- **PLAN**: No tools (structured LLM output only)
- **PREPARE**: read_structure, scan_pseudopotentials, search_materials_project, make_input, emit_single, fs_taskspace, python_exec_structure
- **POSTRUN**: collect_xml_outputs, query_qe_outputs, python_exec_plot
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

## XML Format for Large Message Blocks

When adding large blocks of structured data to LLM conversations (evidence, database records, configuration):

**Always use XML format instead of custom text formats:**
- Better LLM comprehension (standard format widely understood by models)
- Automatic conversion with `xmltodict.unparse()`
- Clear hierarchical structure
- Easier to parse programmatically if needed

**Implementation pattern:**
```python
import xmltodict

# Convert dict to XML
data = {"evidence": [{"query_id": "...", "query": "...", "summary": "..."}]}
xml_str = xmltodict.unparse({"all_evidence": data}, pretty=True)
message = SystemMessage(content=xml_str)
```

**When to use XML:**
- Evidence context (tool selection, parameter inference)
- Database record listings
- Multi-item structured data
- Any content > 5 lines or with nested structure

**When NOT to use XML:**
- Short single values or simple strings
- Error messages (use plain text)
- User-facing display text (use plain text or markdown)
- JSON is already the natural format (e.g., plan.json artifacts)

**Example from evidence flow:**
```python
# Good: XML for structured evidence
all_summaries = [{"query_id": "abc", "query": "...", "summary": "..."}]
xml_content = xmltodict.unparse({"all_evidence": {"evidence": all_summaries}}, pretty=True)

# Bad: Custom text format
lines = ["[All Evidence]", f"[query_id]: {id}", ...]  # Harder for LLM to parse
```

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

## PlanNode Intelligent Routing

PlanNode uses a router-first approach to handle ambiguous or incomplete user requests:

**Router Decision Flow:**
1. **"plan"** - Clear intent, sufficient details → generate plan directly
2. **"clarify"** - Ambiguous/missing info → ask questions via interrupt
3. **"query"** - Needs RAG lookup (Step 2+, currently falls back to plan)

**Clarification Interrupt:**
- Uses ClarifyResult schema with 1-5 specific questions
- Interrupt type: "clarification" (distinguished by absence of phase_proposed_calls)
- After user responds, router re-evaluates (not direct to plan generation)

**Database Awareness:**
- PREPARE/POSTRUN phases receive database context via system message
- Lists available calc_ids to prevent invalid data_keys usage
- Uses QEOutputStore.list_available_calculations()

## Two-Stage Tool Execution

Tool execution uses a two-stage flow to minimize token usage and improve reliability:

**Stage 1: Tool Selection (Lightweight)**
- Uses ToolSelectionReAct schema with ReAct pattern: thought → act → deferred
- ActItem: Tools to run now (can execute in parallel)
- DeferredItem: Tools postponed with explicit dependencies (wait_for)
- LLM sees only tool names + short descriptions (no full schemas)

**Stage 2: Parameter Inference (Focused)**
- Dynamic binding: `_dynamical_binding_tools()` binds only selected tools
- Coverage validation: `_invoke_tool_llm_with_coverage()` ensures all tools called
- Retry logic: Up to MAX_TOOL_PROMPT_RETRIES (from config) with minimal feedback
- Failure handling: Returns to await_approval on retry exhaustion

**Benefits:**
- Reduced context size (no unused tool schemas)
- Better parameter inference (focused context)
- Explicit dependency tracking (deferred items)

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
- **Python execution artifacts**: Automatically collected from work_dir:
  - Plot files: `*.png, *.jpg, *.pdf` → type `plot`
  - Structure files: `*.cif, *.xyz, *.POSCAR` → type `file`
  - Data files: `*.json, *.csv` → type `file`

## Python Execution Plugin System

The python_exec module provides extensible plugin and validator systems for LLM-generated code execution.

### Adding New Plugins

Plugins are functions available in the execution context (e.g., `plugin_supercell_make`).

**Steps**:
1. Add function in `mcp_tools/python_exec.py` with `@register_plugin('plugin_name')` decorator
2. Use signature: `plugin_name(args) -> result`
3. For structure plugins: use dict format `{'atoms': [...], 'cell_parameters': [...]}`
4. Document in `profiles/plugins.yaml` for LLM reference

**Example**:
```python
@register_plugin('plugin_structure_perturb')
def plugin_structure_perturb(structure: Dict, displacement: float) -> Dict:
    """Apply random displacements to atoms."""
    # Implementation
    return perturbed_structure
```

### Adding New Validators

Validators run after code execution to check outputs (e.g., `validator_structure_min_distance`).

**Steps**:
1. Add function in `mcp_tools/python_exec.py` with `@register_validator('validator_name')` decorator
2. Use signature: `validator_name(exec_globals: Dict, params: Dict) -> Tuple[bool, str]`
3. Return `(True, success_msg)` or `(False, error_msg)`
4. Access extracted outputs via `params['_extracted']` (canonical source)
5. Optionally: Add to wrapper function for automatic validation (like `python_exec_structure`)

**Example**:
```python
@register_validator('validator_structure_symmetry')
def validator_structure_symmetry(exec_globals: Dict, params: Dict) -> Tuple[bool, str]:
    """Verify structure has expected space group."""
    extracted = params.get('_extracted', {})
    structure = extracted['structure']
    # Check symmetry
    return True, "Validation passed"
```
