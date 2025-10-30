# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

This is a single-agent, chat-style CLI system powered by **LangGraph** for running first-principles computational studies (Quantum ESPRESSO, VASP, LAMMPS). The agent uses configurable LLM providers (Gemini, OpenAI, local models) with RAG-enhanced context retrieval to help users through a natural language interface to plan calculations, generate inputs, and prepare HPC job scripts.

## Workflow Summary

The system implements a 2-phase loop workflow with interrupt-based human-in-the-loop control:

1. **PLAN** - User request intake, optional RAG retrieval, structured plan generation, and approval with unified phase transition
2. **PREPARE** - Evidence-based tool selection, input file generation, and SLURM job script emission with interrupt-based user approval

Key features:
- **LangGraph state machine**: Interactive PLAN ↔ PREPARE loop with unified phase transitions for continuous refinement
- **Native interrupt-based human-in-the-loop**: Uses LangGraph's `interrupt()` and `Command(resume=...)` for approval gates
- **RAG-enhanced context**: FAISS-based semantic search with evidence persistence for improved tool selection
- **Multi-LLM support**: Gemini, OpenAI, and local models via unified factory interface
- **Evidence-based tool execution**: Two-stage tool selection with automatic parameter inference
- **Software-agnostic**: Supports Quantum ESPRESSO, VASP, LAMMPS through unified python_exec framework
- **Node-specific tool access**: Different phases access different tool subsets with phase-based routing

## Important Notes

- `/.vaspilot` is a reference project directory that should only be read when necessary for understanding similar implementations
- `/.ref/` contains example input files and job scripts for reference of default values
- All tools return ResultEnvelope: `{ ok, data, warnings, errors, provenance }`
- LLM providers configured via environment variables and `profiles/llm_config.yaml`
- AGENT_WORKSPACE environment variable controls all file operations (auto-set by CLI)
- fs_taskspace only accepts task_id parameter (root is always AGENT_WORKSPACE)
- All MCP tools validate paths to prevent operations outside workspace
- RAG indices stored in `./reference_docs/` directory, built via `user_tools/build_rag_index.py`
- Evidence system stores RAG query results in workspace-local SQLite database

## Testing Guidelines

When creating test files under `./tests_fin`, use helper functions from `tests_fin/_utils.py`:
- `mock_prompt_ask(tool_proposal_count)`: Mock user prompts during PREPARE phase to prevent infinite loops
- `configure_references(workspace_path, reference)`: Copy pre-built RAG indices ('qe' or 'vasp') to test workspace, avoiding slow index rebuilding during tests

## Environment Variables

Required environment variables for operation:

- **AGENT_WORKSPACE**: Root directory for all file operations (auto-set by CLI to workspace path)
- **GOOGLE_API_KEY**: API key for Gemini LLM provider
- **OPENAI_API_KEY**: API key for OpenAI LLM provider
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
├── agent/           # LangGraph-powered single agent with 2-phase lifecycle
│   ├── graph.py     # LangGraph state machine, SessionFileCallbackHandler for logging
│   ├── nodes.py     # Graph nodes: BaseNode, GateNode, PlanNode, PrepareNode
│   ├── tools.py     # Ultra-simple @tool decorator wrappers for MCP functions
│   ├── state.py     # LangGraph state schema with reducers and artifact encoding
│   ├── schemas.py   # Pydantic models for plans, tools, evidence, and phase control
│   └── llm_factory.py  # LLM provider factory (Gemini, OpenAI, local models)
├── cli/             # Streaming natural language interactive loop
│   └── app.py       # Main CLI with LangGraph integration and workspace management
├── mcp_tools/       # Core tools (wrapped by @tool decorator in agent/tools.py)
│   ├── core.py      # fs_taskspace, ResultEnvelope, path validation
│   ├── io.py        # make_input, read_files, scan_pseudopotentials, search_materials_project
│   ├── slurm.py     # make_jobscript (SLURM batch script generation)
│   ├── python_exec.py  # python_exec_save_structure, python_exec_make_input, plugin/validator systems
│   ├── rag.py       # RAG retrieval with FAISS vectorstore and Gemini embeddings
│   └── store.py     # EvidenceStore for workspace-local SQLite database
├── user_tools/      # User-extensible utilities
│   └── build_rag_index.py  # RAG index builder for reference documentation
├── tests_fin/       # Test suite with helper utilities
│   ├── _utils.py    # mock_prompt_ask, configure_references helpers
│   └── test_*.py    # Test files for QE, VASP, LAMMPS workflows
└── profiles/        # Configuration files
    └── llm_config.yaml # LLM providers, RAG settings, execution limits
```

## MCP Tools Reference

All tools return `ResultEnvelope` with `{ok, data, warnings, errors, provenance}` format.

### Core Tools (mcp_tools/core.py)
- **fs_taskspace(task_id)**: Create task-specific subdirectory under AGENT_WORKSPACE
- **validate_workspace_path()**: Security validation preventing operations outside workspace
- **ensure_dict()**: Runtime conversion for LLM-serialized dict parameters

### I/O Tools (mcp_tools/io.py)
- **make_input(input_data)**: Low-level file writer used internally by python_exec_make_input
  - Writes files dict to disk with workspace validation
  - Available for direct use but typically called by python_exec_make_input
- **read_files(file_path)**: Read file content as string with binary/size guards (max 5000 chars)
- **scan_pseudopotentials(pp_directory)**: Scan directory and create element→filename mapping
- **search_materials_project(query, output_path)**: Search MP database and download CIF structure

### SLURM Tools (mcp_tools/slurm.py)
- **make_jobscript(commands, resources, save_path)**: Generate SLURM batch script for sequential task execution

### Python Execution Tools (mcp_tools/python_exec.py)
- **python_exec_save_structure(code, saved_structure_file)**: Execute code to read/generate/manipulate and save structures (PREPARE phase)
  - Working directory is always AGENT_WORKSPACE environment variable
  - Automatic validation: minimum distance >= 0.85 Angstrom
  - Required output: `structure` variable as pymatgen Structure object
  - Automatically saves structure to saved_structure_file (CIF format)
  - Pre-imported modules: pymatgen, numpy, scipy, matplotlib, pandas
  - No plugins currently enabled - pymatgen provides comprehensive built-in functionality

- **python_exec_make_input(code, base_path, software, templates)**: Execute LLM code to generate input files with template merging (PREPARE phase)
  - Working directory is always AGENT_WORKSPACE environment variable
  - Software-agnostic: works for QE, VASP, LAMMPS without engine-specific logic
  - Code MUST define `fragments` dict with string blocks for placeholder substitution
  - Templates parameter is mandatory, uses `${PLACEHOLDER}` syntax
  - Splits responsibility: LLM writes templates + code; code generates precision-sensitive blocks
  - Calls make_input internally to write files to disk
  - Automatic validation: placeholder coverage, line ending normalization
  - Pre-imported modules: pymatgen, numpy, scipy (same as python_exec_save_structure)


## Data Fetching Design (Historical Note)

The python_exec tools originally supported a `data_keys` parameter for lazy loading
of data from the QE output store to avoid token bloat. This feature has been removed
as the system evolved.

**Original design**:
- Pass keys instead of full data: `data_keys={"cell": ["scf", "cell_parameters"]}`
- Values fetched from database and injected into execution namespace
- SingleRef format: `["calc_id", "field"]`
- Wrapper formats for collections: `{"list": [...]}`, `{"dict": {...}}`
- Available fields: eigenvalues, k_points, fermi_energy, forces, stress, cell_parameters, atomic_positions, atomic_symbols, total_energy, converged, pressure

**Current approach**:
- Structure data read via `read_files()` tool to get CIF content
- Parse directly in python_exec code using `Structure.from_file()`
- Simpler, more explicit workflow without database coupling

#### Python Execution Tool Docstring Pattern

All python execution tools (`python_exec_save_structure`, `python_exec_make_input`) follow a standardized docstring pattern with mandatory sections:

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

### RAG and Evidence Tools (mcp_tools/rag.py, mcp_tools/store.py)
- **RAGRetrieval** (internal): FAISS-based semantic search with Gemini embeddings
  - Loads pre-built indices from `./reference_docs/`
  - Returns relevant documentation chunks with similarity scores
  - Configurable via `llm_config.yaml` (chunk_size, overlap, top_k)
- **EvidenceStore** (internal): Workspace-local SQLite database for evidence persistence
  - Stores RAG query results with unique query_ids
  - Enables evidence-based tool selection in PREPARE phase
  - Automatically created in workspace directory

### Phase-Specific Tool Access
- **PLAN**: No direct tools (structured LLM output, optional RAG retrieval)
- **PREPARE**: python_exec_make_input, python_exec_save_structure, read_files, scan_pseudopotentials, search_materials_project, make_jobscript, fs_taskspace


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
- **Compute Nodes** (PlanNode, PrepareNode): Execute heavy LLM calls and tools, store pending updates
- **Single GateNode**: Handles all phase transitions (PLAN ↔ PREPARE loop), generates summaries, processes user responses

## Unified Tool Execution Pattern

The PREPARE phase uses a unified execution flow implemented in BaseNode.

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


## Two-Stage Tool Execution

Tool execution uses a two-stage flow to minimize token usage and improve reliability:

**Stage 1: Tool Selection (Lightweight)**
- Uses ToolSelectionReAct schema with ReAct pattern: thought → act → deferred
- ActItem: Single tool to run now (sequential execution)
- DeferredItem: Tools postponed with explicit dependencies (wait_for)
- LLM sees only tool names + short descriptions (no full schemas)

**Stage 2: Parameter Inference (Focused)**
- Dynamic binding: `_dynamical_binding_tools()` binds only selected tool
- Coverage validation: `_invoke_tool_llm_with_coverage()` ensures tool is called
- Retry logic: Up to MAX_TOOL_PROMPT_RETRIES (from config) with minimal feedback
- Failure handling: Returns to await_approval on retry exhaustion

**Benefits:**
- Reduced context size (no unused tool schemas)
- Better parameter inference (focused context)
- Explicit dependency tracking (deferred items)
- Simpler execution flow with sequential tool calls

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

Plugins are functions available in the execution context (e.g., custom structure manipulation functions).

**Steps**:
1. Add function in `mcp_tools/python_exec.py` with `@register_plugin('plugin_name')` decorator
2. Use signature: `plugin_name(args) -> result`
3. For structure plugins: return pymatgen Structure objects or compatible dict format
4. Update docstrings of python_exec tools to document new plugins

**Example**:
```python
@register_plugin('plugin_structure_perturb')
def plugin_structure_perturb(structure: Dict, displacement: float) -> Dict:
    """Apply random displacements to atoms."""
    # Implementation
    return perturbed_structure
```

**Note**: Currently no active plugins - pymatgen provides comprehensive built-in functionality. Plugin system remains available for domain-specific extensions.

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

## Evidence System

The evidence system provides RAG-enhanced context retrieval with workspace-local persistence.

**Architecture**:
- **RAG Retrieval** (`mcp_tools/rag.py`): FAISS-based semantic search using Gemini embeddings
- **Evidence Store** (`mcp_tools/store.py`): SQLite database for evidence persistence
- **Query-Evidence Mapping**: Each RAG query assigned unique query_id for tracking

**Workflow**:
1. **PLAN Phase**: Optional RAG retrieval for complex queries (router decides if needed)
2. **Evidence Storage**: Query results stored in EvidenceStore with summaries
3. **PREPARE Phase**: Evidence context injected for tool selection and parameter inference
4. **Tool Selection**: LLM uses evidence to choose appropriate tools and infer parameters

**Configuration** (`profiles/llm_config.yaml`):
```yaml
rag:
  api_key: ${GOOGLE_API_KEY}
  indexing:
    chunk_size: 1000
    chunk_overlap: 200
    embedding_model: models/embedding-001
  retrieval:
    top_k: 5
```

**Pre-built Indices**:
- Stored in `./reference_docs/{software}/faiss_index/`
- Built via `user_tools/build_rag_index.py`
- Supports QE, VASP, LAMMPS documentation

## LLM Provider Factory

The LLM factory (`agent/llm_factory.py`) provides unified LLM provider management.

**Supported Providers**:
- **Gemini**: Google Generative AI (default)
- **OpenAI**: GPT-4 and compatible models
- **Local**: Ollama and compatible endpoints

**Configuration** (`profiles/llm_config.yaml`):
```yaml
llm_provider:
  name: gemini  # or openai, local
  model: gemini-2.0-flash-exp
  api_key: ${GOOGLE_API_KEY}
  temperature: 0.0
```

**Usage Pattern**:
```python
from agent.llm_factory import get_llm

# Get configured LLM instance
llm = get_llm()

# Use with LangChain/LangGraph
response = llm.invoke(messages)
```

**Features**:
- Environment variable resolution with `${VAR}` syntax
- Model-specific default parameters
- Consistent interface across providers
