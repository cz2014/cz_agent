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
│   ├── core.py      # fs_taskspace, ResultEnvelope (Pydantic)
│   ├── qe.py        # make_input, collect
│   ├── slurm.py     # emit_single
│   └── viz.py       # plot
├── user_tools/      # User-extensible functions
└── profiles/        # HPC profile configurations
    ├── default.yaml # HPC settings
    └── llm_config.yaml # LLM provider settings
```

## WorkflowPlan Schema

The system now uses **WorkflowPlan** (replacing the old QEPlan) to support multi-task workflows with dependencies:

- **meta**: Workflow identification and versioning (`{id: "Si-exp-001", version: 3}`)
- **objectives**: Compact text descriptions of workflow goals
- **topology**: Task definitions with dependencies (`tasks: [{id: "scf", engine: "pw.x"}, {id: "bands", depends_on: ["scf"]}]`)
- **resources**: HPC resource requirements
- **materials**: Material and structure specifications
- **directives**: Free-text instructions for calculation details

This enables complex workflows like: SCF → NSCF → Band Structure calculations with proper dependency management.

## LLM Configuration

The system supports multiple LLM providers with automatic tool calling capabilities:

- **Gemini** (default): Google AI API, fast responses, excellent function calling
- **DeepSeek**: Cost-effective, OpenAI-compatible API
- **Local models**: Via Ollama or inference servers, privacy-focused

### Tool Calling Architecture
- **Ultra-simple approach**: LangChain's `@tool` decorator applied directly to MCP functions
- **Zero wrapper overhead**: MCP functions (like `make_input`, `emit_single`) used directly
- **Auto-documentation**: Tool descriptions auto-extracted from docstrings
- **Node-specific tools**: Each workflow phase accesses different tool subsets via `get_tools_for_phase()`
- **State-compatible execution**: Tool results integrated via update dictionaries following LangGraph patterns
- **Preserved functionality**: ResultEnvelope objects pass through unchanged
- **Workspace-aware execution**: All tools automatically operate within AGENT_WORKSPACE
- **Path validation**: Built-in security to prevent file operations outside workspace
- **Simplified artifact tracking**: String-encoded artifacts ("type|path") for hashability

API keys are managed via environment variables:
```bash
export GOOGLE_API_KEY="your-gemini-key"
export DEEPSEEK_API_KEY="your-deepseek-key"
```

Provider selection and model settings are configured in `profiles/llm_config.yaml`.

## Message Management Architecture

The system implements a **two-tier message management system** to prevent token explosion and maintain clean conversation state:

### Global vs Local Message Context

**Global Messages (Persistent State):**
- User input messages from the CLI interface
- High-level phase transition summaries (e.g., "Generated 3 files for QE calculations")
- Final responses that users should see in conversation history
- Managed by LangGraph's built-in `add_messages` reducer
- Persisted across sessions via checkpoints

**Local Messages (Execution Context):**
- System prompts for LLM tool execution within nodes
- Tool call requests and detailed responses during execution loops
- Intermediate conversation steps during multi-step tool workflows
- Kept within node execution scope and not persisted to global state
- Prevents conversation history pollution from internal tool communications

**Node Message Management (agent/nodes.py):**
- **PLAN Phase**: Handles structured plan generation with interrupt-based refinement
- **PREPARE Phase**: Generates QE inputs and SLURM scripts from approved plan
- **POSTRUN Phase**: Analyzes calculation results and creates visualizations
- **ARCHIVE Phase**: Archives calculation results and cleans workspace
- **GateNode**: Generates structured phase summaries with format:
  ```
  === PHASE TRANSITION: {CURRENT} → {TARGET} ===
  Phase Summary:
  {JSON formatted PhaseSummary object}
  ```

**Benefits:**
- **Token efficiency**: Tool execution details don't accumulate in global conversation
- **Clean UI**: Users see high-level summaries, not verbose tool interactions
- **Scalable**: System can handle long sessions without exponential token growth
- **Interrupt-safe**: Message management works correctly with LangGraph's native interrupts

## Compute/Gate Routing Pattern

The system implements a **compute/gate pattern** to efficiently handle LangGraph's interrupt/resume cycles:

**Compute Nodes (BaseNode subclasses):**
- **PlanNode, PrepareNode, PostrunNode, ArchiveNode**: Perform heavy computational work
- Execute LLM calls, tool invocations, and complex logic
- Store pending updates before interrupts (pending_assistant_msg)
- Each phase has its own compute node with phase-specific tools and prompts

**Gate Node (Single parameterized instance):**
- **Universal control flow**: Single GateNode instance handles all phase transitions
- Inherits from BaseNode to gain LLM access for summary generation
- Dynamically determines current phase from state and routes accordingly
- Generates phase transition summaries in unified JSON format
- Processes pending updates from compute nodes after resume
- Routes to next phase using PHASE_TRANSITIONS dictionary: PLAN→PREPARE→POSTRUN→ARCHIVE
- Routes to previous phase using BACK_TRANSITIONS dictionary: PREPARE→PLAN, POSTRUN→PREPARE, ARCHIVE→POSTRUN

**Benefits:**
- **Efficient replay**: Only lightweight gate replays on resume, not heavy compute work
- **Clean separation**: Compute nodes can't interrupt, gates can't do heavy work
- **Simplified architecture**: Single gate instance instead of multiple gate classes
- **Predictable flow**: Phase transitions are explicit and centralized

## Unified Tool Execution Pattern

All tool-using phases (PREPARE, POSTRUN, ARCHIVE) share a unified execution flow implemented in BaseNode. This ensures consistent behavior across phases while allowing phase-specific customization.

### Three-Action State Machine

The BaseNode.execute() method implements a three-action pattern controlled by _decide_action():

1. **"propose"** - Generate tool calls and request user approval
   - Invokes LLM with phase-specific prompts to propose tools
   - Sets phase_step to "await_approval"
   - Stores proposed calls in phase_proposed_calls
   - Creates interrupt for user approval

2. **"run"** - Execute approved tools
   - Runs tools from phase_proposed_calls
   - Implements retry logic with automatic fixes
   - Extracts artifacts from tool outputs
   - Updates phase_step based on results

3. **"finalize"** - Complete the phase
   - Calls _format_phase_finalization() for custom messages
   - Clears phase_step and proposed calls
   - Prepares for phase transition

### Phase State Flow

```
None → propose tools → "await_approval" → user approves → None → run tools → "finalize" → phase transition
                          ↑                                           |
                          └── user requests changes ←────────────────┘
```

### Customization Points

Each phase (PrepareNode, PostrunNode, ArchiveNode) inherits the unified flow but customizes:

- **_get_system_prompt()**: Phase-specific instructions for the LLM
- **_format_phase_finalization()**: Custom completion messages based on artifacts
- **_get_artifact_patterns()**: Regex patterns to extract phase-specific outputs
- **_build_conversation_with_context()**: Adds phase-specific context (e.g., workspace for POSTRUN)

### Benefits

- **Consistency**: All phases handle interrupts, retries, and errors the same way
- **Maintainability**: Single implementation to debug and enhance
- **Extensibility**: New phases just need to extend BaseNode and override customization points
- **User Experience**: Predictable approval flow across all tool-executing phases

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

## Tool Function Parameter Type Handling

The system implements a robust two-layer approach for handling tool function parameters that accommodates LLM serialization quirks:

### Parameter Type Categories

1. **Pydantic Models** (e.g., `Structure` in `make_input`):
   - Have built-in schemas exposed to LLMs
   - Handled directly without string conversion
   - Type hints remain as the model type only

2. **Plain Dict Parameters** (e.g., `params`, `pp_map`, `resources`):
   - Type hints: `Union[Dict, str]` to accept both formats
   - Runtime conversion using `ensure_dict` utility
   - Handles LLM tendency to serialize dicts as strings

3. **List of Dicts** (e.g., `series` in `viz.plot`):
   - Can be string representation of entire list
   - Can contain individual string items
   - Recursive conversion handling

### Two-Layer Validation

1. **LangChain Layer** (compile-time):
   - Validates against function type hints
   - Must accept `Union[Dict, str]` for dict parameters
   - Prevents validation errors before runtime

2. **Runtime Layer** (execution-time):
   - Converts string representations to actual dicts
   - Uses `ast.literal_eval` for safe parsing
   - Provides clear error messages on failure

### Implementation Pattern

```python
# Type hint accepts both dict and string
def tool_function(
    data: Union[Dict, str],
    config: Optional[Union[Dict[str, Any], str]] = None
) -> ResultEnvelope:
    # Runtime conversion
    data = ensure_dict(data, "data") if data else {}
    config = ensure_dict(config, "config") if config else None
```

### Examples

- **qe.make_input**: Structure stays as Pydantic model, params/pp_map accept strings
- **viz.plot**: Series can be string, list of dicts, or list with string items
- **slurm.emit_single**: Resources parameter accepts dict or string representation

This defensive approach ensures compatibility with various LLM providers while maintaining type safety and clear error handling.

## Artifact Handling and Hashable Type Solution

The system uses a **string encoding strategy** for artifacts to avoid unhashable type errors that occur during LangGraph checkpoint/resume cycles.

### The Problem
- Pydantic models and dicts are unhashable types that fail when used with `set()` operations
- After checkpoint/resume, Pydantic objects deserialize as plain dicts
- Code expecting object attributes (`.path`, `.type`) breaks with `AttributeError`
- Complex type unions (`List[Union[Tuple, Dict, Artifact]]`) create maintenance nightmares

### The Solution: String Encoding
Artifacts are encoded as simple strings in the format `"type|path"`:
- **Example**: `"slurm_script|workspace/job.sbatch"`
- **Encoding**: `encode_artifact(type, path)` escapes pipes and validates types
- **Decoding**: `decode_artifact(artifact)` returns `(type, path)` tuple
- **Reducer**: Uses built-in `add_unique` which handles strings perfectly

### Benefits
- **Serialization-proof**: Strings survive all checkpoint/resume cycles unchanged
- **Hashable**: Strings work with `set()` operations for deduplication
- **Simple**: No Pydantic models, no complex type handling, just strings
- **Efficient**: No validation overhead, smaller memory footprint
- **Debuggable**: Human-readable format in logs and state

### Implementation Details
- **State definition**: `artifacts: Annotated[List[str], add_unique]`
- **Valid types**: `"qe_input"`, `"slurm_script"`, `"plot"`, `"plan"`, `"file"`
- **Pipe escaping**: `"|"` in paths becomes `"||"` (rare but handled)
- **Location**: `agent/state.py` contains `encode_artifact()` and `decode_artifact()`
