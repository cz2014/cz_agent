# Schedule for cz_agent project — A Single‑Agent First-Principles Student Agent (CLI, MCP Tools, LangGraph)


---

## 1) Purpose & Scope

**Goal.** Deliver a **single‑agent, chat‑style CLI** powered by **LangGraph** that helps a user run first‑principles studies with **Quantum ESPRESSO (QE)** by: (i) organizing the request and proposing a plan for approval, (ii) generating consistent input files and a **single `sbatch` script**, (iii) pausing while the user submits/runs on HPC, and (iv) resuming later to parse, analyze, and visualize results. The system must be reproducible and extensible by user‑authored tools.

**Current scope (MVP).**

* **Single agent** powered by **LangGraph** state machine.
* **LLM Support**: **Gemini** (default), **DeepSeek**, and **local models** via configurable providers.
* **QE‑focused** (inputs + consolidated parser). XML deep parsing is deferred but anticipated.
* **Interactive, natural‑language CLI** with streaming responses (no command memorization).
* **Manual job submission** by the user; **one `sbatch` script is emitted by the agent** (required).
* **Minimal MCP toolset** (small, robust surface).
* **User‑extensible functions** (docstring‑described, auto‑discoverable).
* **Consistent visualization style.**
* **State persistence** via LangGraph checkpoints for session resumption.

**Deferred.** Multi‑agent routing (easier with LangGraph subgraphs); SLURM job decomposition/arrays/dependencies; remote submission/monitoring; additional engines; documentation/tests/examples.

---

## 2) LangGraph State Machine & Lifecycle Model

The system uses **LangGraph** to implement a **four-phase state machine**, with **non‑linear transitions** allowing users to move between phases fluidly. **LangGraph handles state persistence**, checkpointing, and streaming responses automatically. **Human-in-the-loop workflow is implemented via native LangGraph interrupts**.

### Phases

1. **PLAN** — intake, assumptions, plan proposal with **interrupt-based approval and refinement loop**; writes `plan.json`.
2. **PREPARE** — generate QE inputs and **emit a single `sbatch` script** with **interrupt-based HPC wait**; writes artifacts manifest.
3. **POSTRUN** — on user's return: parse outputs, analyze, and visualize; can be re‑entered as more results appear.
4. **ARCHIVE** — optional tidy/bundle to close out a study and clean checkpoints.

### Allowed transitions 

* **PLAN → PREPARE** (after interrupt-based approval)
* **PLAN → POSTRUN** (if user already has results to parse)
* **PLAN → ARCHIVE** (abort/close)
* **PREPARE → POSTRUN** (after interrupt-based HPC wait completion)
* **PREPARE → PLAN** (user changes objectives or parameters)
* **PREPARE → ARCHIVE** (close without running)
* **POSTRUN → PLAN** (user decides on new calculations based on partial results)
* **POSTRUN → PREPARE** (generate more inputs/scripts informed by analysis)
* **POSTRUN → ARCHIVE** (finalize and clean)
* **ARCHIVE → PLAN** (start a new campaign)

### LangGraph State Schema (Current Implementation)

```python
from typing import Sequence, Annotated
from langgraph.graph.message import add_messages

def add_unique(existing: list, new: list) -> list:
    """Add items avoiding duplicates while preserving order."""
    if not existing:
        return new if new else []
    if not new:
        return existing
    seen = set(existing)
    return existing + [x for x in new if x not in seen]

class AgentState(TypedDict):
    """State schema following LangGraph best practices with proper reducers."""
    phase: Literal["PLAN", "PREPARE", "POSTRUN", "ARCHIVE"]
    messages: Annotated[Sequence[BaseMessage], add_messages]  # Built-in message reducer
    artifacts: Annotated[List[str], add_unique]  # Custom deduplication reducer  
    errors: Annotated[List[str], add_unique]  # Custom deduplication reducer
    plan: Optional[Dict[str, Any]]
    workspace: str
    context: Dict[str, Any]
    llm_provider: str  # gemini, deepseek, local
    # Workflow management fields
    user_input: Optional[str]
    last_tool_result: Optional[Dict[str, Any]]
    session_id: Optional[str]
    # Tool calling workflow fields
    tool_proposals: Optional[List[Dict[str, Any]]]
    tool_results: Optional[List[Dict[str, Any]]]
    last_response: Optional[str]
```

**Key Implementation Details:**
- **Native interrupt-based workflow**: Uses LangGraph's `interrupt()` and `Command(resume=...)` for human-in-the-loop interactions
- **Plan approval with refinement**: Users press Enter to approve or type feedback to iteratively refine plans
- **HPC wait interrupts**: System pauses after generating files, resumes when user completes job submission
- **Nodes return dict updates only**: All workflow nodes return partial state updates (e.g., `{"phase": "PREPARE", "messages": [...]}`) instead of full state objects
- **Reducers handle merging**: LangGraph automatically merges updates using built-in `add_messages` and custom `add_unique` reducers
- **No direct state mutation**: Nodes build update dictionaries without mutating the state object
- **Proper checkpointing**: State persistence works correctly with LangGraph's checkpoint system
- **Unified prompt architecture**: All phase-specific prompts centralized in `llm_config.yaml` for consistency and maintainability
- **LLM-powered all phases**: Every workflow phase (PLAN, PREPARE, POSTRUN, ARCHIVE) uses LLM-driven tool selection and intelligent analysis
- **Clean separation of concerns**: Presentation formatting separated from workflow logic in dedicated `formatters.py` module
- **Simplified error handling**: Removed unused error classes, implemented fail-fast pattern to prevent infinite loops
- **Token explosion prevention**: Two-tier message management prevents tool execution details from accumulating in conversation history
- **Configurable iteration limits**: `max_refinements` and `max_retries` settings in `llm_config.yaml` prevent endless loops
- **Duplicate message elimination**: Single entry point for user messages prevents duplicate processing
- **Enhanced structured output logging**: Tool calls and function responses properly captured in session logs with detailed debugging information


---

## 3) LLM Integration & MCP Tooling

### LLM Configuration

The system supports multiple LLM providers through a unified configuration system:

```yaml
# profiles/llm_config.yaml
default_provider: gemini  # gemini, deepseek, local

providers:
  gemini:
    api_key: ${GOOGLE_API_KEY}
    model: gemini-1.5-flash
    temperature: 0.7
    
  deepseek:
    base_url: https://api.deepseek.com/v1
    api_key: ${DEEPSEEK_API_KEY}
    model: deepseek-chat
    temperature: 0.7
    
  local:
    base_url: http://localhost:11434  # Ollama
    model: llama3.1:8b
    temperature: 0.7
```

### MCP Tools (QE‑focused, required functions)

All tools are deterministic and return a standard **ResultEnvelope**
`{ ok, data, warnings, errors, provenance }`. Exceptions never propagate; they are captured and surfaced.

### Core (2)

1. **`core.safe_call(fn, **kwargs)`** — wraps any call; returns `ok:false` with error details on exceptions.
2. **`core.fs_workspace(root)`** — ensures canonical layout:
   `inputs/`, `outputs/`, `scripts/`, `figures/`, `manifests/`.

### QE (2)

3. **`qe.make_input(task, structure, params, workspace)`** — single generator for QE (`task ∈ {scf, relax, nscf, bands}`) writing `.in` files and a manifest (PP map and hashes, k‑grid, ecut, XC).
   *Scope note:* standard text inputs only; XML generation is QE’s job and will be parsed later.
4. **`qe.collect(workdir_or_files)`** — single consolidated parser that gathers **final energy**, **forces**, **stress**, **basic convergence/timing**, and **common error signatures** from standard QE outputs; designed to incorporate QE `.xml` later without changing its interface.

### Visualization (1)

5. **`viz.plot(series, kind, style_profile, save_path)`** — uniform figures (`kind`: `"energy-vs-shift"`, `"convergence"`, `"line"`, `"scatter"`), honoring a shared style profile for consistent appearance.

### User extensions (2)

6. **`usertools.discover(dir)`** — scans `user_tools/`, reads docstrings (Purpose/Inputs/Outputs/Example), and registers functions.
7. **`usertools.apply(name, payload)`** — invokes a registered user function (e.g., a **stress‑diagonal sum**), returning a **ResultEnvelope**.

### Tool-Calling Integration (Ultra-Simplified Architecture)

**Key Innovation**: LangChain's `@tool` decorator is applied **directly** to MCP functions without any intermediate wrapper layers. This eliminates redundancy and follows the "prefer built-in functionality" principle.

**Implementation**: Located in `agent/tools.py`:
```python
from langchain_core.tools import tool
from mcp_tools.qe import make_input, collect
from mcp_tools.slurm import emit_single
from mcp_tools.core import fs_workspace
from mcp_tools.viz import plot

# Direct wrapping - preserves all functionality
qe_input_tool = tool(make_input)
qe_collect_tool = tool(collect)
slurm_tool = tool(emit_single)
workspace_tool = tool(fs_workspace)
viz_tool = tool(plot)
```

**Benefits**:
- **Zero overhead**: MCP functions used directly, ResultEnvelope preserved
- **Auto-documentation**: Docstrings become tool descriptions automatically  
- **Type safety**: Function signatures auto-generate argument schemas
- **Maintainability**: Single source of truth - change MCP function, tool updates automatically

**Node-Specific Tool Access**: Different workflow phases access tool subsets via `get_tools_for_phase()`:
- **PLAN**: `[qe_input_tool, slurm_tool, workspace_tool]` for planning and proposals
- **PREPARE**: `[qe_input_tool, slurm_tool, workspace_tool]` for execution
- **POSTRUN**: `[qe_collect_tool, viz_tool, workspace_tool]` for intelligent analysis and visualization
- **ARCHIVE**: `[workspace_tool]` for report generation and cleanup

**Tool Execution**: All phases use LLM-driven tool selection with proper ToolNode integration. The LLM decides which tools to call and interprets results intelligently, transforming the system from basic formatters into AI-powered analysis agents.

### Message Management System

The system implements a **two-tier message architecture** to prevent token explosion while maintaining clean conversation state:

**Global Message State:**
- User input messages from CLI (`HumanMessage`)
- Phase transition summaries (`AIMessage`) 
- High-level responses visible to users
- Persisted via LangGraph checkpoints
- Managed by built-in `add_messages` reducer

**Local Execution Context:**
- System prompts for tool execution
- Tool call requests and detailed responses
- Multi-step conversation within nodes
- Contained within node scope, not persisted
- Prevents tool interaction pollution of global state

**Implementation Pattern:**
```python
# Nodes return clean summaries instead of verbose tool conversations
return {
    "phase": "POSTRUN",
    "messages": [AIMessage(content=f"Analyzed {len(artifacts)} results")],
    "artifacts": artifacts
}
```

This architecture enables scalable long-running sessions without exponential token growth while preserving full debugging capability through enhanced session logging.

### SLURM emission (1) — **required**

8. **`slurm.emit_single(commands, profile, resources, save_path)`** — emits **one** `sbatch` script that executes all requested QE runs **sequentially** (e.g., a loop over `inputs/*.in`) using the user's profile defaults. No job arrays, splitting, or dependency logic in MVP.

> **Total required tools: 7.** (SLURM emitter is mandatory.)

---

## 4) Project Structure (LangGraph + LLM Integration)

```
project-root/
├── pyproject.toml             # Dependencies: langgraph, langchain-google-genai, langchain-openai
├── agent/
│   ├── graph.py               # LangGraph state machine definition
│   ├── nodes.py               # Graph nodes for each phase (plan, prepare, postrun, archive)
│   ├── tools.py               # ULTRA-SIMPLE: @tool decorator on MCP functions (58 lines)
│   ├── formatters.py          # Presentation helpers separated from workflow logic
│   ├── state.py               # LangGraph state schema (AgentState)
│   └── schemas.py             # Pydantic models for structured data
│
├── cli/
│   ├── app.py                 # Stream-based interaction with LangGraph
│   └── context.py             # Context management for conversations
│
├── mcp_tools/                 # Core functions wrapped by @tool decorator
│   ├── __init__.py
│   ├── core.py                # safe_call, fs_workspace
│   ├── qe.py                  # make_input, collect
│   ├── viz.py                 # plot
│   └── slurm.py               # emit_single (mandatory)
│
├── user_tools/
│   └── __init__.py            # User-extensible functions (docstring required)
│
├── profiles/
│   ├── default.yaml           # HPC profile (cluster settings & style defaults)
│   └── llm_config.yaml        # LLM provider settings & API key references
│
```

---

## 5) Data Artifacts (reproducibility)

* **`plan.json`**: material/system, tasks, XC, ecut, k‑grid, smearing, PP mapping/versions, constraints (fixed cell vs relax), workspace paths, random seeds, notes.
* **`run_state.json`**: current phase, produced artifacts, last success, warnings/errors, timestamps. **Note**: LangGraph checkpoints supplement this for detailed state persistence.
* **`manifests/*.json`**: per‑task hashes of input text and PP files; provenance (tool and version).
* **`results.json`**: per‑calculation summaries (energies, forces, stress, convergence flags, timing, error signatures), plus any user‑defined metrics.

Data structures are defined by Python type definitions and validated through code rather than external JSON schemas.

---

## 6) Interactive CLI (LangGraph + Streaming)

The user interacts in plain language through a **LangGraph-powered interface** with **streaming responses**. The agent infers intent, manages state transitions, and confirms before actions with side effects.

**Illustrative dialogue (interrupt-based workflow):**

* **User:** "Scan In₂Se₃ bilayer along a1+a2 in 21 offsets, PBE, reasonable ecut/k‑grid; I'll submit jobs."
  
  **Agent (PLAN):** *[Generates plan and interrupts]*
  ```
  Task: SCF calculation
  Structure: In₂Se₃ bilayer
  ecutwfc: 60 Ry
  k-grid: [12, 12, 1]
  
  Press Enter to approve, or type feedback to refine: use denser k-grid 24x24x1
  ```

* **Agent:** *[Refines plan and interrupts again]*
  ```
  Task: SCF calculation
  Structure: In₂Se₃ bilayer
  ecutwfc: 60 Ry
  k-grid: [24, 24, 1]
  
  Press Enter to approve, or type feedback to refine: [Enter pressed]
  ```

* **Agent (PREPARE):** *[Generates files and interrupts for HPC wait]*
  ```
  Submit job: sbatch /workspace/scripts/run_all.sbatch
  Outputs will be in: /workspace/outputs
  
  Press Enter when jobs are complete... [User submits job and waits]
  ```

* **Agent (POSTRUN):** *[After user returns and presses Enter]*
  "Found 21/21 completed calculations. Minimum at offset [0.33, 0.67], ΔE_min = -2.1 meV."

---

## 7) Single `sbatch` Script — required behavior

**Purpose.** Provide a ready‑to‑submit script that runs all generated QE inputs sequentially on the target cluster, driven by the user’s profile.

**Inputs to `slurm.emit_single`:**

* `commands`: list or auto‑constructed loop over `inputs/*.in` invoking `pw.x`.
* `profile` (from `profiles/default.yaml`): partition/account/QoS, time limit, ntasks, cpus‑per‑task, mem, modules, environment, launcher (`srun`/`mpirun`), QE executable path, scratch/work dirs.
* `resources`: optional overrides (e.g., time or ntasks for this run).
* `save_path`: where to write `scripts/run_all.sbatch`.

**Behavior:**

* Writes a shebang + `#SBATCH` header using `profile` and `resources`.
* Loads modules/exports env vars.
* Executes each input **sequentially** (either explicit `srun pw.x -in file.in > outputs/file.out` lines or a bash loop), ensuring outputs land in `outputs/`.
* Includes minimal error surfacing (non‑zero exit detection → message + continue or stop per profile flag).
* Prints “how to submit” instructions back to the user.

*Note:* No arrays, dependencies, or decomposition in MVP. Those can be added later without changing this emitter.

---

## 8) Error Handling & Robustness (LangGraph Enhanced)

* **LangGraph error handling**: Failed nodes return error updates in the standard format, allowing proper state persistence and recovery.
* **Interrupt-safe error handling**: Errors during interrupt processing are properly captured and don't break the workflow.
* All errors are captured in the `errors` field using the `add_unique` reducer, preventing duplicates while maintaining error history.
* The agent never crashes on parser or plotting errors; it reports which files failed and why, and continues where safe.
* **Automatic checkpointing**: State is preserved with proper reducers; resume from last successful state works correctly even after interrupts.
* **LLM fallback**: If primary LLM fails during plan generation, graceful degradation with informative error messages.
* Idempotent generation and parsing: reruns safely overwrite artifacts.
* **Fail-fast error handling**: LLM failures propagate cleanly without try-catch loops that could cause infinite retries
* **Simplified error management**: Removed custom error classes in favor of standard Python exceptions for cleaner code
* **Message-aware debugging**: Enhanced session logging captures both traditional text and structured output (tool calls) for comprehensive debugging
* **Two-tier message isolation**: Tool execution errors remain in local context, preventing error message accumulation in global conversation state

---

## 9) User‑Defined Tools (evolution path)

* Users place Python files in **`user_tools/`**. Each exports a callable with a docstring containing **Purpose**, **Inputs**, **Outputs**, **Example**.
* On startup or “refresh tools” request, the agent runs **`usertools.discover`** and registers namespaced tools (e.g., `user.stress_diag_sum`).
* The agent can apply them during POSTRUN (e.g., compute a new metric) via **`usertools.apply`**; outputs merge into `results.json` under a dedicated namespace.

