# cz_agent

> A LangGraph-powered conversational agent for first-principles computational studies with Quantum ESPRESSO, VASP, and LAMMPS

---

## Quick Start

Install via pip:

```bash
pip install cz-agent
```

Set up environment variables:

```bash
export AGENT_WORKSPACE="/path/to/your/workspace"
export GOOGLE_API_KEY="your-gemini-api-key"  # or OPENAI_API_KEY for OpenAI
```

Run the agent:

```bash
cz-agent --workspace ./workspace
```

Example interaction:

```
> I want to carry out a scf calculation for MoS2 monolayer with QE (use the structure file './MoS2.cif', use PPs in ./)
```

The agent will generate a computational plan, propose tools to create input files and job scripts, and guide you through the workflow with interactive approvals at each step.

---

## Configuration

Required and optional environment variables:

- **`AGENT_WORKSPACE`**: Root directory for all file operations; the agent writes input files, scripts, and artifacts here
- **`GOOGLE_API_KEY`**: API key for Google Gemini models (required if using Gemini as LLM provider)
- **`OPENAI_API_KEY`**: API key for OpenAI models (required if using OpenAI as LLM provider)
- **`MATERIALS_PROJECT_API_KEY`**: API key for downloading crystal structures from Materials Project database (optional)

**Configuration Resolution Priority** (highest to lowest):
1. Explicit directory via `--config-dir` CLI flag
2. Workspace directory: `{workspace}/profiles/`
3. Environment variable: `CZ_AGENT_CONFIG_DIR/profiles/`
4. Package root: `{project_root}/profiles/`

Workspace-level configurations override project-level defaults, allowing per-project customization.

> [!IMPORTANT]
> Configuration files in `profiles/` define LLM settings and HPC parameters. All fields in these YAML files are required and cannot be omitted. Missing fields will cause configuration resolution errors.

---

## Usage

### Command-Line Interface

Available options when starting the agent:

- **`--workspace` / `-w`**: Specify workspace directory (default: `./workspace`)
- **`--session-id` / `-s`**: Session ID for resuming from a checkpoint (default: auto-generated timestamp)
- **`--db-path` / `-d`**: Path to SQLite state database (default: `./agent_state.db`, or use `in_memory` for testing)
- **`--config-dir` / `-c`**: Directory containing configuration profiles (default: `./profiles`)

Example:

```bash
cz-agent --workspace ./my_calc --session-id session_2025_01_15
```

**Interrupting and Resuming:**

If you interrupt the agent (Ctrl+C) or quit mid-workflow, the session state is automatically saved to the database. To resume from where you left off, use the same `--session-id` and `--db-path`:

```bash
cz-agent --workspace ./my_calc --session-id session_2025_01_15 --db-path ./my_calc/agent_state.db
```

The agent will restore the conversation history, phase state, and pending actions from the checkpoint.

### Interactive Workflow

During execution, the agent pauses at critical decision points for your input. You can respond with:

- **`proceed`** (or press Enter): Approve the proposed action and continue
- **`refine`** (type your feedback): Request changes or provide additional instructions
- **`q`**: Quit the workflow and exit

The agent uses these responses to navigate between planning, tool execution, and phase transitions.

### Session Management

The agent automatically saves state to a SQLite checkpoint database, allowing you to resume interrupted sessions. Use the same `--session-id` to continue from where you left off. The database captures conversation history, phase transitions, and pending actions.

> [!IMPORTANT]
> The agent relies on the `AGENT_WORKSPACE` environment variable to locate files. Running on multiple workspace may cause conflicts. Use separate workspace directories for concurrent sessions.

---

## Workflow and Architecture

This agent operates through a **two-phase LangGraph state machine** with intelligent routing and human-in-the-loop interrupts at critical decision points.

### Plan Phase

The **PlanNode** implements an Agentic RAG (Retrieval-Augmented Generation) system that transforms user requests into structured computational plans. The routing system evaluates user input and decides among three paths:

1. **generate_plan** - Direct plan generation when user input is clear and sufficient
2. **ask_user** - Ask targeted questions when input is ambiguous or incomplete
3. **ask_references** - Retrieve domain knowledge from reference materials (RAG pipeline)

**Critical Design**: The router is always the central decision point. After clarification or RAG retrieval, the system routes again rather than proceeding directly to plan generation, enabling iterative refinement and graceful fallback.

```mermaid
flowchart LR
  %% --- Nodes & edges ---
  A[/User Input/]:::io --"LLM Call"--> B{Router: generate_plan/ask_user/ask_references}:::cond
  B --"generate_plan"--> B2(Tool: Generate Plan):::tool --"LLM call"--> C[\Plan\]:::io
  B --"ask_user"--> D[\Ask user to clarify the question\]:::io
  B --"ask_references"--> E(Tool: RAG retrieval):::tool
  E --"LLM Call"--> F{Evidence Gate}:::cond
  F --"Failure"--> G[\No enough references, ask the user to specify\]:::io
  F --"Success"--> H[\Got references, show it to the user\]:::io

  %% --- Styling (optional) ---
  classDef io fill:#FFE8C6,stroke:#E07B00,stroke-width:1.5px,color:#1A1200;
  classDef cond fill:#FFD8E1,stroke:#E2546F,stroke-width:1.5px,color:#2B0B12;
  classDef node fill:#D9ECFF,stroke:#4A90E2,stroke-width:1.5px,color:#051427;
  classDef tool fill:#E6F7F0,stroke:#1E8E5A,stroke-width:1.5px,color:#05261A;
  classDef data fill:#F1F0FF,stroke:#6F63FF,stroke-width:1.5px,color:#100D33;
```

### Prepare Phase

The **PrepareNode** executes a two-stage tool execution flow that minimizes token usage while maintaining reliability. Users can approve proposed tools by proceeding, or refine them by entering specific feedback.

```mermaid
flowchart LR
  %% --- Nodes & edges ---
  A[/Input/]:::io --> B{has proposed tool?}:::cond

  %% --- propose branch ---
  B --"No"--> D[Tool/Evidence selection by LLM]:::tool
  D --> D2{'Finish' selected?}:::cond
  D2 -- "Yes" --> D3["Return with phase transition"]:::io
  D2 -- "No" --> D5["Return with selected tool: wait for approval"]:::io

  %% --- run branch ---
  B -- "Yes" --> E["Execute the tool"]:::tool
  E --> E4{"all_succeeded?"}:::cond
  E4 -- "No"--> E5[Failure analysis by LLM]:::node --> E6["Return without tools"]:::io
  E4 -- "Yes" --> D


  %% --- Styling (optional) ---
  classDef io fill:#FFE8C6,stroke:#E07B00,stroke-width:1.5px,color:#1A1200;
  classDef cond fill:#FFD8E1,stroke:#E2546F,stroke-width:1.5px,color:#2B0B12;
  classDef node fill:#D9ECFF,stroke:#4A90E2,stroke-width:1.5px,color:#051427;
  classDef tool fill:#E6F7F0,stroke:#1E8E5A,stroke-width:1.5px,color:#05261A;
  classDef data fill:#F1F0FF,stroke:#6F63FF,stroke-width:1.5px,color:#100D33;
```

---

## Project Structure

### Workspace Organization

When you run the agent, it creates a workspace directory containing your calculation files. The agent organizes input files (like `pw.in` for Quantum ESPRESSO or `INCAR` for VASP), job scripts (`job.sbatch`), structure files (`.cif`), and a session log. You can review all generated files in this directory before submitting jobs.

### Database Files (`agent.db`)

The agent stores its state in an SQLite database file (default: `agent_state.db`). This database enables you to resume sessions after interruptions or failures. You can also use in-memory mode for testing by passing `--db-path in_memory`.

### RAG Store (`.store/` directory)

The agent caches documentation embeddings in a `.store/` directory within your workspace for faster retrieval. Building this index from scratch requires many API calls, so we recommend copying pre-built indices from the `.ref/` directory when running tests or starting new projects. This avoids hitting rate limits on free-tier embedding APIs.

> [!NOTE]
> **Using Pre-built Indices**: To avoid slow index rebuilding and API rate limits, copy pre-built vector stores to your workspace before running the agent:
>
> ```bash
> # For Quantum ESPRESSO calculations:
> cp -r .ref/QEPWinput/.store ~/my_workspace/.store
>
> # For VASP calculations:
> cp -r .ref/vaspwiki/.store ~/my_workspace/.store
> ```
>
> Available indices: `.ref/QEPWinput/` (QE), `.ref/vaspwiki/` (VASP general), `.ref/vaspwiki_U/` (VASP+U), `.ref/vaspwiki_sg/` (VASP space groups).

---

## MCP Tools Reference

The agent can perform the following operations:

- **Create task directories**: Organize files into task-specific subdirectories
- **Read and write files**: Access input files, structure files, and configuration
- **Search for pseudopotentials**: Scan directories and map elements to pseudopotential files
- **Download structures**: Query Materials Project database and retrieve crystal structures in CIF format
- **Execute Python code**: Generate and manipulate atomic structures using pymatgen, numpy, and scipy
- **Generate input files**: Create software-specific input files (QE, VASP, LAMMPS) from templates and computed parameters
- **Create job scripts**: Generate SLURM batch scripts with specified resources and module loading

---

## Testing

Example test cases are available in the `tests_fin/` directory, demonstrating various calculation workflows (SCF, relaxation, molecular dynamics). See `TestRes.md` for detailed examples showing expected inputs, generated files, and agent outputs for QE and VASP calculations.

---

## License and Citation

License information (to be determined) and how to cite this work in publications.
