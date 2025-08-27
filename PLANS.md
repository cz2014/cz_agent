# Schedule for cz_agent project — A Single‑Agent First-Principles Student Agent (CLI, MCP Tools)


---

## 1) Purpose & Scope

**Goal.** Deliver a **single‑agent, chat‑style CLI** that helps a user run first‑principles studies with **Quantum ESPRESSO (QE)** by: (i) organizing the request and proposing a plan for approval, (ii) generating consistent input files and a **single `sbatch` script**, (iii) pausing while the user submits/runs on HPC, and (iv) resuming later to parse, analyze, and visualize results. The system must be reproducible and extensible by user‑authored tools.

**Current scope (MVP).**

* **Single agent** only.
* **QE‑focused** (inputs + consolidated parser). XML deep parsing is deferred but anticipated.
* **Interactive, natural‑language CLI** (no command memorization).
* **Manual job submission** by the user; **one `sbatch` script is emitted by the agent** (required).
* **Minimal MCP toolset** (small, robust surface).
* **User‑extensible functions** (docstring‑described, auto‑discoverable).
* **Consistent visualization style.**

**Deferred.** Multi‑agent routing; SLURM job decomposition/arrays/dependencies; remote submission/monitoring; additional engines; documentation/tests/examples.

---

## 2) Lifecycle & State Model (simplified and re‑entrant)

The lifecycle is reduced to **four phases**, with **non‑linear transitions** allowed so the user can move back to planning or preparation after any amount of parsing/analysis/visualization. **Approval is handled inside the PLAN phase**.

### Phases

1. **PLAN** — intake, assumptions, plan proposal, **approval gate**; writes `plan.json`.
2. **PREPARE** — generate QE inputs and **emit a single `sbatch` script**; writes artifacts manifest.
3. **POSTRUN** — on user’s return: parse outputs, analyze, and visualize; can be re‑entered as more results appear.
4. **ARCHIVE** — optional tidy/bundle to close out a study and clean checkpoints.

### Allowed transitions 

* **PLAN → PREPARE** (after approval)
* **PLAN → POSTRUN** (if user already has results to parse)
* **PLAN → ARCHIVE** (abort/close)
* **PREPARE → POSTRUN** (user runs jobs and returns)
* **PREPARE → PLAN** (user changes objectives or parameters)
* **PREPARE → ARCHIVE** (close without running)
* **POSTRUN → PLAN** (user decides on new calculations based on partial results)
* **POSTRUN → PREPARE** (generate more inputs/scripts informed by analysis)
* **POSTRUN → ARCHIVE** (finalize and clean)
* **ARCHIVE → PLAN** (start a new campaign)

**Pause/Resume.** The agent can be closed and reopened any number of times. On resume it reads `run_state.json` and continues in the current phase or jumps per user instruction (e.g., “go back to planning”).

---

## 3) Minimal MCP Tooling (QE‑focused, required functions)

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

### SLURM emission (1) — **required**

8. **`slurm.emit_single(commands, profile, resources, save_path)`** — emits **one** `sbatch` script that executes all requested QE runs **sequentially** (e.g., a loop over `inputs/*.in`) using the user’s profile defaults. No job arrays, splitting, or dependency logic in MVP.

> **Total required tools: 8.** (The SLURM emitter is now mandatory.)

---

## 4) Project Structure (trimmed to essentials)


```
project-root/
├── pyproject.toml
├── agent/
│   ├── orchestrator.py        # single agent implementing the 4-phase lifecycle
│   ├── state.py               # lightweight phase model + checkpoint I/O
│   ├── memory.py              # workspace/profile/session helpers
│   ├── tool_registry.py       # built-in + user-tools discovery/dispatch
│   └── errors.py              # typed errors to standardize surfacing
│
├── cli/
│   └── app.py                 # natural-language interactive loop
│
├── mcp_tools/
│   ├── __init__.py
│   ├── core.py                # safe_call, fs_workspace
│   ├── qe.py                  # make_input, collect
│   ├── viz.py                 # plot
│   └── slurm.py               # emit_single (mandatory)
│
├── user_tools/
│   └── __init__.py            # users drop *.py tools here (docstring required)
│
├── profiles/
│   └── default.yaml           # HPC profile (cluster settings & style defaults)
│
└── schemas/
    ├── plan.schema.json       # structure of plan.json (approved spec)
    ├── results.schema.json    # structure of consolidated parser outputs
    └── envelope.schema.json   # ResultEnvelope contract for all tools
```

---

## 5) Data Artifacts & Schemas (reproducibility)

* **`plan.json`** (validated by `plan.schema.json`):
  material/system, tasks, XC, ecut, k‑grid, smearing, PP mapping/versions, constraints (fixed cell vs relax), workspace paths, random seeds, notes.
* **`run_state.json`**: current phase, produced artifacts, last success, warnings/errors, timestamps.
* **`manifests/*.json`**: per‑task hashes of input text and PP files; provenance (tool and version).
* **`results.json`** (validated by `results.schema.json`): per‑calculation summaries (energies, forces, stress, convergence flags, timing, error signatures), plus any user‑defined metrics.
* **`envelope.schema.json`**: shared input/output contract for MCP tools.

Schemas preserve stability across sessions and upgrades with minimal overhead.

---

## 6) Interactive CLI (natural language)

The user interacts in plain language; the agent infers intent and confirms before actions with side effects.

**Illustrative dialogue (non‑binding):**

* **User:** “Scan In₂Se₃ bilayer along a1+a2 in 21 offsets, PBE, reasonable ecut/k‑grid; I’ll submit jobs.”
  **Agent (PLAN):** Summarizes plan with defaults (PPs, ecut/k‑grid estimates). “Approve or edit?”
* **User:** “Set k‑grid to 9×9×1 and approve.”
  **Agent (PREPARE):** Generates QE inputs and **emits one `sbatch`** that loops through them. Provides paths.
* *(User runs jobs and returns later.)*
  **User:** “Parse finished outputs and plot energy vs shift.”
  **Agent (POSTRUN):** Consolidates results (`qe.collect`), saves `results.json`, produces figure(s), summarizes minima and ΔE.
* **User:** “Add a few more offsets around the minimum, then regenerate inputs.”
  **Agent:** **Transitions POSTRUN → PLAN → PREPARE** (non‑linear), updates plan and regenerates.
* **User:** “Archive.”
  **Agent (ARCHIVE):** Bundles plan, manifests, results, and figures; prunes transient checkpoints.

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

## 8) Error Handling & Robustness

* All MCP calls use **`core.safe_call`**; any exception becomes a structured error in the **ResultEnvelope**.
* The agent never crashes on parser or plotting errors; it reports which files failed and why, and continues where safe.
* Idempotent generation and parsing: reruns safely overwrite artifacts.
* Clear, actionable messages in the chat loop.

---

## 9) User‑Defined Tools (evolution path)

* Users place Python files in **`user_tools/`**. Each exports a callable with a docstring containing **Purpose**, **Inputs**, **Outputs**, **Example**.
* On startup or “refresh tools” request, the agent runs **`usertools.discover`** and registers namespaced tools (e.g., `user.stress_diag_sum`).
* The agent can apply them during POSTRUN (e.g., compute a new metric) via **`usertools.apply`**; outputs merge into `results.json` under a dedicated namespace.

