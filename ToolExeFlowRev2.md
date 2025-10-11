# Tool Execution Flow (PREPARE & POSTRUN)

## Flowchart for PREPARE and POSTRUN execute functoin

```mermaid
flowchart LR
  %% --- Nodes & edges ---
  A[/AgentState Input/]:::io --> B{Router: _decide_action}:::cond

  %% --- finalize branch ---
  B --"finalize"--> C["_format_phase_finalization(state)"]:::node
  C --> C2["Return dict:<br/>{ ui_response,<br/>  pending_assistant_msg = AIMessage(ui_response),<br/>  phase_step = None,<br/>  phase_proposed_calls = None }"]:::io

  %% --- propose branch ---
  B --"propose"--> D[_propsoe_tool_evidence]:::tool
  D --> D2{"has proposal?"}:::cond
  D2 -- "Yes" --> D3["Return dict:<br/>{ phase_step = 'await_approval',<br/>  phase_proposed_calls = response.tool_calls,<br/>  pending_assistant_msg = response,<br/>  ui_response = _format_tool_calls_for_display(...) }"]:::io
  D2 -- "No" --> D4["Return dict:<br/>{ phase_step = 'finalize' }"]:::io

  %% --- run branch ---
  B -- "run" --> E["_execute_tools()"]:::tool
  E --> E4{"all_succeeded?"}:::cond
  E4 -- "No" --> E6["Return dict:<br/>{ phase_step = 'await_approval',<br/>  phase_proposed_calls = None,<br/>  pending_assistant_msg = final_response,<br/>  ui_response = Tool execution failed and no automatic fix available...,<br/>  artifacts,<br/>  local_messages }"]:::io
  E4 -- "Yes" --> D


  %% --- Styling (optional) ---
  classDef io fill:#FFE8C6,stroke:#E07B00,stroke-width:1.5px,color:#1A1200;
  classDef cond fill:#FFD8E1,stroke:#E2546F,stroke-width:1.5px,color:#2B0B12;
  classDef node fill:#D9ECFF,stroke:#4A90E2,stroke-width:1.5px,color:#051427;
  classDef tool fill:#E6F7F0,stroke:#1E8E5A,stroke-width:1.5px,color:#05261A;
  classDef data fill:#F1F0FF,stroke:#6F63FF,stroke-width:1.5px,color:#100D33;
```

## Router: _decide_action

```mermaid
flowchart LR
  %% --- Nodes & edges ---
  A[_decide_action ]:::node --> B{phase_step == 'finalize'}:::cond
  B --"Yes"--> C[return finalize]:::io
  B --"No"--> D{has_user_feedback}:::cond
  D --"Yes"--> E[return propose]:::io
  D --"No"--> F{has proposal}:::cond
  F --"Yes"--> G[return run]:::io
  F --"No"--> G2[return finalize]:::io

  %% --- Styling (optional) ---
  classDef io fill:#FFE8C6,stroke:#E07B00,stroke-width:1.5px,color:#1A1200;
  classDef cond fill:#FFD8E1,stroke:#E2546F,stroke-width:1.5px,color:#2B0B12;
  classDef node fill:#D9ECFF,stroke:#4A90E2,stroke-width:1.5px,color:#051427;
  classDef tool fill:#E6F7F0,stroke:#1E8E5A,stroke-width:1.5px,color:#05261A;
  classDef data fill:#F1F0FF,stroke:#6F63FF,stroke-width:1.5px,color:#100D33;
```

---

## Routine: _propose_tool_evidence

**Goal:** Keep planning minimal and token‑light. Provide only (a) Global, local, pending_local history, (b) allowed tools + short descriptions, and (c) evidence keys with summaries. Let the LLM pick tools; do **not** execute.

### (a) Purpose & Role

Select **which tools** to run next and cite **which evidence keys** should be used later to fill parameters. No ranking math, no parameter inference, no raw evidence expansion.

### (b) Outcome & Output

* If tools are needed: return an **AIMessage** whose `tool_calls` is a **list of proposals** of the form:

  ```json
  { "tool_name": "<name>", "evidence_keys": ["<key1>", "<key2>"], "reasons": "why we call this tools" }
  ```

  Orchestrator sets:

  * `phase_step = 'await_approval'`
  * `phase_proposed_calls = response.tool_calls`
  * `pending_assistant_msg = response`
  * `ui_response = _format_tool_calls_for_display(...)`
* If nothing is needed: `{ phase_step = 'finalize' }`.

### (c) Process (simplified)

```pseudo
function _propose_tool_evidence(state):
  history_messsage ← different state messages
  allowed_tools ← [(name, short_desc) ...]
  evidence_index ← [(key, summary) ...]   // no raw content here

  prompt ← build_prompt(history_message, allowed_tools, evidence_index)
  proposals ← LLM.invoke(prompt)           // returns list of {tool_name, evidence_keys}

  if proposals is empty:
    return { phase_step: 'finalize' }

  response ← AIMessage(content=preview(proposals), tool_calls=proposals)
  return {
    phase_step: 'await_approval',
    phase_proposed_calls: proposals,
    pending_assistant_msg: response,
    ui_response: _format_tool_calls_for_display(proposals)
  }
```

### (d) LLM usage & context

* **Yes**, this routine calls the LLM once with minimal context:

  1. **Historical messages** global + local + pending_local (if any)
  2. **Allowed tools** (name + short description)
  3. **Evidence index** (key + summary only)
* Do **not** include tool schemas or raw evidence here.

**Design: prebuild once, reuse everywhere**

In principles, the Allowed tools and description can be pre-built, since this message will not change for each node. So, find a place to create and save these once and use it for all.

**How tools expose short descriptions**

* Each tool adds a **non-executing flag param** (e.g., `__describe__: bool = False`).
* When `__describe__` is `True`, the tool returns metadata instead of executing.

```pseudo
# Tool template
def fetch_doc(query, __describe__=False):
  if __describe__:
    return { name: "fetch_doc", short_desc: "Retrieve documents by query string." }
  ...  # normal execution
```

**Build & cache the message**

```pseudo
def build_allowed_tools_msg(registry):
  meta = [tool(__describe__=True) for tool in registry]   # no execution
  msg  = join("\n", [f"- {m.name} — {m.short_desc}" for m in meta])
  ver  = sha1(msg)
  return {meta, msg, ver}

# App bootstrap (or first planner run)
if ctx.static.get("allowed_tools_ver") != expected_hash:
  {meta, msg, ver} = build_allowed_tools_msg(tool_registry)
  ctx.static.allowed_tools_meta = meta
  ctx.static.allowed_tools_msg  = msg
  ctx.static.allowed_tools_ver  = ver

def get_allowed_tools_message(ctx): 
  return ctx.static.allowed_tools_msg
```

**Use in planner**

```pseudo
def _propose_tool_evidence(state, ctx):
  allowed_tools_section = get_allowed_tools_message(ctx)  # constant, token‑cheap
  prompt = render_planner_prompt(history_compact(state), allowed_tools_section, evidence_index(state))
  return LLM.invoke(prompt)
```

**Notes**

* Keep `__describe__` **out of** the LLM’s prompts/examples so it never sets it accidentally.
* If you prefer strict separation, expose a tiny companion `fetch_doc_meta()` instead; the caching pattern above remains identical.
* The cached **message** (string) is what goes into prompts; the cached **meta** list can support UIs or audits.


#### Example prompt (compact)

```
System: You are the planner. Propose zero or more tool calls to make progress.
Do not execute tools. Do not invent tools. Output JSON only.

Developer:
Allowed tools:
- {{t1_name}} — {{t1_desc}}
- {{t2_name}} — {{t2_desc}}
...

Evidence store (key → summary):
- {{k1}} → {{summary1}}
- {{k2}} → {{summary2}}
...

Recent conversation (compressed):
{{history_compact}}

User request (current):
{{latest_user_ask}}

Assistant: Return a JSON array like:
[
  {"tool_name": "<one of the allowed tools>", "evidence_keys": ["<key>", "..."]},
  ...
]
```

---

## Routine: _execute_tools

### Updated flowchart (adds a consistency check before execution)

```mermaid
flowchart TD
  R0[/proposal = state.pending_assistant_msg/]:::io --> R1["extract current_batch from proposal"]:::node --> R3{"for i in 1..MAX_ITERATIONS (default 5)"}:::cond

  R3 -- iterate --> P2["_dynamical_binding_tools(current_batch)"]:::node --> P3["_build_conversation_with_context(current_batch) -> conversation_starter"]:::node --> P4["_invoke_tool_llm(conversation_starter + messages_to_add)"]:::tool

  %% NEW: verify coverage of selected tools before executing
  P4 --> Q1{"covers ALL selected tools?<br/>(no extras, no omissions)"}:::cond
  Q1 -- "No & retries < MAX_TOOL_PROMPT_RETRIES (default 2)" --> P4b["append inconsistency feedback<br/>and re-call _invoke_tool_llm(...)"]:::node --> P4
  Q1 -- "No & retries exhausted" --> R15[raise error: we should not arrive here]:::io
  Q1 -- "Yes" --> R4["ToolNode.invoke({ messages: [current_batch] })"]:::tool

  R4 --> R5["Append tool_messages to messages_to_add"]:::node
  R5 --> R6["Evaluate tool message(s):<br/>if _is_result_ok -> extract artifacts<br/>else -> mark failure"]:::node
  R6 --> R7{"Any failures?"}:::cond

  R7 -- "No" --> R9["Return: True, artifacts_to_add, peek_response, messages_to_add"]:::io
  R7 -- "Yes" --> P5["update current_batch: remove successful tool"]:::node --> R3

  R3 -- exhausted --> R14["Return: False,<br/>artifacts_to_add,<br/>last_message = 'Could not obtain all tool calls',<br/>messages_to_add"]:::io

  classDef io fill:#FFE8C6,stroke:#E07B00,stroke-width:1.5px,color:#1A1200;
  classDef cond fill:#FFD8E1,stroke:#E2546F,stroke-width:1.5px,color:#2B0B12;
  classDef node fill:#D9ECFF,stroke:#4A90E2,stroke-width:1.5px,color:#051427;
  classDef tool fill:#E6F7F0,stroke:#1E8E5A,color:#05261A,stroke-width:1.5px;
```

---

## Routine: _dynamical_binding_tools

### (a) Purpose & Role

Bind only the **pre‑selected** tools in `current_batch` to the base model, so the next step can ask the model to emit **arguments + tool calls** for exactly those tools.

### (b) Outcome & Output

Returns:

* `llm_with_tools` ← `base_llm.bind_tools(selected_tools)`
* `tool_name_map` ← `{ name → tool_instance }`

*(Schemas are implicitly available to the model via binding; no need to add them to prompts later.)*

### (c) Process

```pseudo
function _dynamical_binding_tools(current_batch):
  selected ← [registry[name] for name in names(current_batch)]
  llm_with_tools ← base_llm.bind_tools(selected)
  return { llm_with_tools: llm_with_tools, tool_name_map: index_by_name(selected) }
```

### (d) LLM usage & context

* **No LLM calls** here. It only prepares bindings.

---

## Routine: _invoke_tool_llm

**We use the simplest approach:** a **normal `llm_with_tools.invoke(...)`** with a strong, compact prompt that instructs the model to **call every tool in `current_batch` exactly once** and nothing else. We then **validate coverage** and, if inconsistent, **immediately re‑invoke** with a short inconsistency message. No schemas are duplicated in the prompt (the binding already supplies them).

### (a) Purpose & Role

Infer **input parameters** and produce **tool calls** for **all tools** in `current_batch`. Do not decide which tools; do not execute.

### (b) Outcome & Output

* Returns an **AIMessage** whose `tool_calls` includes **each selected tool once**, with fully populated arguments.
* If the first attempt is inconsistent (missing/extra tools), the function retries up to `MAX_TOOL_PROMPT_RETRIES` using compact feedback.

### (c) Process

```pseudo
function _invoke_tool_llm(conversation, current_batch, llm_with_tools):
  attempt ← 0
  required ← set(names(current_batch))

  loop:
    msg ← llm_with_tools.invoke(conversation + prompt_that_requires_all(required))
    called ← set(extract_tool_names(msg.tool_calls))

    if called == required:
      return msg

    attempt ← attempt + 1
    if attempt >= MAX_TOOL_PROMPT_RETRIES:
      return msg  // let the outer graph handle as failure

    // Minimal, non-overlapping feedback; no schemas, no signatures.
    feedback ← "Missing tool calls: " + (required - called) +
               (called - required ? ". Extra/not allowed: " + (called - required) : "")
    conversation ← conversation + [AIMessage(content=feedback)]
    // loop to try again
```

### (d) LLM usage & context

* **Yes**, it calls the LLM (once per attempt).
* **Context provided**:

  * The **bound tools** (from `_dynamical_binding_tools`) — this implicitly supplies input/output schemas to the model.
  * A **short instruction** listing the **tool names to call** (not their schemas).
  * The **raw evidence** for the selected `evidence_keys` (so the model can fill parameters).
  * The **compressed recent conversation** needed to resolve values.
  * On retries, a **one‑line inconsistency note** (missing/extra tools).
* **Context explicitly not included**: any duplicate definitions of tool schemas or signatures.

#### Example prompt (single attempt; compact)

```
System:
You will call tools that are already bound to you. Do not choose additional tools.
Emit tool calls only (no plain text). Call EACH of the following tools exactly once:
{{tool_name_1}}, {{tool_name_2}}, ...  // names only; schemas come from binding.

Developer:
Use only the evidence below to fill arguments. If a value is absent, choose a safe default or infer from context:
{{key_a}} → {{raw_evidence_snippet_a}}
{{key_b}} → {{raw_evidence_snippet_b}}
...

Also consider the recent conversation (trimmed):
{{history_compact}}

Assistant:
Produce tool calls now for ALL listed tools. No commentary.
```

#### Example feedback on retry (added as the next assistant/system message before re‑invocation)

```
Assistant:
Missing tool calls: {{missing_names}}.
{{#if extras}}Extra/not allowed tool calls detected: {{extra_names}}.{{/if}}
Call ALL required tools exactly once. No commentary.
```

---

## Summary of responsibilities

* **_propose_tool_evidence**: minimal planner → picks tools + evidence **keys** using only (history, allowed tools, evidence summaries).
* **_dynamical_binding_tools**: infra step → binds the selected tools to the model (schemas flow in implicitly).
* **_invoke_tool_llm**: parameterizer → uses `llm_with_tools.invoke` to emit **all** required tool calls; validates coverage and retries briefly if inconsistent.

---
