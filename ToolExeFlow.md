
# BaseNode.execute() — Mermaid Diagrams (Parse‑safe)

This version fixes Mermaid parse errors by:
- **Quoting node labels** that include brackets `{}`, `[]`, parentheses `()`, colons `:`, or commas.
- Using HTML line breaks **`<br/>`** instead of literal `\n` inside labels.
- Avoiding ambiguous shapes and nested bracket shorthand.
- Removing embedded double quotes inside unquoted labels.

Copy–paste the code blocks below directly into your Mermaid renderer.

---

## 1) Top‑level control flow of `execute(state)`

```mermaid
flowchart LR
  A[/AgentState input/]:::io --> A1["Extract messages<br/>- global_msgs = state.global_messages<br/>- local_msgs = state.local_messages"]:::node
  A1 --> B{"_decide_action"}:::cond

  %% --- finalize branch ---
  B -- "finalize" --> C["_format_phase_finalization(state)"]:::node
  C --> C2["Return dict:<br/>{ ui_response,<br/>  pending_assistant_msg = AIMessage(ui_response),<br/>  phase_step = None,<br/>  phase_proposed_calls = None }"]:::io

  %% --- propose branch ---
  B -- "propose" --> D["_propose_tools(state, global_msgs, local_msgs)"]:::tool
  D --> D2{"LLM response has tool_calls?"}:::cond
  D2 -- "Yes" --> D3["Return dict:<br/>{ phase_step = 'await_approval',<br/>  phase_proposed_calls = response.tool_calls,<br/>  pending_assistant_msg = response,<br/>  ui_response = _format_tool_calls_for_display(...) }"]:::io
  D2 -- "No" --> D4["Return dict:<br/>{ phase_step = 'finalize' }"]:::io

  %% --- run branch ---
  B -- "run" --> E["_execute_tools(state, global_msgs, local_msgs)"]:::tool
  E --> E2{"final_response has tool_calls?"}:::cond
  E2 -- "Yes" --> E3["Return dict:<br/>{ phase_step = 'await_approval',<br/>  phase_proposed_calls = final_response.tool_calls,<br/>  pending_assistant_msg = final_response,<br/>  ui_response = _format_tool_calls_for_display(...),<br/>  artifacts,<br/>  local_messages }"]:::io
  E2 -- "No" --> E4{"all_succeeded?"}:::cond
  E4 -- "Yes" --> E5["Return dict:<br/>{ phase_step = 'finalize',<br/>  ui_response = final_response.content,<br/>  artifacts,<br/>  local_messages }"]:::io
  E4 -- "No" --> E6["Return dict:<br/>{ phase_step = 'await_approval',<br/>  phase_proposed_calls = None,<br/>  pending_assistant_msg = final_response,<br/>  ui_response = Tool execution failed and no automatic fix available...,<br/>  artifacts,<br/>  local_messages }"]:::io

  %% --- Styling ---
  classDef io fill:#FFE8C6,stroke:#E07B00,stroke-width:1.5px,color:#1A1200;
  classDef cond fill:#FFD8E1,stroke:#E2546F,stroke-width:1.5px,color:#2B0B12;
  classDef node fill:#D9ECFF,stroke:#4A90E2,stroke-width:1.5px,color:#051427;
  classDef tool fill:#E6F7F0,stroke:#1E8E5A,stroke-width:1.5px,color:#05261A;
```

---

## 2) `_decide_action` exact precedence

```mermaid
flowchart LR
  S["decide_action(state, local_msgs)"]:::node --> C1{"phase_step == 'finalize'?"}:::cond
  C1 -- Yes --> O1["return finalize"]:::io
  C1 -- No --> C2{"phase_step == 'await_approval'?"}:::cond
  C2 -- Yes --> O2["return propose"]:::io
  C2 -- No --> C3{"phase_proposed_calls && pending_assistant_msg && !phase_step?"}:::cond
  C3 -- Yes --> O3["return run"]:::io
  C3 -- No --> C4{"last local_msg is HumanMessage?"}:::cond
  C4 -- Yes --> O4["return propose"]:::io
  C4 -- No --> C5{"pending_assistant_msg is None?"}:::cond
  C5 -- Yes --> O5["return propose"]:::io
  C5 -- No --> O6["return finalize"]:::io

  classDef io fill:#FFE8C6,stroke:#E07B00,stroke-width:1.5px,color:#1A1200;
  classDef cond fill:#FFD8E1,stroke:#E2546F,stroke-width:1.5px,color:#2B0B12;
  classDef node fill:#D9ECFF,stroke:#4A90E2,stroke-width:1.5px,color:#051427;
```

---

## 3) Propose path internals: `_propose_tools`

```mermaid
flowchart LR
  P0[/state, global_msgs, local_msgs/]:::io --> P1["_build_conversation_with_context(...)"]:::node
  P1 --> P2["llm_with_tools.invoke(conversation)"]:::tool
  P2 --> P3{"_has_calls(response)?"}:::cond
  P3 -- Yes --> P4["ui_response = _format_tool_calls_for_display(response.tool_calls, state.artifacts, response.content)"]:::node --> P5["Return dict:<br/>phase_step = 'await_approval',<br/>phase_proposed_calls = response.tool_calls,<br/>pending_assistant_msg = response,<br/>ui_response"]:::io
  P3 -- No --> P6["Return dict:<br/>phase_step = 'finalize'"]:::io

  classDef io fill:#FFE8C6,stroke:#E07B00,stroke-width:1.5px,color:#1A1200;
  classDef cond fill:#FFD8E1,stroke:#E2546F,stroke-width:1.5px,color:#2B0B12;
  classDef node fill:#D9ECFF,stroke:#4A90E2,stroke-width:1.5px,color:#051427;
  classDef tool fill:#E6F7F0,stroke:#1E8E5A,color:#05261A,stroke-width:1.5px;
```

---

## 4) Run path internals: `_execute_tools` + `_execute_tools_with_retry`

### 4A. Retry loop

```mermaid
flowchart TD
  R0[/seeded_response = state.pending_assistant_msg/]:::io --> R1["_has_calls(seeded_response) -> assert"]:::node --> R2["_build_conversation_with_context(...) -> conversation_starter"]:::node
  R2 --> R3{"for i in 1..MAX_ITERATIONS (default 5)"}:::cond

  R3 -- iterate --> R4["ToolNode.invoke({ messages: [current_batch] })"]:::tool --> R5["Append tool_messages to messages_to_add"]:::node
  R5 --> R6["Evaluate tool message(s):<br/>if _is_result_ok -> extract artifacts<br/>else -> mark failure"]:::node
  R6 --> R7{"Any failures?"}:::cond

  R7 -- No --> R8["peek_response = _invoke_tool_llm(conversation_starter + messages_to_add)"]:::tool --> R9["Return: True, artifacts_to_add, peek_response, messages_to_add"]:::io

  R7 -- Yes --> R10["fix_response = _invoke_tool_llm(conversation_starter + messages_to_add)"]:::tool --> R11{"_has_calls(fix_response)?"}:::cond
  R11 -- Yes --> R12["current_batch = fix_response<br/>messages_to_add.append(fix_response)"]:::node --> R3
  R11 -- No --> R13["Return: False, artifacts_to_add, fix_response, messages_to_add[:-1]"]:::io

  R3 -- exhausted --> R14["Return: False, artifacts_to_add, last_message, messages_to_add[:-1]"]:::io

  classDef io fill:#FFE8C6,stroke:#E07B00,stroke-width:1.5px,color:#1A1200;
  classDef cond fill:#FFD8E1,stroke:#E2546F,stroke-width:1.5px,color:#2B0B12;
  classDef node fill:#D9ECFF,stroke:#4A90E2,stroke-width:1.5px,color:#051427;
  classDef tool fill:#E6F7F0,stroke:#1E8E5A,color:#05261A,stroke-width:1.5px;
```

### 4B. Post‑retry decision inside `_execute_tools`

```mermaid
flowchart LR
  X0[/all_succeeded, artifacts_to_add,<br/>final_response, messages_to_add/]:::io --> X1{"_has_calls(final_response)?"}:::cond

  X1 -- Yes --> X2["ui_response = _format_tool_calls_for_display(...).<br/>If previous batch failed, prefix: 'Previous tools failed. Proposed fixes:'"]:::node --> X3["Return dict:<br/>phase_step = 'await_approval',<br/>phase_proposed_calls = final_response.tool_calls,<br/>pending_assistant_msg = final_response,<br/>ui_response,<br/>artifacts = artifacts_to_add,<br/>local_messages = messages_to_add"]:::io

  X1 -- No --> X4{"all_succeeded?"}:::cond
  X4 -- Yes --> X5["Return dict:<br/>phase_step = 'finalize',<br/>ui_response = final_response.content,<br/>artifacts = artifacts_to_add,<br/>local_messages = messages_to_add"]:::io
  X4 -- No --> X6["Return dict:<br/>phase_step = 'await_approval',<br/>phase_proposed_calls = None,<br/>pending_assistant_msg = final_response,<br/>ui_response = Tool execution failed and no automatic fix available...,<br/>artifacts = artifacts_to_add,<br/>local_messages = messages_to_add"]:::io

  classDef io fill:#FFE8C6,stroke:#E07B00,stroke-width:1.5px,color:#1A1200;
  classDef cond fill:#FFD8E1,stroke:#E2546F,stroke-width:1.5px,color:#2B0B12;
  classDef node fill:#D9ECFF,stroke:#4A90E2,stroke-width:1.5px,color:#051427;
```

---

## Tips for Mermaid compatibility

- Quote labels that contain `[]`, `{}`, `()`, `'`, `"`, `:`, `,`, or multiple lines.
- Prefer `<br/>` for line breaks inside a label.
- Keep each edge (`-->`) on its own line. Avoid stray text between node statements.
- If your renderer is strict, avoid shapes like `([text])`; use simple rectangles with `["text"]`.

```

