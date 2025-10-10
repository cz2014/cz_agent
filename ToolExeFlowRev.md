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


## Routine: _propose_tool_evidence
This is a new function which propose tool callings and evidence for each tool fucntion. 

Here are the instructions for the `propose_tool_evidence` function, broken down by its purpose, outcome, process, and how to design an effective prompt for it.

***

### 1. Purpose and Role

The purpose of the **`propose_tool_evidence`** function is to act as the **agent's central "thinking" step** or mission planner. Its role is not to *execute* tasks but to intelligently **decide what to do next**.

It bridges the gap between the user's high-level request (e.g., "prepare the input files") and the specific, low-level actions the agent needs to perform. It looks at the current situation and creates a concrete, actionable proposal that includes both the **tool to use** and the **exact information needed** from the context store to use that tool correctly.

---

### 2. Outcome

The function's output must be a **structured, machine-readable format** that your agent's orchestrator can easily parse and act upon. The best format is a **list of JSON objects**, where each object represents a single proposed tool call.

Each object in the list should contain the following keys:

* **`tool_name`**: A string with the exact name of the tool to be called (e.g., `"make_qe_input"`).
* **`tool_parameters`**: A JSON object containing the parameters for the tool that the LLM can infer from the conversation (e.g., `{"charge": 1, "molecule": "MoS2"}`).
* **`evidence_keys`**: A list of strings, where each string is an ID that points to a specific chunk of information in your context store (e.g., `["evidence_chunk_01", "evidence_chunk_03"]`). This list can be empty if no specific evidence is needed.
* **`justification`**: A brief, natural language sentence explaining *why* the LLM made this choice (e.g., "The user asked to create an input file, and evidence_chunk_01 is needed to find the specific potential position parameter."). This is crucial for debugging and for improving the agent's reasoning.

---

### 3. What it Does (The Process)

Internally, the function performs the following steps in sequence:

1.  **Gather Context:** It collects all necessary information for its decision: the overall goal, the latest user message, the conversation history, a list of all available tools (with their descriptions), and a list of all available evidence keys (with concise summaries of their content).
2.  **Construct Prompt:** It dynamically builds a detailed prompt for the LLM that includes all the gathered context and a clear set of instructions (more on this below).
3.  **LLM Call:** It sends the prompt to the LLM. The LLM then performs the core reasoning—it analyzes the request, compares it to its available tools, and matches any information gaps to the provided evidence summaries.
4.  **Parse and Validate:** It receives the structured JSON response from the LLM. The function's final job is to parse this JSON string and validate that it conforms to the expected format before returning it to the agent's main loop.

---

### 4. How to Design a Good Prompt

The quality of this function's output depends almost entirely on the quality of its prompt. A good prompt should contain these five essential components:

1.  **Role and Goal:** Start by telling the LLM its role and the high-level objective.
    * *Example:* "You are an expert scientific assistant. Your current goal is to prepare the input files for a Quantum Espresso calculation."

2.  **Available Tools:** Provide the exact list of tools the LLM is allowed to choose from. For each tool, you **must include a clear description** of what it does and what parameters it accepts.
    * *Example:* `[{"tool_name": "make_qe_input", "description": "Creates a Quantum Espresso input file. Requires 'charge', 'molecule', and 'potential_block_position'."}, ...]`

3.  **Available Evidence:** Give the LLM a list of the `evidence_keys` it can select from the context store. For each key, include a **short, descriptive summary** of the information it contains. This is how the LLM knows which evidence is relevant.
    * *Example:* `[{"key": "evidence_chunk_01", "summary": "A paragraph from the reference paper describing the exact potential block position for gated DFT calculations."}, ...]`

4.  **The Task:** Give a clear, direct instruction based on the user's latest message.
    * *Example:* "Based on the user's last message, decide which tool to call next. Identify any specific evidence from the list above that is required to correctly fill in the tool's parameters. If no evidence is needed, provide an empty list for evidence_keys."

5.  **Output Format:** Be strict and explicit about the output format. Providing a JSON schema or a clear example is the best way to ensure the LLM's response is always parsable.
    * *Example:* "Your response MUST be a single JSON object containing a list named 'proposals'. Each object in the list must have the keys: 'tool_name', 'tool_parameters', 'evidence_keys', and 'justification'."


## Routine: _execute_tools

```mermaid
flowchart TD
  R0[/proposal = state.pending_assistant_msg/]:::io --> R1["extract current_batch from proposal"]:::node --> R3{"for i in 1..MAX_ITERATIONS (default 5)"}:::cond

  R3 -- iterate --> P2["_dynamical_binding_tools(current_batch)"]:::node --> P3["_build_conversation_with_context(current_batch) -> conversation_starter"] --> P4["_invoke_tool_llm(conversation_starter + messages_to_add)"]:::tool -->  R4["ToolNode.invoke({ messages: [current_batch] })"]:::tool --> R5["Append tool_messages to messages_to_add"]:::node
  R5 --> R6["Evaluate tool message(s):<br/>if _is_result_ok -> extract artifacts<br/>else -> mark failure"]:::node
  R6 --> R7{"Any failures?"}:::cond

  %% ----
  R7 -- No --> R9["Return: True, artifacts_to_add, peek_response, messages_to_add"]:::io
  R7 -- Yes --> P5["update current_batch: remove successful tool"] --> R3

  R3 -- exhausted --> R14["Return: False, artifacts_to_add, last_message, messages_to_add[:-1]"]:::io

  classDef io fill:#FFE8C6,stroke:#E07B00,stroke-width:1.5px,color:#1A1200;
  classDef cond fill:#FFD8E1,stroke:#E2546F,stroke-width:1.5px,color:#2B0B12;
  classDef node fill:#D9ECFF,stroke:#4A90E2,stroke-width:1.5px,color:#051427;
  classDef tool fill:#E6F7F0,stroke:#1E8E5A,color:#05261A,stroke-width:1.5px;
```

### Revisions:

#### _invoke_tool_llm
In node P1, we will determine the calling parameters for all tool functions in current_batch, instead of selecting tools. This will be different from the other places where used _invoke_tool_llm. Find LangGraph tutorial for a better function.