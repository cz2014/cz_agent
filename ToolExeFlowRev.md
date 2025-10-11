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


## Routine: _propose_tool_evidence
This is a new function which propose tool callings and evidence for each tool fucntion. 

Here are the instructions for the `propose_tool_evidence` function, broken down by its purpose, outcome, process, and how to design an effective prompt for it.

***

### 1. Purpose and Role

The purpose of the **`propose_tool_evidence`** function is to act as the **agent's central "thinking" step** or mission planner. Its role is not to *execute* tasks but to intelligently **decide what to do next**, i.e., which function to call.

It bridges the gap between the user's high-level request (e.g., "prepare the input files") and the specific, low-level actions the agent needs to perform. It looks at the current situation and creates a concrete, actionable proposal that includes both the **tool to use** and the **exact information needed** from the context store to use that tool correctly.

---

### 2. Outcome

The function's output must be a **structured, machine-readable format** that your agent's orchestrator can easily parse and act upon. The best format is a **list of JSON objects**, where each object represents a single proposed tool call.

Each object in the list should contain the following keys:

* **`tool_name`**: A string with the exact name of the tool to be called (e.g., `"make_qe_input"`).
* **`evidence_keys`**: A list of strings, where each string is an ID that points to a specific chunk of information in your context store (e.g., `["evidence_chunk_01", "evidence_chunk_03"]`). This list can be empty if no specific evidence is needed.
* **`justification`**: A brief, natural language sentence explaining *why* the LLM made this choice (e.g., "The user asked to create an input file, and evidence_chunk_01 is needed to find the specific potential position parameter."). This is crucial for debugging and for improving the agent's reasoning.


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

### Note:

#### _dynamical_binding_tools

In this function, we will bind all tool functions in current_batch. Please reference to LangGraph's tutorial "https://langchain-ai.github.io/langgraph/how-tos/many-tools/#repeating-tool-selection" to learn how to bind function dynamically. Below is how this tutorial does:

```python
# The agent function processes the current state
# by binding selected tools to the LLM.
def agent(state: State):
    # Map tool IDs to actual tools
    # based on the state's selected_tools list.
    selected_tools = [tool_registry[id] for id in state["selected_tools"]]
    # Bind the selected tools to the LLM for the current interaction.
    llm_with_tools = llm.bind_tools(selected_tools)
    # Invoke the LLM with the current messages and return the updated message list.
    return {"messages": [llm_with_tools.invoke(state["messages"])]}
```

#### _invoke_tool_llm
In this function, we will determine the calling parameters for all tool functions in current_batch, instead of selecting tools. This will be different from the current implementation of _invoke_tool_llm, which essentially does:

```python
result = self.llm_with_tools.invoke(messages)
```

But this method looks more like select tools and corresponding params. However, since we have dynamically selected the tool and bind the tools, so in this step we will need to simply generate all params for each tool function. Please find a way to force this do it. You can use web search to find the best practice, or any built-in function that can do this. Another option is we can provide enough information in the prompt. Find a best approach and explain why.