# Message Ordering Issue in Clarification Flow

## 1. Issue Summary

When a user provides ambiguous input that triggers clarification, the message order in the session log becomes incorrect. Specifically, after the user answers clarification questions, the conversation history shows:

```
Message 3 [HumanMessage]: I want to calculation (original ambiguous input)
Message 4 [HumanMessage]: I want to carry out a scf calculation... (user's answer)
Message 5 [AIMessage]: Clarification context: The request is too broad... (clarification context)
```

**Expected order:**
```
Message 3 [HumanMessage]: I want to calculation (original ambiguous input)
Message 4 [AIMessage]: Clarification context: The request is too broad... (clarification context)
Message 5 [HumanMessage]: I want to carry out a scf calculation... (user's answer)
```

The clarification context appears AFTER the user's answer instead of BEFORE it, breaking the chronological flow.

## 2. Root Cause Analysis

### The Broken Flow

**Turn 1** (Clarification needed):
- User input: `"I want to calculation"`
- PlanNode detects ambiguity via router
- PlanNode generates clarification questions and stores them in `pending_assistant_msg`:
  ```python
  return {
      "phase_step": "await_approval",
      "phase_proposed_calls": None,
      "ui_response": ui_response,
      "pending_assistant_msg": AIMessage(
          content=f"Clarification context: {clarify_result.context}. Router reasons: {'; '.join(router_result.reasons)}"
      )
  }
  ```
- **Critical issue**: `pending_assistant_msg` is NOT added to `local_messages` at this point

**Turn 2** (User provides answer):
- User input: `"I want to carry out a scf calculation for MoS2 monolayer..."`
- `AgentGraph.process_turn()` adds new user input to state
- The `add_messages` reducer appends this to `local_messages`
- Current `local_messages`: `[original_input, user_answer]`

**Conversation Building** (in `BaseNode._build_conversation_with_context`):
```python
# Add phase-specific context
# ...

# Recent global messages (all)
if global_msgs:
    conversation.extend(global_msgs)

# User feedback from Gate (refine scenarios) with token management
if local_msgs:
    max_local = self.config.get("request", {}).get("max_local_messages", 50)
    if len(local_msgs) > max_local:
        local_msgs = local_msgs[-max_local:]  # Keep last N messages
    conversation.extend(local_msgs)

# Previous results (from interrupts)
# Skip appending pending_assistant_msg if it's already in local_messages
if state.get("pending_assistant_msg") and state.get("pending_assistant_msg") not in local_msgs:
    conversation.append(state["pending_assistant_msg"])  # ← Appends at END!
```

The problem: `pending_assistant_msg` is appended AFTER all `local_msgs`, resulting in wrong order.

### LangGraph's add_messages Reducer Behavior

From LangGraph documentation, the `add_messages` reducer:
- Appends messages in the order they are provided
- Preserves chronological order IF messages are added chronologically
- When you return `{"messages": [msg1, msg2]}`, it appends them sequentially

**The issue**: We're adding the clarification context (created in Turn 1) AFTER the user's answer (created in Turn 2) because we defer adding it to the conversation.

## 3. Core Problem: Deferred Message Attaching

The fundamental architectural issue is the **deferred message attaching pattern**:

1. Messages are created in compute nodes but NOT immediately added to state
2. They're stored in a temporary field (`pending_assistant_msg`)
3. They're only added to the conversation when building context for the next LLM call
4. This breaks chronological ordering when multiple turns occur between creation and attachment

**Why was this pattern used?**
- Need to handle user rejections (e.g., rejecting tool proposals)
- Complex state management around interrupts and approvals
- Tool proposals might need to be removed if user provides different feedback

However, this creates a **temporal disconnect**: messages are added to conversation in a different order than they were created.

## 4. Solution: Remove Deferred Message Pattern

### Architectural Change

We will refactor the message handling to eliminate deferred attachment:

1. **Rename** `pending_assistant_msg` → `pending_local_message`
   - Semantic clarity: This is a temporary staging area for local messages
   - Reflects its true purpose: messages that belong in `local_messages` but can't be added yet due to LangGraph's execution model

2. **Purpose of `pending_local_message`**:
   - **Temporary bin** for local messages that are generated inside node functions
   - **Workaround** for LangGraph's limitation: state updates can only be returned from node functions, not modified in-place
   - **Bridge** between message creation (inside function) and state update (function return)

3. **Update `_build_conversation_with_context`**:
   ```python
   def _build_conversation_with_context(self, state, global_msgs, local_msgs, temp_context=None):
       """Build conversation with all context."""
       conversation = []

       # System prompt
       conversation.append(SystemMessage(content=self._get_system_prompt()))

       # Add plan for ALL phases that need it
       if state.get("plan"):
           conversation.append(HumanMessage(
               content=f"We have a plan: {json.dumps(state['plan'])}"
           ))

       # Add phase-specific context (HPC, plugins, database, etc.)
       # ...

       # Recent global messages (all)
       if global_msgs:
           conversation.extend(global_msgs)

       # ALWAYS combine: local_messages + pending_local_message
       all_local_messages = list(local_msgs)
       if state.get("pending_local_message") and state.get("pending_local_message") not in all_local_messages:
           all_local_messages.append(state["pending_local_message"])

       # Token management
       if all_local_messages:
           max_local = self.config.get("request", {}).get("max_local_messages", 50)
           if len(all_local_messages) > max_local:
               all_local_messages = all_local_messages[-max_local:]
           conversation.extend(all_local_messages)

       # Add temporary context at the end if provided
       if temp_context:
           conversation.append(SystemMessage(content=f"Context: {json.dumps(temp_context)}"))

       return conversation
   ```

4. **Update node return patterns**:

   **Before** (deferred):
   ```python
   # PlanNode._handle_clarify
   return {
       "phase_step": "await_approval",
       "phase_proposed_calls": None,
       "ui_response": ui_response,
       "pending_assistant_msg": AIMessage(...)  # Deferred attachment
   }
   ```

   **After** (immediate):
   ```python
   # PlanNode._handle_clarify
   clarification_msg = AIMessage(
       content=f"Clarification context: {clarify_result.context}. Router reasons: {'; '.join(router_result.reasons)}"
   )

   return {
       "phase_step": "await_approval",
       "phase_proposed_calls": None,
       "ui_response": ui_response,
       "local_messages": [clarification_msg],  # Add to local_messages immediately
       "pending_local_message": clarification_msg  # Keep for GateNode compatibility
   }
   ```

5. **Update all references**:
   - Rename `pending_assistant_msg` → `pending_local_message` throughout codebase
   - Update state schema in `agent/state.py`
   - Update all node return statements
   - Update GateNode to use new field name

### Specific Case: Router Results in PlanNode

**Current limitation**: Router results (like `RouterResult` from `_route_request`) are generated inside the function but cannot be added to `local_messages` directly because:
- They're intermediate data structures, not proper messages
- They're created before we know if we'll route to clarification or plan generation
- LangGraph doesn't support in-function state updates

**Solution with new pattern**:
```python
# PlanNode._route_request
router_result = self._invoke_structured_llm(RouterResult, conversation, context_info="(routing)")

# Convert to AIMessage immediately for history
router_msg = AIMessage(
    content=f"Router analysis: {json.dumps({'decision': router_result.decision, 'reasons': router_result.reasons})}"
)

# Store in pending_local_message (will be combined by _build_conversation_with_context)
# Return this from the calling function so it can be added to state
return router_result, router_msg
```

Then in `PlanNode.execute`:
```python
router_result, router_msg = self._route_request(state)

# Add router message to pending_local_message for next turn
pending_local_message = router_msg

if router_result.decision == "clarify":
    return self._handle_clarify(state, router_result, pending_local_message)
elif router_result.decision == "query":
    # ...
else:
    return self._generate_plan_with_context(state, router_result, pending_local_message)
```

### Benefits of This Approach

1. **Chronological correctness**: Messages are added to state in the order they're created
2. **Semantic clarity**: `pending_local_message` clearly indicates its purpose as a staging area
3. **Simplified reasoning**: `_build_conversation_with_context` ALWAYS combines `global_messages + local_messages + pending_local_message`
4. **Handles LangGraph limitation**: Provides a clean workaround for in-function state update restrictions
5. **Preserves existing functionality**: GateNode can still check `pending_local_message` for approval flows

### Implementation Steps

1. **Rename field**:
   - Update `AgentState` schema: `pending_assistant_msg` → `pending_local_message`
   - Update all node returns to use new field name

2. **Update conversation builder**:
   - Modify `_build_conversation_with_context` to always combine local messages with `pending_local_message`

3. **Update nodes**:
   - `PlanNode._handle_clarify`: Add clarification message to both `local_messages` and `pending_local_message`
   - `PlanNode._route_request`: Return router message alongside router result
   - `BaseNode.execute`: Update tool approval flows to use new pattern
   - `GateNode`: Update references to use `pending_local_message`

4. **Test**:
   - Run clarification flow tests to verify message order
   - Run tool approval tests to verify rejection handling still works
   - Check session logs for chronological correctness

## Conclusion

The message ordering issue stems from a deferred message attachment pattern that breaks chronological ordering. By renaming `pending_assistant_msg` to `pending_local_message` and treating it as a temporary staging area (not a deferred attachment mechanism), we maintain chronological correctness while working within LangGraph's execution constraints. The key insight is that `_build_conversation_with_context` should ALWAYS combine all message sources (`global_messages`, `local_messages`, `pending_local_message`) to ensure complete conversation history.
