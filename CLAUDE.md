# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

This is a single-agent, chat-style CLI system powered by **LangGraph** for running first-principles studies with Quantum ESPRESSO (QE). The agent uses configurable LLM providers (Gemini, DeepSeek, local models) to help users through a natural language interface to plan calculations, generate inputs, and analyze results after HPC job execution.

## Project Schedule Summary

The project delivers a single-agent CLI for Quantum ESPRESSO calculations with a 4-phase lifecycle:

1. **PLAN** - User request intake, plan proposal, and interrupt-based approval with refinement loop
2. **PREPARE** - Generate QE inputs and emit a single sbatch script with interrupt-based HPC wait
3. **POSTRUN** - Parse outputs, analyze, and visualize results
4. **ARCHIVE** - Optional bundling and cleanup

Key features:
- **LangGraph state machine** with automatic checkpointing and streaming responses
- **Native interrupt-based human-in-the-loop**: Uses LangGraph's `interrupt()` and `Command(resume=...)`
- **Multi-LLM support**: Gemini (default), DeepSeek, and local models
- **Automatic tool calling**: LLM-driven parameter extraction and tool selection
- **Node-specific tool access**: Different phases access different tool subsets
- **Interactive plan refinement**: Press Enter to approve, type feedback to refine plans iteratively
- **HPC wait management**: System pauses for manual job submission, resumes after completion
- 7 minimal MCP tools (core, QE, visualization, SLURM, user extensions)
- Natural language interaction with streaming responses (no command memorization)
- User-extensible functions via docstring-described tools
- Non-linear phase transitions for iterative workflows
- Reproducible with structured data formats and Python type definitions
- State persistence across sessions via LangGraph checkpoints

See @PLANS.md for complete specifications.

## Important Notes

- `/.vaspilot` is a reference project directory that should only be read when necessary for understanding similar implementations
- `/.ref/` contains example QE input files and job scripts for reference of default values
- Focus is on Quantum ESPRESSO (QE) for first-principles calculations
- Manual HPC job submission by user (agent provides single sbatch script)
- All tools return ResultEnvelope: `{ ok, data, warnings, errors, provenance }`
- LLM providers configured via environment variables and profiles/llm_config.yaml

## Development Philosophy

- **Always prefer built-in functionality**: Use built-in functions and classes from packages (LangGraph, LangChain, etc.) instead of creating custom implementations
- **Follow LangGraph best practices**: Nodes return partial state updates (dict) instead of full state objects; trust reducers to handle merging
- **Avoid unnecessary abstractions**: Don't create wrapper classes or custom providers when the underlying framework already provides the functionality
- **Follow framework patterns**: LangGraph uses LangChain directly; LangChain provides ChatOpenAI/ChatGoogleGenerativeAI as abstractions
- **Keep it simple**: Custom code should only be added when the built-in functionality is insufficient for the specific requirements
- **Domain-specific value**: Preserve abstractions that provide clear value for scientific computing (BaseNode inheritance, explicit approval tracking, ResultEnvelope pattern)
- **State management**: No direct state mutation - build update dictionaries and let LangGraph reducers handle merging
- **Message management**: Implement two-tier system - global conversation state for user interaction, local context for tool execution

## Project Structure

```
project-root/
├── agent/           # LangGraph-powered single agent with 4-phase lifecycle
│   ├── graph.py     # LangGraph state machine definition and routing
│   ├── nodes.py     # Graph nodes for each phase (return dict updates)
│   ├── tools.py     # Ultra-simple @tool decorator wrappers for MCP functions
│   ├── formatters.py # Presentation helpers separated from workflow logic
│   ├── state.py     # LangGraph state schema with proper reducers
│   └── schemas.py   # Pydantic models for structured data
├── cli/             # Streaming natural language interactive loop
│   ├── app.py       # Main CLI with LangGraph integration
│   └── context.py   # Context management
├── mcp_tools/       # Core, QE, viz, SLURM tools (wrapped by @tool decorator)
│   ├── core.py      # safe_call, fs_workspace
│   ├── qe.py        # make_input, collect
│   ├── slurm.py     # emit_single
│   └── viz.py       # plot
├── user_tools/      # User-extensible functions
└── profiles/        # HPC profile configurations
    ├── default.yaml # HPC settings
    └── llm_config.yaml # LLM provider settings
```

## LLM Configuration

The system supports multiple LLM providers with automatic tool calling capabilities:

- **Gemini** (default): Google AI API, fast responses, excellent function calling
- **DeepSeek**: Cost-effective, OpenAI-compatible API
- **Local models**: Via Ollama or inference servers, privacy-focused

### Tool Calling Architecture
- **Ultra-simple approach**: LangChain's `@tool` decorator applied directly to MCP functions
- **Zero wrapper overhead**: MCP functions (like `make_input`, `emit_single`) used directly
- **Auto-documentation**: Tool descriptions auto-extracted from docstrings
- **Type safety**: Argument schemas auto-inferred from function type hints
- **Node-specific tools**: Each workflow phase accesses different tool subsets via `get_tools_for_phase()`
- **State-compatible execution**: Tool results integrated via update dictionaries following LangGraph patterns
- **Preserved functionality**: ResultEnvelope objects pass through unchanged
- **Error handling**: Tool failures captured in state updates with proper error messages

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

### Implementation Details

**Entry Point (agent/graph.py:362):**
```python
# Single point for adding user messages - prevents duplicates
updated_state = {
    **state,
    "messages": [HumanMessage(content=user_input)]  # Reducer will merge
}
```

**Node Message Management (agent/nodes.py):**
- **PREPARE Phase**: Returns `[AIMessage(content=f"Generated {len(all_artifacts)} files for QE calculations")]`
- **POSTRUN Phase**: Returns `[AIMessage(content=f"Analyzed {len(all_artifacts)} results and generated visualizations")]`  
- **ARCHIVE Phase**: Returns `[AIMessage(content="Archived calculation results and cleaned workspace")]`

**Benefits:**
- **Token efficiency**: Tool execution details don't accumulate in global conversation
- **Clean UI**: Users see high-level summaries, not verbose tool interactions
- **Scalable**: System can handle long sessions without exponential token growth
- **Interrupt-safe**: Message management works correctly with LangGraph's native interrupts

### Enhanced Logging

The system provides comprehensive logging in `session.log` that captures both global and local message flows:

```
=== CHAT MODEL INPUT START ===
Model: ChatGoogleGenerativeAI
Message batch 1:
  Message 1 [SystemMessage]: [Phase-specific system prompt]
  Message 2 [HumanMessage]: [User request]
=== CHAT MODEL INPUT END ===

=== LLM RAW (structured) ===
Content: [Traditional text content - often empty for structured output]
Tool calls: [Detailed function calls with arguments]
Additional kwargs: [Full structured response data]
=== LLM PARSED (structured) ===
[Parsed structured output ready for workflow processing]
```

This logging architecture reveals that modern LLMs use structured output via function/tool calling rather than traditional text content, explaining why some log entries show "empty" content while containing rich structured data.

## Current Implementation Status

**Completed (Following LangGraph Best Practices):**
- ✅ LangGraph state machine with proper reducers (`add_messages`, `add_unique`)
- ✅ **Native interrupt-based human-in-the-loop workflow** using `interrupt()` and `Command(resume=...)`
- ✅ **Plan approval with iterative refinement** - press Enter to approve, type feedback to refine
- ✅ **HPC wait interrupts** - pause for manual job submission, resume after completion
- ✅ Nodes return dict updates instead of full state objects
- ✅ Multi-LLM support (Gemini, DeepSeek, local) with proper SecretStr handling
- ✅ Phase-specific tool access and execution
- ✅ State persistence via LangGraph checkpoints (interrupt-compatible)
- ✅ Error handling with structured error state updates
- ✅ **Simplified graph routing** based on phase fields set by nodes
- ✅ **Unified prompt architecture** - all prompts centralized in `llm_config.yaml` for consistency
- ✅ **LLM-powered analysis for all phases** - PostrunNode and ArchiveNode use intelligent tool selection
- ✅ **Clean separation of concerns** - formatting logic extracted to dedicated `formatters.py` module
- ✅ Clean codebase with unused functions and error classes removed for simplicity
- ✅ **Fail-fast error handling** - LLM failures propagate cleanly without infinite loops
- ✅ **Token explosion prevention** - Error accumulation in conversation history eliminated
- ✅ **Configurable refinement limits** - max_refinements setting prevents endless plan iterations
- ✅ **Two-tier message management** - Global conversation state vs local tool execution context separation
- ✅ **Duplicate message elimination** - Single user message entry point prevents duplicate processing
- ✅ **Enhanced structured output logging** - Tool calls and function responses properly captured in session logs

## Deferred Features

Features planned for future development beyond MVP:
- Multi-agent routing (easier with LangGraph subgraphs)
- SLURM job arrays/dependencies
- Remote submission/monitoring
- Additional calculation engines beyond QE
- XML deep parsing for QE outputs
- Advanced ToolNode integration patterns
- Comprehensive documentation, tests, and examples