# TODO: CZ Agent Implementation with LangGraph

## ✅ Analysis & Planning Phase
- [x] Analyze PLANS.md requirements
- [x] Review existing reference files (QE inputs, job scripts)
- [x] Research VASPilot LLM integration approach
- [x] Update PLANS.md with LangGraph integration
- [x] Create comprehensive implementation plan

---

## 🔄 Phase 0: LangGraph & LLM Foundation [Week 1]

### Core Dependencies & Setup
- [ ] Create pyproject.toml with dependencies
  - [ ] langgraph, langchain-core, langchain-google-genai
  - [ ] langchain-openai (for DeepSeek compatibility)  
  - [ ] pydantic, yaml, matplotlib, jsonschema
  - [ ] httpx, requests (for local model support)

### LLM Configuration System
- [ ] Create agent/llm_config.py
  - [ ] LLM provider enumeration (Gemini, DeepSeek, Local)
  - [ ] Provider-specific client initialization
  - [ ] API key loading from environment variables
  - [ ] Model switching functionality
  - [ ] Streaming response handling

- [ ] Setup profiles/llm_config.yaml
  - [ ] Default provider configuration (Gemini)
  - [ ] Provider-specific settings (models, temperature, etc.)
  - [ ] API key environment variable references

### LangGraph State Machine
- [ ] Define agent/state.py (LangGraph state schema)
  - [ ] AgentState TypedDict with all required fields
  - [ ] Phase enum and transition validation
  - [ ] State serialization/deserialization helpers

- [ ] Create agent/graph.py (main graph definition)
  - [ ] StateGraph initialization with AgentState
  - [ ] Node definitions for 4 phases
  - [ ] Conditional edge logic for phase transitions
  - [ ] Checkpointing configuration

- [ ] Implement agent/nodes.py (graph node functions)
  - [ ] plan_node: Handle user requests, create plans, approval gate
  - [ ] prepare_node: Generate QE inputs, emit SLURM script
  - [ ] postrun_node: Parse outputs, analyze, visualize
  - [ ] archive_node: Bundle results, cleanup

### MCP LLM Tool
- [ ] Create mcp_tools/llm.py
  - [ ] chat(messages, provider, stream) function
  - [ ] Multi-provider support (Gemini/DeepSeek/Local)
  - [ ] Streaming response handling
  - [ ] Error handling and fallback logic
  - [ ] ResultEnvelope format compliance

---

## 🔄 Phase 1: Core Infrastructure [Week 1-2]

### Core MCP Tools
- [ ] Implement mcp_tools/core.py
  - [ ] safe_call wrapper function with exception handling
  - [ ] fs_workspace directory setup (inputs/, outputs/, scripts/, figures/, manifests/)
  - [ ] ResultEnvelope data model
  - [ ] Provenance tracking helpers

### Error Handling & Types  
- [ ] Create agent/errors.py
  - [ ] Typed exception classes
  - [ ] Error formatting for user display
  - [ ] Integration with ResultEnvelope

### Tool Registry System
- [ ] Implement agent/tool_registry.py
  - [ ] Built-in MCP tool registration
  - [ ] Dynamic dispatch system
  - [ ] Integration with LangGraph nodes

### Basic Testing
- [ ] Unit tests for core tools
- [ ] LLM configuration testing (mock responses)
- [ ] State serialization/deserialization tests

---

## 🔄 Phase 2: Agent Integration [Week 2]

### LangGraph Integration
- [ ] Update agent/orchestrator.py
  - [ ] Graph compilation and execution
  - [ ] Streaming response coordination
  - [ ] Checkpoint management
  - [ ] Session handling

### Memory & Context Management
- [ ] Implement agent/memory.py
  - [ ] Workspace management helpers
  - [ ] Profile loading and validation
  - [ ] Session context tracking
  - [ ] Integration with LangGraph state

- [ ] Create cli/context.py
  - [ ] Conversation context management
  - [ ] Message history handling
  - [ ] Context window management for different LLMs

### State Persistence
- [ ] Checkpoint configuration
  - [ ] SQLite backend for checkpoints
  - [ ] State recovery on restart
  - [ ] Cleanup of old checkpoints

---

## 🔄 Phase 3: QE-Specific Tools [Week 2-3]

### Quantum ESPRESSO Integration
- [ ] Implement mcp_tools/qe.py
  - [ ] make_input generator function
    - [ ] SCF task support
    - [ ] RELAX task support  
    - [ ] NSCF/BANDS support
    - [ ] Structure handling (crystal coordinates)
    - [ ] Parameter estimation (ecutwfc, k-grid)
  - [ ] collect parser function
    - [ ] Energy extraction from output files
    - [ ] Forces/stress parsing
    - [ ] Convergence status detection
    - [ ] Error signature recognition
    - [ ] XML compatibility preparation

### SLURM Script Generation
- [ ] Create mcp_tools/slurm.py
  - [ ] emit_single function implementation
  - [ ] Profile integration (HPC settings)
  - [ ] Sequential execution loop generation
  - [ ] Error handling in batch scripts
  - [ ] Resource management (time, nodes, cores)

### HPC Profile System
- [ ] Setup profiles/default.yaml
  - [ ] SLURM parameters (partition, account, QoS)
  - [ ] QE executable paths
  - [ ] Module loading commands
  - [ ] Environment variable settings
  - [ ] Scratch directory management

### Manifest & Provenance
- [ ] Manifest generation system
  - [ ] Input file hashing
  - [ ] Pseudopotential tracking
  - [ ] Parameter provenance
  - [ ] Version information

---

## 🔄 Phase 4: User Interface & Extensions [Week 3-4]

### Streaming CLI Interface
- [ ] Implement cli/app.py
  - [ ] LangGraph integration for streaming
  - [ ] Natural language intent parsing
  - [ ] Interactive conversation loop
  - [ ] Confirmation prompts for destructive actions
  - [ ] Session management (start/resume/stop)

### Visualization Tools
- [ ] Create mcp_tools/viz.py
  - [ ] plot function with multiple chart types
    - [ ] energy-vs-shift plots
    - [ ] convergence plots
    - [ ] line/scatter plots
  - [ ] Style profiles for consistent appearance
  - [ ] Integration with matplotlib
  - [ ] File output management

### User Extension System
- [ ] Implement user tools framework
  - [ ] usertools.discover function
    - [ ] Directory scanning
    - [ ] Docstring parsing (Purpose/Inputs/Outputs/Example)
    - [ ] Function registration
  - [ ] usertools.apply function
    - [ ] Dynamic function invocation
    - [ ] ResultEnvelope integration
    - [ ] Error handling for user code

### JSON Schema Validation
- [ ] Define schemas/ directory
  - [ ] plan.schema.json (validated plan structure)
  - [ ] results.schema.json (output data structure)
  - [ ] state.schema.json (LangGraph state schema)
  - [ ] envelope.schema.json (ResultEnvelope contract)
  - [ ] Schema validation in relevant functions

---

## 🔄 Phase 5: Integration & Polish [Week 4]

### End-to-End Workflows
- [ ] Complete workflow examples
  - [ ] Basic SCF calculation example
  - [ ] Structure relaxation workflow
  - [ ] Band structure calculation
  - [ ] Multi-offset scanning example

### Error Recovery & Robustness
- [ ] LLM fallback mechanisms
  - [ ] Provider switching on failures
  - [ ] Rate limiting handling
  - [ ] Network error recovery
- [ ] Checkpoint recovery testing
- [ ] Partial failure handling (some calculations succeed)

### Documentation & Examples
- [ ] Installation guide
  - [ ] Dependency installation
  - [ ] API key setup instructions
  - [ ] HPC profile configuration
- [ ] Usage examples
  - [ ] Basic commands and workflows
  - [ ] Advanced features
  - [ ] Troubleshooting guide
- [ ] Tool API reference
  - [ ] MCP tool documentation
  - [ ] User extension guidelines

### Integration Testing
- [ ] End-to-end workflow tests
- [ ] Multi-provider LLM testing
- [ ] State persistence tests
- [ ] Error recovery scenarios
- [ ] Performance benchmarks

### Packaging & Release
- [ ] Final package configuration
- [ ] Entry point scripts
- [ ] Distribution preparation
- [ ] Version tagging and release notes

---

## 🎯 Key Milestones

- **Week 1**: LangGraph foundation + LLM integration working
- **Week 2**: Basic agent with state machine operational  
- **Week 3**: QE tools functional, can generate inputs/scripts
- **Week 4**: Full CLI experience with streaming responses
- **Week 4+**: Polished MVP ready for testing

---

## 🔧 Development Notes

### LLM Provider Priority
1. **Gemini** (primary): Fast, capable, good function calling
2. **DeepSeek** (backup): Cost-effective, OpenAI-compatible
3. **Local** (offline): Privacy, no API costs

### Critical Dependencies
- `langgraph`: State machine and checkpointing
- `langchain-google-genai`: Gemini integration
- `langchain-openai`: DeepSeek compatibility
- `pydantic`: Data validation and schema
- `matplotlib`: Visualization
- `jsonschema`: Schema validation

### Architecture Decisions
- Single agent with LangGraph state machine (not multi-agent)
- Streaming responses for better UX
- Checkpointing for robust session management
- MCP tools maintain ResultEnvelope contract
- Configuration-based LLM switching