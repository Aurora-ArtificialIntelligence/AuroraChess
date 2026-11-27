# AGENTS.md - Developer & AI Agent Guidelines for AuroraChess

Welcome to **AuroraChess**, an AlphaZero-style chess engine written in Python and PyTorch that learns purely through self-play and Monte Carlo Tree Search (MCTS).

This document serves as the standard operational guide and repository rulebook for all AI coding agents working on AuroraChess.

---

## 1. Project Overview & Architecture

AuroraChess is structured into modular subsystems:

- **`aurorachess/config/`**: Configuration management (`AuroraChessConfig`, `ModelConfig`, `MCTSConfig`, `TrainingConfig`), device allocation (`DeviceManager`), and YAML parsing (`config.yaml`).
- **`aurorachess/rules/`**: Independently authored board state, legal moves, variants, notation, PGN and external UCI-process client.
- **`aurorachess/environment/`**: Structured position encoding and stable move encoding/decoding for the registered action spaces.
- **`aurorachess/model/`**: PyTorch spatial Transformer predicting move policy ($\mathbf{p}$) and position value ($v$).
- **`aurorachess/mcts/`**: Monte Carlo Tree Search algorithm featuring PUCT selection, Dirichlet noise injection, and tree reuse.
- **`aurorachess/self_play/`**: Self-play game generation and replay buffer management.
- **`aurorachess/training/`**: AlphaZero training loop, policy/value loss computation, and learning rate scheduling.
- **`aurorachess/inference/`**: Batched neural network inference engine and UCI (Universal Chess Interface) protocol server.
- **`aurorachess/evaluation/`**: Elo rating calculation, benchmark suits, and tournament evaluators.
- **`aurorachess/distributed/`**: Distributed self-play worker synchronization.
- **`aurorachess/cli/`**: Command-line interface (`aurorachess`, `aurorachess-uci`).
- **`aurorachess/errors.py`**: Centralized structured error system (`AuroraChessError` and category subclasses).

---

## 2. Environment & Execution Guidelines

- **Virtual Environment**: Always run Python scripts and tools using the virtual environment located at `./venv/`.
  - **Run Tests**: `venv/bin/pytest`
  - **Run Type Checker**: `venv/bin/mypy aurorachess`
  - **CLI Execution**: `venv/bin/aurorachess`
- **Dependencies**: Managed via `pyproject.toml` (`torch>=2.0`, `pyyaml>=6.0`; pinned pytest and mypy development gates).

---

## 3. Error Handling & Diagnostics

All custom exceptions derive from `AuroraChessError` in `aurorachess/errors.py`. Every error **MUST** include a unique error code following the pattern `ERR-<CATEGORY>-<NUM>` as documented in `ERROR_CODES.md`.

### Error Categories Overview

| Code Prefix | Subsystem | Domain |
| :--- | :--- | :--- |
| `ERR-CFG` | `aurorachess.config` | Configuration & YAML validation |
| `ERR-DEV` | `aurorachess.config.device` | Compute device (CPU/CUDA/MPS) allocation |
| `ERR-ENV` | `aurorachess.environment` | Board representation & move illegalities |
| `ERR-MDL` | `aurorachess.model` | Neural network architecture & tensor dimensions |
| `ERR-MCT` | `aurorachess.mcts` | MCTS node selection & search bounds |
| `ERR-BUF` | `aurorachess.self_play` | Replay buffer storage & sampling |
| `ERR-CKP` | `aurorachess.checkpoints` | Model state save/load serialization |
| `ERR-TRN` | `aurorachess.training` | Training loop & backprop updates |
| `ERR-INF` | `aurorachess.inference` | Inference batched worker & UCI integration |
| `ERR-EVL` | `aurorachess.evaluation` | Elo evaluation & engine benchmarks |
| `ERR-DIS` | `aurorachess.distributed` | Cluster worker communication |
| `ERR-CLI` | `aurorachess.cli` | Command-line parsing & UI |

### Mandatory Recent Log Review for AI Agents

Before diagnosing an issue, changing source code, or reporting a task as complete, AI agents **MUST** inspect the most recent relevant AuroraChess session log. Review the opening metadata block first, then the latest event blocks, following `session_id`, `operation_id`, `event_id`, and `parent_event_id` to reconstruct the execution path. Treat the trace as primary operational evidence alongside tests and source inspection.

- Resolve the log root in this order: the explicit `--log-dir` used for the run; `AURORACHESS_LOG_DIR`; `~/AuroraChess/logs`; then `/tmp/aurorachess/logs/` if the home directory was unavailable.
- Focus first on `ERROR` and `WARNING` events, structured exception payloads, and events from the subsystem being changed. Inspect adjacent `DEBUG` events to establish the causal sequence, rather than relying on a single failure message.
- Do not discard, edit, or fabricate log records. If no relevant session exists, state that explicitly and run the smallest safe reproducer needed to create one before making diagnosis-led changes.

---

## 4. Design Language & Formatting Conventions

All code in AuroraChess MUST strictly adhere to the design language and formatting conventions established in `aurorachess/cli/main.py`:

1. **Branding & Startup Banner**:
   - All executable CLI interfaces, tools, and user-facing startup logs MUST display the canonical program banner:
     ```
     ====================================================================
     AuroraChess is an AlphaZero-style Chess Engine in PyTorch by Aurora AI
     ====================================================================
     ```
   - Description tagline: *"AuroraChess is an AlphaZero-style Chess Engine in PyTorch by Aurora AI"*.

2. **Tab Indentation & Code Layout**:
   - **Tab Indentation**: Use tab indentation (`\t`) per nesting level across Python files.
   - **Strict Blank Line Usage**: Blank lines MUST ONLY be used to separate concrete definitions and blocks of code (such as between top-level functions, classes, or nested function definitions). Blank lines MUST NOT be used inside a function body to separate intermediate statements/steps.
   - **Import Ordering**: Imports MUST be ordered from shortest to longest line length wherever possible.
   - **British English**: All docstrings, comments, CLI text, error messages, and documentation MUST use British English spelling (e.g., `colour`, `analyse`, `initialise`, `optimise`, `serialise`, `behaviour`).
   - **Module Headers**: Every file must start with `from __future__ import annotations` and a concise single-line top module docstring (e.g., `"""Main command-line interface entry point for AuroraChess."""`).
   - **Section Comment Dividers**: Use 75-character wide comment block dividers for separating distinct components or subcommands:
     ```python
     # -------------------------------------------------------------------------
     # <subsystem_or_command_name>
     # -------------------------------------------------------------------------
     ```

3. **3-Tier Parameter & Flag Documentation Standard**:
   - CLI flags, function argument docstrings, and option definitions MUST follow the strict 3-tier format:
     - `  - What it does: ...`
     - `  - Accepted values: ...`
     - `  - Default: ...`
   - Command help pages, epilogs, and docstrings MUST end with an `Examples:` block illustrating actual usage.

4. **Lazy Loading & Exception Handling**:
   - **Lazy Imports**: Heavy sub-modules (e.g., `torch`, `InferenceEngine`, `TrainingPipeline`) MUST be lazily imported inside command handlers or function scopes to maintain fast startup speed.
   - **Structured Errors**: Exceptions caught or raised must output structured messages using `[ERR-XXX-YYY]` tags and provide `message`, `code`, `details`, and `resolution`.
   - **Graceful Interruption**: Handle `KeyboardInterrupt` explicitly with clean exit messages (e.g., `"\n<Task> interrupted by user. Goodbye!"`).
   - **Immutability & State Isolation**: Copy `BoardState` instances (`board.copy()`) during search pathways.
   - **Tensor Safety**: Enforce explicit tensor shape checks, `torch.float32` dtype, and device allocation via `DeviceManager`.

---

## 5. Development & Verification Workflow

1. **Inspect Before Mutating**: Always check target source files and error logs before making code changes.
2. **Run Tests**: Execute `venv/bin/pytest` to verify changes.
3. **Zero Test Regressions**: Ensure 100% of existing unit tests pass before considering a task complete.
