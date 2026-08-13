# AGENTS.md - Developer & AI Agent Guidelines for WillowChess

Welcome to **WillowChess**, an AlphaZero-style chess engine written in Python and PyTorch that learns purely through self-play and Monte Carlo Tree Search (MCTS).

This document serves as the standard operational guide and repository rulebook for all AI coding agents working on WillowChess.

---

## 1. Project Overview & Architecture

WillowChess is structured into modular subsystems:

- **`willowchess/config/`**: Configuration management (`WillowChessConfig`, `ModelConfig`, `MCTSConfig`, `TrainingConfig`), device allocation (`DeviceManager`), and YAML parsing (`config.yaml`).
- **`willowchess/environment/`**: Chess board wrapper, state encoding (18-plane 8x8 representation), move encoding/decoding (4672 action space), and move validation using `python-chess`.
- **`willowchess/model/`**: PyTorch dual-headed residual neural network predicting move policy ($\mathbf{p}$) and position value ($v$).
- **`willowchess/mcts/`**: Monte Carlo Tree Search algorithm featuring PUCT selection, Dirichlet noise injection, and tree reuse.
- **`willowchess/self_play/`**: Self-play game generation and replay buffer management.
- **`willowchess/training/`**: AlphaZero training loop, policy/value loss computation, and learning rate scheduling.
- **`willowchess/inference/`**: Batched neural network inference engine and UCI (Universal Chess Interface) protocol server.
- **`willowchess/evaluation/`**: Elo rating calculation, benchmark suits, and tournament evaluators.
- **`willowchess/distributed/`**: Distributed self-play worker synchronization.
- **`willowchess/cli/`**: Command-line interface (`willowchess`, `willowchess-uci`).
- **`willowchess/errors.py`**: Centralized structured error system (`WillowChessError` and category subclasses).

---

## 2. Environment & Execution Guidelines

- **Virtual Environment**: Always run Python scripts and tools using the virtual environment located at `./venv/`.
  - **Run Tests**: `venv/bin/pytest`
  - **Run Type Checker**: `venv/bin/mypy willowchess`
  - **CLI Execution**: `venv/bin/willowchess`
- **Dependencies**: Managed via `pyproject.toml` (`torch>=2.0`, `chess>=1.9`, `pyyaml>=6.0`, `pytest`).

---

## 3. Error Handling & Diagnostics

All custom exceptions derive from `WillowChessError` in `willowchess/errors.py`. Every error **MUST** include a unique error code following the pattern `ERR-<CATEGORY>-<NUM>` as documented in `ERROR_CODES.md`.

### Error Categories Overview

| Code Prefix | Subsystem | Domain |
| :--- | :--- | :--- |
| `ERR-CFG` | `willowchess.config` | Configuration & YAML validation |
| `ERR-DEV` | `willowchess.config.device` | Compute device (CPU/CUDA/MPS) allocation |
| `ERR-ENV` | `willowchess.environment` | Board representation & move illegalities |
| `ERR-MDL` | `willowchess.model` | Neural network architecture & tensor dimensions |
| `ERR-MCT` | `willowchess.mcts` | MCTS node selection & search bounds |
| `ERR-BUF` | `willowchess.self_play` | Replay buffer storage & sampling |
| `ERR-CKP` | `willowchess.checkpoints` | Model state save/load serialization |
| `ERR-TRN` | `willowchess.training` | Training loop & backprop updates |
| `ERR-INF` | `willowchess.inference` | Inference batched worker & UCI integration |
| `ERR-EVL` | `willowchess.evaluation` | Elo evaluation & engine benchmarks |
| `ERR-DIS` | `willowchess.distributed` | Cluster worker communication |
| `ERR-CLI` | `willowchess.cli` | Command-line parsing & UI |

### Mandatory Recent Log Review for AI Agents

Before diagnosing an issue, changing source code, or reporting a task as complete, AI agents **MUST** inspect the most recent relevant WillowChess JSONL log session. Review `session.json` first, then the latest events in `events.jsonl`, following `session_id`, `operation_id`, `event_id`, and `parent_event_id` to reconstruct the execution path. Treat the trace as primary operational evidence alongside tests and source inspection.

- Resolve the log root in this order: the explicit `--log-dir` used for the run; `WILLOWCHESS_LOG_DIR`; `$XDG_STATE_HOME/willowchess/logs`; `~/.local/state/willowchess/logs`; then `/tmp/willowchess/logs/` if the state directory was unavailable.
- Focus first on `ERROR` and `WARNING` events, structured exception payloads, and events from the subsystem being changed. Inspect adjacent `DEBUG` events to establish the causal sequence, rather than relying on a single failure message.
- Do not discard, edit, or fabricate log records. If no relevant session exists, state that explicitly and run the smallest safe reproducer needed to create one before making diagnosis-led changes.

---

## 4. Design Language & Formatting Conventions

All code in WillowChess MUST strictly adhere to the design language and formatting conventions established in `willowchess/cli/main.py`:

1. **Branding & Startup Banner**:
   - All executable CLI interfaces, tools, and user-facing startup logs MUST display the canonical program banner:
     ```
     ====================================================================
     WillowChess is an AlphaZero-style Chess Engine in PyTorch by Willow
     ====================================================================
     ```
   - Description tagline: *"WillowChess is an AlphaZero-style Chess Engine in PyTorch by Willow"*.

2. **Tab Indentation & Code Layout**:
   - **Tab Indentation**: Use tab indentation (`\t`) per nesting level across Python files.
   - **Strict Blank Line Usage**: Blank lines MUST ONLY be used to separate concrete definitions and blocks of code (such as between top-level functions, classes, or nested function definitions). Blank lines MUST NOT be used inside a function body to separate intermediate statements/steps.
   - **Import Ordering**: Imports MUST be ordered from shortest to longest line length wherever possible.
   - **British English**: All docstrings, comments, CLI text, error messages, and documentation MUST use British English spelling (e.g., `colour`, `analyse`, `initialise`, `optimise`, `serialise`, `behaviour`).
   - **Module Headers**: Every file must start with `from __future__ import annotations` and a concise single-line top module docstring (e.g., `"""Main command-line interface entry point for WillowChess."""`).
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
   - **Immutability & State Isolation**: Deep-copy `chess.Board` instances (`board.copy()`) during search pathways.
   - **Tensor Safety**: Enforce explicit tensor shape checks, `torch.float32` dtype, and device allocation via `DeviceManager`.

---

## 5. Development & Verification Workflow

1. **Inspect Before Mutating**: Always check target source files and error logs before making code changes.
2. **Run Tests**: Execute `venv/bin/pytest` to verify changes.
3. **Zero Test Regressions**: Ensure 100% of existing unit tests pass before considering a task complete.
