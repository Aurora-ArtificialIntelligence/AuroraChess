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

---

## 4. Coding Conventions & Best Practices

1. **Type Annotations**: Use strict Python 3.10+ typing (`from __future__ import annotations`, `dict[str, Any]`, `Optional[T]`).
2. **Immutability & Defensive Copies**: Deep-copy `chess.Board` instances during MCTS simulations to prevent state corruption across search paths.
3. **Tensor Safety**: Ensure explicit tensor shape checks, explicit dtype specifications (`torch.float32`), and proper device assignment via `DeviceManager`.
4. **Docstrings**: Use Google-style docstrings for all classes, methods, and functions.
5. **No Swallowing Exceptions**: Catch specific exception types and preserve cause using `raise ... from err` or raise appropriate `WillowChessError` with rich context.

---

## 5. Development & Verification Workflow

1. **Inspect Before Mutating**: Always check target source files and error logs before making code changes.
2. **Run Tests**: Execute `venv/bin/pytest` to verify changes.
3. **Zero Test Regressions**: Ensure 100% of existing unit tests pass before considering a task complete.
