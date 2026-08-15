# AuroraChess

**AuroraChess** is an AlphaZero-style chess engine written in Python and PyTorch. It learns purely through self-play and Monte Carlo Tree Search (MCTS) without relying on human grandmaster games or hand-crafted evaluation functions.

---

## Table of Contents

- [Key Features](#key-features)
- [System Architecture](#system-architecture)
- [Installation](#installation)
  - [Global Command Setup (Adding to PATH)](#global-command-setup-adding-to-path)
- [Quick Start & Usage](#quick-start--usage)
  - [1. Self-Play Training](#1-self-play-training)
  - [2. Play Against Engine](#2-play-against-engine)
  - [3. UCI Engine Protocol](#3-uci-engine-protocol)
  - [4. Position Analysis](#4-position-analysis)
  - [5. Model Tournament Evaluation](#5-model-tournament-evaluation)
  - [6. Benchmarking & Diagnostics](#6-benchmarking--diagnostics)
- [Configuration System](#configuration-system)
- [Error Handling & Diagnostics](#error-handling--diagnostics)
- [Logging & Traceability](#logging--traceability)
- [Testing & Quality Assurance](#testing--quality-assurance)
- [Licence](#licence)

---

## Key Features

- **AlphaZero Dual-Head Architecture**: Deep residual neural network (`ChessNetwork`) featuring a policy head predicting move probability distributions across 4,672 move actions and a value head predicting a side-to-move centipawn evaluation. Terminal wins and losses use `+10000 cp` and `-10000 cp` mate-score sentinels.
- **Monte Carlo Tree Search (MCTS)**: PUCT-guided search with Dirichlet noise injection at the root node for exploration, virtual loss for parallel worker simulations, first-play urgency (FPU) penalties, and search tree reuse between moves.
- **Self-Play & Replay Buffer**: Automated game generation pipeline storing game transitions in a high-throughput experience replay buffer for off-policy neural network training.
- **Competitive Evaluation & Promotion**: Automated evaluator matches between challenger networks and the current champion model to ensure continuous progression with win-rate thresholds.
- **Universal Chess Interface (UCI)**: Protocol server (`aurorachess-uci`) enabling seamless integration with popular chess GUIs such as Arena, BanksiaGUI, and Cutechess.
- **Rich Terminal Interface**: Built-in interactive terminal GUI and board display (`aurorachess play`) featuring live search visualisation, principal variation (PV) candidate lines, and move history.
- **Cluster & CPU Optimisations**: Flexible CPU thread pinning, Automatic Mixed Precision (AMP) support, and distributed self-play worker synchronization.
- **Structured Diagnostic Error System**: Subsystem-specific error classification with rich contextual metadata and actionable resolutions.

---

## System Architecture

The codebase is modularised into dedicated packages within `aurorachess/`:

```
aurorachess/
├── config/         # System configuration management (AuroraChessConfig) and device allocation
├── environment/    # Board representation (18-plane tensor encoding) and legal move indexing
├── model/          # Dual-headed residual neural network architecture (ChessNetwork)
├── mcts/           # PUCT Monte Carlo Tree Search engine and tree reuse logic
├── self_play/      # Self-play game generation and experience replay buffer management
├── training/       # AlphaZero training loop, loss calculation, and LR scheduling
├── inference/      # Batched inference worker and UCI protocol engine implementation
├── evaluation/     # Elo rating calculation, model tournament evaluation, and benchmarks
├── distributed/    # Cluster worker synchronization protocols for distributed self-play
├── cli/            # Command-line entry points, board display rendering, and terminal GUI
└── errors.py       # Centralised structured error handling hierarchy (AuroraChessError)
```

---

## Installation

### Prerequisites

- Python `>= 3.10`
- PyTorch `>= 2.0`
- `python-chess` `>= 1.9`

### Environment Setup

1. **Clone the repository and set up a virtual environment**:
   ```bash
   git clone https://github.com/Aurora-ArtificialIntelligence/AuroraChess.git
   cd AuroraChess
   python3 -m venv venv
   source venv/bin/activate
   ```

2. **Install AuroraChess in editable mode**:
   ```bash
   pip install -e .
   ```

3. **Install optional extras**:
   - For Stockfish benchmarking: `pip install -e .[stockfish]`
   - For ONNX Runtime acceleration: `pip install -e .[onnx]`
   - For development and testing tools: `pip install -e .[dev]`

### Global Command Setup (Adding to PATH)

To make `aurorachess` and `aurorachess-uci` available globally from any terminal directory without needing to manually activate the virtual environment each time, choose one of the following methods:

#### Option A: Symlink Executables (Recommended)
Symlink the virtual environment executables into your user binary directory (`~/.local/bin`):

```bash
mkdir -p ~/.local/bin
ln -s "$(pwd)/venv/bin/aurorachess" ~/.local/bin/aurorachess
ln -s "$(pwd)/venv/bin/aurorachess-uci" ~/.local/bin/aurorachess-uci
```

Ensure `~/.local/bin` is present in your shell `PATH` by adding the following line to your shell configuration (`~/.bashrc` or `~/.zshrc`):

```bash
export PATH="$HOME/.local/bin:$PATH"
```

Reload your shell configuration:
```bash
source ~/.bashrc  # or source ~/.zshrc
```

#### Option B: Add Virtual Environment Binaries to PATH
Add the project's virtual environment `bin` directory directly to your shell profile (`~/.bashrc` or `~/.zshrc`):

```bash
export PATH="/path/to/AuroraChess/venv/bin:$PATH"
```

#### Option C: User-Global Pip Installation
Alternatively, install AuroraChess directly into your user environment:

```bash
pip install --user -e .
```
Ensure `$HOME/.local/bin` is exported in your shell `PATH`.

Once configured, you can invoke `aurorachess` or `aurorachess-uci` directly from any terminal prompt.

---

## Quick Start & Usage

AuroraChess exposes command-line interfaces via `aurorachess` and `aurorachess-uci`.

### 1. Self-Play Training

Start or resume the self-play neural network training pipeline:

```bash
# Run 50 generations of training on CUDA with CPU core pinning
aurorachess train --generations 50 --device cuda --cpu-pin 0-3

# Run continuous training using a custom YAML configuration file
aurorachess train --config config.yaml --checkpoint-dir ~/AuroraChess/models/
```

### 2. Play Against Engine

Play an interactive game against AuroraChess directly in your terminal:

```bash
# Play as White against difficulty level 15 with search tree output
aurorachess play --difficulty 15 --colour white --depth 15 --verbose
```

### 3. UCI Engine Protocol

Connect AuroraChess to any standard chess GUI (e.g. Cutechess) as a UCI engine:

```bash
# Run UCI engine mode
aurorachess uci
# or using the dedicated entry point:
aurorachess-uci
```

### 4. Position Analysis

Evaluate and analyse any standard FEN position using Monte Carlo Tree Search:

```bash
aurorachess analyse "rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq e3 0 1" --depth 15
```

### 5. Model Tournament Evaluation

Evaluate two model checkpoints head-to-head in a competitive tournament match:

```bash
aurorachess evaluate models/gen_10.pt models/gen_20.pt --games 40 --depth 15
```

### 6. Optimise Your Hardware First

Before training, playing, or analysing, run:

```bash
aurorachess benchmark --optimise
```

This initialises AuroraChess's runtime folders, runs the same Standard self-play profiling workload as `aurorachess benchmark`, selects the fastest concurrent game-tree batch size from the tested widths through 256, and updates only `self_play.inference_batch_size` in `config.yaml`. Allow several minutes for a complete sweep.

The result is specific to the GPU, model architecture, power mode, and cooling conditions. Re-run the command after materially changing any of those. The command waits for a keypress before closing in an interactive terminal and exits immediately in non-interactive environments.

---

## Configuration System

AuroraChess uses a hierarchical configuration system powered by YAML and dataclasses (`aurorachess/config/`).

Key configuration sections in `config.yaml` include:
- **`model`**: Residual block count, channel dimensions, policy head outputs, and value head hidden layers.
- **`mcts`**: PUCT coefficient (\(c_{\text{puct}}\)), Dirichlet noise alpha/epsilon, search depth, and simulation count.
- **`self_play`**: Maximum ply per game, draw rules, and random opening initialisation ratios.
- **`training`**: Batch size, learning rate schedules (cosine/step), mixed precision (AMP), and replay buffer capacities.
- **`evaluation`**: Match game counts and promotion win-rate thresholds.

---

## Error Handling & Diagnostics

All runtime exceptions derive from `AuroraChessError` in `aurorachess/errors.py`. Errors carry structured diagnostic codes following the pattern `ERR-<CATEGORY>-<NUM>` as documented in `ERROR_CODES.md`:

| Category Code | Subsystem | Domain Description |
| :--- | :--- | :--- |
| `ERR-CFG` | `aurorachess.config` | Configuration validation & YAML parsing |
| `ERR-DEV` | `aurorachess.config.device` | Compute device (CPU/CUDA/MPS) allocation |
| `ERR-ENV` | `aurorachess.environment` | Board representation & move legality |
| `ERR-MDL` | `aurorachess.model` | Neural network architecture & tensor shapes |
| `ERR-MCT` | `aurorachess.mcts` | MCTS search bounds & node selection |
| `ERR-BUF` | `aurorachess.self_play` | Replay buffer storage & sampling |
| `ERR-CKP` | `aurorachess.checkpoints` | Checkpoint serialisation & model saving |
| `ERR-TRN` | `aurorachess.training` | Training loop & backprop updates |
| `ERR-INF` | `aurorachess.inference` | Inference worker & UCI protocol engine |
| `ERR-EVL` | `aurorachess.evaluation` | Elo evaluation & engine benchmarks |
| `ERR-DIS` | `aurorachess.distributed` | Cluster worker synchronisation |
| `ERR-CLI` | `aurorachess.cli` | CLI parsing & terminal display |

---

## Logging & Traceability

Every CLI and UCI session writes one verbose, LLM-oriented plain-text log file. By default it is stored at `~/AuroraChess/logs/<session-id>.log`; if that location is unavailable, AuroraChess writes to `/tmp/aurorachess/logs/<session-id>.log` and records the fallback in the log. The log directory is excluded from version control.

The opening block records the session metadata, including the command, working directory, process, Python version, and configured log levels. Each subsequent event is a self-contained, consistently labelled text block with UTC timestamp, ordered event ID, parent event ID, session ID, operation ID, severity, source file/line/function, process and thread identity, event name, human-readable message, and fully expanded structured data. Exceptions additionally contain their type, message, traceback, and AuroraChess error-card fields where present. This makes one log directly usable as context for an LLM while remaining practical to inspect in a terminal.

Existing calls to Python's standard `logging` library are persisted automatically. The default `DEBUG` file log records detailed named events for MCTS searches, self-play games and moves, training steps, and inference requests. Per-leaf MCTS position evaluations use the more verbose `TRACE` level, preventing normal training sessions from producing an impractical volume of repeated records. Values with keys such as `token`, `password`, `secret`, or `api_key` are redacted before they reach disk.

```bash
# Persist full per-leaf MCTS diagnostics to a chosen location
aurorachess --log-dir /var/tmp/aurorachess-logs --log-level TRACE train --generations 1

# Keep a quiet terminal while retaining the full persistent log
aurorachess --console-log-level WARNING analyse "<fen>"
```

`AURORACHESS_LOG_DIR`, `AURORACHESS_LOG_LEVEL`, and `AURORACHESS_CONSOLE_LOG_LEVEL` provide environment-level defaults for library callers. UCI mode reserves stdout for protocol messages and writes diagnostics only to the persistent trace.

---

## Testing & Quality Assurance

AuroraChess maintains strict quality controls. Run unit tests and static type checking using the virtual environment binaries:

```bash
# Execute unit test suite
venv/bin/pytest

# Run static type checker
venv/bin/mypy aurorachess
```

---

## Licence

This project is released under the **AuroraChess Official Licence** (source-available, personal non-commercial use only). See `LICENSE.md` for full legal terms.
