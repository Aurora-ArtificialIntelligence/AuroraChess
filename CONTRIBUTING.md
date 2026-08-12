# Contributing to WillowChess

Thank you for contributing to **WillowChess**! WillowChess is an AlphaZero-style chess engine written in Python and PyTorch that learns purely through self-play and Monte Carlo Tree Search (MCTS).

This guide outlines the architectural design language, coding conventions, formatting standards, and verification workflow required for all contributions.

---

## 1. Code Style & Formatting Standards

All Python code in WillowChess must adhere strictly to the design language:

### Tab Indentation
- Use tab indentation (`\t`).

### Strict Blank Line Rule
- **Blank Lines**: Blank lines MUST ONLY be used to separate concrete definitions and blocks of code (such as between top-level functions, classes, or nested function definitions).
- **No Internal Blank Lines**: Blank lines MUST NOT be used inside a function body to separate intermediate statements or execution steps.

### Import Ordering by Line Length
- Imports MUST be ordered from shortest to longest line length wherever possible:
  ```python
  import sys
  import chess
  from typing import Any, Optional
  from willowchess.cli.display import BoardDisplay
  ```

### British English Standard
- All docstrings, comments, CLI messages, logs, and documentation MUST use British English spelling (e.g., `colour`, `analyse`, `initialise`, `optimise`, `serialise`, `behaviour`, `characterise`).

### Module Headers & Section Comment Dividers
- Every file must start with `from __future__ import annotations` followed by a concise single-line top module docstring:
  ```python
  """Main command-line interface entry point for WillowChess."""
  ```
- Use 75-character wide comment block dividers for separating distinct subsystems, functions, or subcommands:
  ```python
  # -------------------------------------------------------------------------
  # Subcommand / Module Component Name
  # -------------------------------------------------------------------------
  ```

---

## 2. 3-Tier Parameter & Flag Documentation Standard

All CLI option flags, function arguments, and configuration fields must follow the 3-tier documentation structure:

```python
help=(
	"Short summary description of what this parameter controls.\n"
	"  - What it does: Detailed explanation of operational mechanism.\n"
	"  - Accepted values: Explicit specification of allowed types/ranges.\n"
	"  - Default: Explicit default value."
)
```

Command help pages, epilogs, and docstrings must end with an `Examples:` block:
```python
epilog=(
	"Examples:\n"
	"  willowchess train --generations 50 --device cuda\n"
	"  willowchess play --difficulty 15 --colour white\n"
)
```

---

## 3. Performance & Lazy Module Loading

To maintain fast CLI startup times and clean execution:
- **Lazy Imports**: Heavy sub-modules (such as `torch`, `InferenceEngine`, `TrainingPipeline`) MUST be imported inside handler function scopes rather than at the top level of CLI scripts.
- **Graceful Exception Handling**: Catch module load failures and raise/print structured errors.

---

## 4. Error Handling & Diagnostics

All custom exceptions derive from `WillowChessError` in `willowchess/errors.py`.

### Diagnostic Codes
Every raised exception or diagnostic message MUST include a unique error code following the pattern `ERR-<CATEGORY>-<NUM>` (documented in [`ERROR_CODES.md`](file:///home/willow/Coding/WillowChess/ERROR_CODES.md)):

```python
from willowchess.errors import ModelError

raise ModelError(
	message="Tensor spatial dimensions do not match board representation.",
	code="ERR-MDL-001",
	details="Expected tensor shape (N, 18, 8, 8), received shape (N, 12, 8, 8).",
	context={"expected_planes": 18, "received_planes": state_tensor.shape[1]},
	resolution="Verify plane encoding pipeline in willowchess.environment.features."
)
```

### Keyboard Interrupts
Catch `KeyboardInterrupt` explicitly to provide user-friendly exit messages:
```python
try:
	gui.play(...)
except KeyboardInterrupt:
	print("\nGame interrupted by user. Goodbye!")
```

---

## 5. Development & Verification Workflow

Always perform verification in the project virtual environment `./venv/`:

1. **Virtual Environment**:
   - Run unit tests: `venv/bin/pytest`
   - Run static type checker: `venv/bin/mypy willowchess`
   - Test CLI execution: `venv/bin/willowchess`
2. **Zero Regressions**: All existing unit tests MUST pass 100% cleanly before submitting contributions.
