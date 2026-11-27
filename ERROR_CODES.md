# AuroraChess Error Code Reference System

This document provides a comprehensive directory of all error codes used in AuroraChess. Every error raised by AuroraChess follows a structured diagnostic format containing the unique error code (`ERR-XXX-YYY`), detailed category summary, runtime execution context, and actionable resolution steps.

---

## Error Categories Overview

| Code Prefix | Domain Category | Module / Subsystem |
| :--- | :--- | :--- |
| **`ERR-SYS`** | Unclassified Internal Failure | `aurorachess.errors` |
| **`ERR-CFG`** | Configuration | `aurorachess.config` |
| **`ERR-DEV`** | Hardware & Compute Device | `aurorachess.config.device`, `aurorachess.utils.affinity` |
| **`ERR-ENV`** | Board & Move Environment | `aurorachess.environment` |
| **`ERR-MDL`** | Model Architecture & Tensors | `aurorachess.model` |
| **`ERR-MCT`** | Monte Carlo Tree Search | `aurorachess.mcts` |
| **`ERR-BUF`** | Replay Buffer & Self-Play | `aurorachess.self_play` |
| **`ERR-CKP`** | Checkpoints & Model Lineage | `aurorachess.checkpoints` |
| **`ERR-TRN`** | Training Loop & Mentorship | `aurorachess.training` |
| **`ERR-INF`** | Inference & UCI Engine | `aurorachess.inference` |
| **`ERR-EVL`** | Evaluation & Elo Benchmarking | `aurorachess.evaluation` |
| **`ERR-DIS`** | Distributed Training Protocol | `aurorachess.distributed` |
| **`ERR-CLI`** | CLI & Interactive GUI | `aurorachess.cli` |

---

## Detailed Error Code Directory

### Internal System Errors (`ERR-SYS-xxx`)

#### `ERR-SYS-000`: Unclassified Internal Failure
- **Summary**: The abstract `AuroraChessError` base was instantiated without a more specific subsystem code.
- **Triggers**: A caller raises the base exception directly rather than selecting a structured subsystem subclass or explicit code.
- **Resolution**: Treat this as a developer error, preserve the complete diagnostic context, and replace the call site with the appropriate documented subsystem code.

### Configuration Errors (`ERR-CFG-xxx`)

#### `ERR-CFG-001`: Invalid Model Architecture Configuration
- **Summary**: A parameter in `ModelConfig` is negative, zero, or structurally incompatible.
- **Triggers**: Instantiating or validating `ModelConfig` with invalid `num_blocks`, `num_channels`, `input_planes`, `policy_output_size`, or hidden dimensions.
- **Resolution**: Verify settings in `config.yaml` or python instantiation to ensure all neural network layer dimensions are positive integers.

#### `ERR-CFG-002`: Invalid MCTS Search Configuration
- **Summary**: MCTS parameters such as `depth`, `num_simulations`, `c_puct`, or Dirichlet noise settings are out of valid bounds.
- **Triggers**: Setting `depth <= 0`, `num_simulations <= 0`, `c_puct <= 0`, or `dirichlet_epsilon` outside `[0.0, 1.0]`.
- **Resolution**: Check `mcts` parameters in `config.yaml` and set valid positive numeric values.

#### `ERR-CFG-003`: Invalid Training Configuration
- **Summary**: Hyperparameters for the training loop (e.g., `batch_size`, `learning_rate`, buffer bounds) are invalid.
- **Triggers**: `batch_size <= 0`, `learning_rate <= 0`, or `min_buffer_size > replay_buffer_size`.
- **Resolution**: Adjust `training` section in configuration files so `batch_size` and learning rates are positive, and `min_buffer_size <= replay_buffer_size`.

#### `ERR-CFG-004`: Configuration File Read / Write Error
- **Summary**: Failed to load, parse, or save YAML/JSON configuration files.
- **Triggers**: Missing config file path, syntax error in YAML/JSON, or filesystem permission error.
- **Resolution**: Confirm the configuration file path exists, is readable, and contains valid syntax.

#### `ERR-CFG-005`: Invalid Difficulty Level Configuration
- **Summary**: Difficulty `skill_level` is outside the allowed range of `0` to `20`.
- **Triggers**: Setting `skill_level < 0` or `skill_level > 20`.
- **Resolution**: Set `skill_level` to an integer between `0` (weakest / highest randomness) and `20` (full strength).

#### `ERR-CFG-006`: Unknown Variant or Invalid Variant Training Weights
- **Summary**: A requested built-in variant is not registered, or all configured `training.variant_weights` are zero or negative.
- **Triggers**: Supplying an unsupported `--variant` name outside an existing custom model directory, or an invalid all-variant sampling configuration.
- **Resolution**: Use a canonical registered variant or alias, and ensure at least one built-in training weight is positive.

---

### Hardware & Device Errors (`ERR-DEV-xxx`)

#### `ERR-DEV-001`: GPU / Compute Device Allocation Failure
- **Summary**: Explicitly requested GPU device (`cuda` or `rocm`) is unavailable in PyTorch or driver environment.
- **Triggers**: Specifying `device='cuda'` when PyTorch was compiled CPU-only or CUDA drivers are missing.
- **Resolution**: Verify CUDA/ROCm drivers using `nvidia-smi` or `rocm-smi`, or specify `device='cpu'` or `device='auto'`.

#### `ERR-DEV-002`: CPU Core Affinity / Thread Pinning Error
- **Summary**: Parsing or setting CPU core affinity specification failed.
- **Triggers**: Invalid core range format (e.g. `'0-abc'`), core index exceeding available CPU count, or `os.sched_setaffinity` failure.
- **Resolution**: Check `cpu_pin` configuration (e.g. `'auto'`, `'0-3'`, `'0,1,2'`) and ensure core numbers match available physical CPU threads.

---

### Board Environment Errors (`ERR-ENV-xxx`)

#### `ERR-ENV-001`: Move Encoding Error
- **Summary**: Failed to encode an Aurora `Move` into its registered AlphaZero policy index.
- **Triggers**: Null moves (dx=0, dy=0), invalid direction vectors, or illegal move geometry.
- **Resolution**: Ensure the move is legal for the given position before passing to `MoveEncoder.encode()`.

#### `ERR-ENV-002`: Policy Index Decoding Out of Bounds
- **Summary**: The policy index passed to `MoveEncoder.decode()` is outside `[0, 4672)`.
- **Triggers**: Passing negative policy indices or indices `>= 4672`.
- **Resolution**: Pass policy indices strictly in range `0 <= index < 4672`.

#### `ERR-ENV-003`: Board Tensor Encoding Error
- **Summary**: Failed to convert an Aurora `BoardState` into a neural network input tensor.
- **Triggers**: Passing `None` or corrupt board objects to `BoardEncoder.encode()`.
- **Resolution**: Verify `BoardState` validity and its registered variant before tensor encoding.

#### `ERR-ENV-004`: Illegal Move Execution Error
- **Summary**: Attempted to push an illegal move to the chess board environment.
- **Triggers**: Playing moves that do not adhere to chess rules or leave king in check.
- **Resolution**: Query `board.legal_moves` before applying moves to the board.

#### `ERR-ENV-005`: Variant Board / Encoder Mismatch
- **Summary**: A variant-specific encoder was given a board that lacks required state, such as Crazyhouse pockets.
- **Triggers**: Encoding a standard board with the Crazyhouse encoder or bypassing the central variant board factory.
- **Resolution**: Construct boards, encoders, and move encoders from the same registered variant.

---

### Model Architecture Errors (`ERR-MDL-xxx`)

#### `ERR-MDL-001`: Neural Network Input Shape Mismatch
- **Summary**: Tensor input shape does not match expected model input dimensions `(batch, 20, 8, 8)`.
- **Triggers**: Passing tensors with wrong number of dimensions, channels, or spatial dimensions.
- **Resolution**: Reshape input tensors to `(batch, 20, 8, 8)` using `BoardEncoder`.

#### `ERR-MDL-002`: Model Parameter Incompatibility
- **Summary**: Loaded weights state dictionary is incompatible with current network architecture.
- **Triggers**: Loading a checkpoint generated with different `num_blocks` or `num_channels`.
- **Resolution**: Ensure `ModelConfig` matches the architecture parameters recorded in the checkpoint metadata.

#### `ERR-MDL-003`: Numerical Instability (NaN / Inf) in Neural Network
- **Summary**: Model forward pass produced NaN or Inf values in policy logits or value evaluation.
- **Triggers**: Extreme parameter weights or invalid activation scaling during evaluation.
- **Resolution**: Check learning rate, gradient clipping settings, or reload from a previous valid checkpoint.

---

### MCTS Search Errors (`ERR-MCT-xxx`)

#### `ERR-MCT-001`: Uninitialized Search Neural Network
- **Summary**: Attempted MCTS expansion without attaching a valid neural network model.
- **Triggers**: Running `MCTS.search()` when `mcts.network` is `None`.
- **Resolution**: Pass a valid `ChessNetwork` model instance to MCTS before starting search.

#### `ERR-MCT-002`: Invalid Search Execution Limits
- **Summary**: MCTS received a non-positive depth or simulation limit, or a negative time limit.
- **Triggers**: Calling search with `depth <= 0`, `num_simulations <= 0`, or `time_limit < 0`.
- **Resolution**: Supply positive depth and simulation limits and a non-negative time budget. Terminal positions are handled without network inference.

#### `ERR-MCT-003`: Invalid Dirichlet Noise Parameters
- **Summary**: Dirichlet noise parameter `alpha <= 0` or mixing ratio `epsilon` outside `[0.0, 1.0]`.
- **Triggers**: Bad MCTS noise configuration during self-play root exploration.
- **Resolution**: Ensure `dirichlet_alpha > 0` and `0.0 <= dirichlet_epsilon <= 1.0`.

#### `ERR-MCT-004`: Invalid Virtual-Loss Reservation State
- **Summary**: Parallel leaf scheduling attempted to release a path that had no matching virtual-loss reservation.
- **Triggers**: An unbalanced reserve/release path in batched MCTS error handling or result application.
- **Resolution**: Preserve one release for every reserved leaf and inspect the batch failure path before resuming search.

---

### Replay Buffer Errors (`ERR-BUF-xxx`)

#### `ERR-BUF-001`: Replay Buffer Load / Save Persistence Failure
- **Summary**: Failed to save or load replay buffer data from disk.
- **Triggers**: Corrupted `.pt` buffer files, insufficient disk space, or permission denied.
- **Resolution**: Verify buffer storage directory permissions and disk space.

#### `ERR-BUF-002`: Replay Buffer Underflow / Insufficient Samples
- **Summary**: Requested sample mini-batch from a replay buffer with fewer samples than required.
- **Triggers**: Calling `sample()` before buffer reaches `min_buffer_size` or asking for `batch_size > buffer.size`.
- **Resolution**: Collect more self-play games to populate buffer above `min_buffer_size`.

#### `ERR-BUF-003`: Replay Buffer Sample Tensor Corruption
- **Summary**: Extracted training sample tensor shapes or types do not match expected specifications.
- **Triggers**: Loading corrupted historical sample files into buffer.
- **Resolution**: Clear buffer storage directory and generate clean self-play samples.

---

### Checkpoint & Lineage Errors (`ERR-CKP-xxx`)

#### `ERR-CKP-001`: Atomic Checkpoint Write Error
- **Summary**: Failed to save model checkpoint file atomically.
- **Triggers**: Disk full, permissions error, or torch serialisation failure during temporary write.
- **Resolution**: Ensure checkpoint directory is writable and sufficient disk space is available.

#### `ERR-CKP-002`: Checkpoint File Not Found
- **Summary**: The requested checkpoint file or generation number does not exist on disk.
- **Triggers**: Referencing a non-existent generation in `CheckpointManager.promote()` or `load()`.
- **Resolution**: Verify checkpoint file exists using `CheckpointManager.list_generations()`.

#### `ERR-CKP-003`: Corrupted Checkpoint File
- **Summary**: Checkpoint verification failed after loading file with `torch.load()`.
- **Triggers**: Truncated download, interrupted write, or invalid file format.
- **Resolution**: Delete corrupted checkpoint file and revert to previous valid generation.

#### `ERR-CKP-004`: Missing Mandatory Checkpoint State Keys
- **Summary**: Loaded checkpoint dictionary is missing required `'model_state_dict'` or `'model_state'`.
- **Triggers**: Loading arbitrary `.pt` files not formatted as AuroraChess checkpoints.
- **Resolution**: Save checkpoints exclusively using `CheckpointManager.save()`.

#### `ERR-CKP-005`: Symlink Promotion Failure
- **Summary**: Failed to update `best.pt` atomic symlink to promoted model generation.
- **Triggers**: Missing OS symlink support or filesystem permission restrictions.
- **Resolution**: Ensure administrative permissions or filesystem symlink support.

#### `ERR-CKP-006`: Checkpoint Schema or Architecture Incompatibility
- **Summary**: A checkpoint is valid data but cannot be interpreted by the requested model, variant, encoding, action codec, or value semantics.
- **Triggers**: Attempting to resume a Transformer run from an unversioned residual-CNN checkpoint, or loading a checkpoint whose recorded semantic identifiers differ from the active runtime.
- **Resolution**: Use a matching versioned checkpoint, start a new Transformer run, or perform an explicit offline distillation or supported data migration. Never reinterpret incompatible weights silently.

---

### Training & Mentorship Errors (`ERR-TRN-xxx`)

#### `ERR-TRN-001`: Training Loss Explosion / Divergence
- **Summary**: Backpropagation produced NaN or Infinity total loss value.
- **Triggers**: Excessively high learning rate, unclipped gradients, or corrupted batch targets.
- **Resolution**: Lower `learning_rate`, enable/reduce `max_grad_norm`, or verify loss weights.

#### `ERR-TRN-002`: Stockfish Mentor Executable Missing
- **Summary**: Specified Stockfish binary for mentorship training was not found or lacks execute permissions.
- **Triggers**: Invalid `stockfish_path` in `MentorConfig` when `mentor.enabled = True`.
- **Resolution**: Install Stockfish (`apt install stockfish`) or set valid binary path in config.

#### `ERR-TRN-003`: Stockfish Mentor Engine Analysis Timeout
- **Summary**: Stockfish engine process hung or failed to respond within time limits.
- **Triggers**: Process crash, insufficient CPU resources, or invalid engine options.
- **Resolution**: Increase `analysis_time_limit` or reduce thread count in `MentorConfig`.

#### `ERR-TRN-004`: PGN Parsing Error
- **Summary**: Failed to parse PGN file or string when extracting human training games.
- **Triggers**: Malformed PGN syntax, invalid move notation, or corrupted text encoding.
- **Resolution**: Validate PGN syntax and UTF-8 encoding before processing.

---

### Inference & UCI Errors (`ERR-INF-xxx`)

#### `ERR-INF-001`: Inference Engine Initialisation Failure
- **Summary**: InferenceEngine failed to initialise neural network weights or compute device.
- **Triggers**: Missing model checkpoint file at configured path or corrupted weights file.
- **Resolution**: Point `model_path` to a valid checkpoint file (e.g. `models/best.pt`).

#### `ERR-INF-002`: UCI Option Syntax or Value Error
- **Summary**: Received invalid option name, format, or value range in UCI `setoption` command.
- **Triggers**: UCI GUI passing out-of-range option values (e.g. `SkillLevel > 20`).
- **Resolution**: Configure UCI options within documented bounds (`SkillLevel`: 0-20, `Depth`: 1-100).

#### `ERR-INF-003`: Inference Evaluation on Terminal Position
- **Summary**: Called `evaluate_board()` or `get_best_move()` on a game-over position.
- **Triggers**: Running search after game has already finished.
- **Resolution**: Verify `not board.is_game_over()` before requesting move evaluation.

#### `ERR-INF-004`: Inference Queue Backpressure
- **Summary**: A bounded inference queue rejected a request because its configured capacity was reached.
- **Triggers**: Non-blocking submission to a full queue, or a blocking submission whose enqueue timeout elapsed.
- **Resolution**: Reduce producer concurrency, increase bounded queue capacity, or allow submissions to wait within a suitable deadline.

#### `ERR-INF-005`: Inference Request Deadline Exceeded
- **Summary**: A request's monotonic deadline elapsed before a usable inference result could be delivered.
- **Triggers**: Queue delay, batching delay, or evaluator latency exceeding the request budget.
- **Resolution**: Increase the request budget, lower batching delay, reduce workload, or use a faster runtime profile.

#### `ERR-INF-006`: Inference Batcher Closed
- **Summary**: The inference batcher is closed and cannot accept or retain the requested work.
- **Triggers**: Submitting after shutdown, or closing with cancellation while requests remain pending.
- **Resolution**: Submit only while the service is running, or construct a new batcher after a completed shutdown.

#### `ERR-INF-007`: Inference Evaluator Contract Violation
- **Summary**: The evaluator returned a result count different from its input request count.
- **Triggers**: A batch evaluator drops, duplicates, or reorders work without returning one result per request.
- **Resolution**: Repair the evaluator to return exactly one ordered result for each submitted payload.

---

### Evaluation & Elo Errors (`ERR-EVL-xxx`)

#### `ERR-EVL-001`: Stockfish Benchmarking Executable Missing
- **Summary**: Stockfish binary missing when attempting Elo benchmarking evaluation.
- **Triggers**: `stockfish_path` not found on system PATH during `BenchmarkEvaluator` runs.
- **Resolution**: Install Stockfish engine binary and ensure it is available on system PATH.

#### `ERR-EVL-002`: Model Evaluation Match Error
- **Summary**: Error occurred during challenger vs champion promotion match execution.
- **Triggers**: Model forward pass failure or search thread crash during evaluation.
- **Resolution**: Inspect match logs and check model stability on evaluation device.

#### `ERR-EVL-003`: Invalid Elo Calculation Parameters
- **Summary**: Attempted Elo estimation calculation with 0 played games.
- **Triggers**: Passing empty match results dictionary to Elo calculator.
- **Resolution**: Ensure evaluation match plays at least 1 game before computing Elo rating.

---

### Distributed Protocol Errors (`ERR-DIS-xxx`)

#### `ERR-DIS-001`: Distributed Worker Payload Serialisation Error
- **Summary**: Failed to serialise or deserialise message payload across distributed worker protocol.
- **Triggers**: Protocol buffer or message JSON serialisation failure.
- **Resolution**: Ensure worker and master processes use identical AuroraChess software versions.

#### `ERR-DIS-002`: Distributed Worker Communication Timeout
- **Summary**: Master node lost communication with distributed worker process.
- **Triggers**: Worker process crash, network partition, or unhandled worker exception.
- **Resolution**: Check network connectivity and inspect remote worker logs.

#### `ERR-DIS-003`: Distributed Worker Generator Missing
- **Summary**: A worker was asked to generate games without an attached self-play generator.
- **Triggers**: Constructing `LocalWorker` without a `game_generator` callback and calling `generate_games()`.
- **Resolution**: Attach a compatible self-play game generator before accepting work.

#### `ERR-DIS-004`: PyTorch Distributed Runtime Unavailable
- **Summary**: Distributed execution was enabled but the installed PyTorch runtime cannot initialise a process group.
- **Triggers**: `torch.distributed` is unavailable or the selected backend is unsupported by the runtime.
- **Resolution**: Install a distributed-capable PyTorch build, choose a supported backend, or disable distributed execution.

---

### CLI & Interactive GUI Errors (`ERR-CLI-xxx`)

#### `ERR-CLI-001`: CLI Command Line Argument Error
- **Summary**: Unrecognized command line command or invalid argument passed to `aurorachess` CLI.
- **Triggers**: Typing invalid CLI subcommand (e.g. `aurorachess invalid-cmd`).
- **Resolution**: Run `aurorachess --help` to list supported subcommands (`train`, `play`, `gui`, `uci`, `eval`).

#### `ERR-CLI-002`: Invalid Interactive Move Input
- **Summary**: User entered an invalid algebraic or coordinate move string in interactive CLI/GUI play.
- **Triggers**: Typing invalid SAN (e.g. `e9`) or illegal move (e.g. `e2e5` through pawn).
- **Resolution**: Enter valid moves in Standard Algebraic Notation (SAN) or UCI coordinate notation.

### Training reliability additions

#### `ERR-CKP-007`: Training Snapshot Integrity Failure

- **Cause**: A training manifest has an incompatible rank count or a checkpoint/replay snapshot does not match its recorded SHA-256 digest.
- **Resolution**: Restore the complete committed snapshot and resume with the original rank count. Older Transformer checkpoints without a manifest remain readable, with replay provenance marked unverified when absent.

#### `ERR-TRN-005`: Controller Teacher Validation Required

- **Cause**: Reinforcement mode was selected without a teacher-validated controller state in the resumable checkpoint.
- **Resolution**: Run teacher mode and pass the held-out controller validation before selecting reinforcement mode.

#### `ERR-INF-008`: External UCI Transaction Failure

- **Cause**: An external engine exits or exceeds its startup, readiness or search transaction deadline.
- **Resolution**: Inspect the external executable and timeout settings. The client terminates and reaps failed processes.

#### `ERR-DIS-005`: Distributed Phase Failure

- **Cause**: One rank fails a coordinated publication or controller-training operation.
- **Resolution**: Inspect the failing rank's log and restart from the last committed generation. Peer ranks receive the failure before entering another collective.
