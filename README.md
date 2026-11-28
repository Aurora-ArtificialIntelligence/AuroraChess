# AuroraChess

======================================================================
AuroraChess is an AlphaZero-style Chess Engine in PyTorch by Aurora AI
======================================================================

AuroraChess combines a chess-specialised spatial Transformer with Monte Carlo Tree Search (MCTS). It can generate self-play games, train and promote models, play in a terminal, analyse positions, and serve chess GUIs through the Universal Chess Interface (UCI).

The current model and persistence contracts belong to the ground-up Transformer rewrite. They are deliberately versioned and are not weight-compatible with the former residual CNN. Useful play requires a trained, schema-compatible checkpoint.

## Architecture

`ChessNetwork` is the public model API for `aurora_spatial_transformer.v2.control`.

- The production position encoding, `aurora.tokens.v3.control`, contains 74 tokens: one state token, one live search-control token, 64 square tokens, and eight recent-ply history tokens.
- Structured state retains side to move, variant, clocks, repetition and draw claims, exact Chess960 castling-entitled rook squares, Crazyhouse pockets and promoted provenance, Three-Check counters, en passant, and move history without inventing unavailable history.
- The control token receives normalised clock, latency, accelerator-capacity, root-distribution, uncertainty and progress measurements. Integrated heads select continue, stop or direct policy, the next bounded MCTS batch, exploration scaling, clock fraction and conditional-premove confidence.
- Eight pre-normalised Transformer blocks are used by default, with width 256, eight attention heads, a 512-wide SwiGLU feed-forward path, and no dropout.
- Attention uses two-dimensional rank/file rotary geometry and PyTorch `scaled_dot_product_attention`. There is no required CUDA-only attention package.
- The policy head projects square tokens into the preserved `aurora.az73.v1` action layouts. Legal actions are masked by the chess environment.
- The value head returns a bounded `[-1, 1]` outcome from the side-to-move perspective. Analysis and UCI boundaries convert this to centipawns for display and protocol compatibility.

Production chess semantics are owned by `aurorachess.rules`. The independently authored subsystem provides reversible state, legal moves, attacks, outcomes, repetition, FEN/X-FEN, UCI moves, SAN, PGN mainlines and an external UCI-process client. No third-party Python board library is a runtime or package dependency.

A legacy `[batch, channels, 8, 8]` input adapter remains for controlled compatibility and migration. It is not the primary structured representation and cannot recover information that was never present in an old plane tensor.

Interactive `play`, `analyse`, and UCI searches use `InferenceEngine` and its bounded dynamic request batcher. Training self-play and challenger evaluation instead use direct, in-process `MCTS.search_many()` calls across active game slots. Gradient minibatches are a third, independent batching boundary. AuroraChess does not currently run a shared cross-process inference service.

## Supported variants

Each built-in variant has isolated model storage and the appropriate rules, position state, legal-action mask, and policy size.

| Variant | CLI name | Policy actions | Variant-specific state or actions |
| :--- | :--- | ---: | :--- |
| Standard | `standard` | 4,672 | Standard chess |
| Chess960 | `chess960` | 4,672 | Exact castling rights and rook locations |
| Antichess | `antichess` | 4,864 | Mandatory-capture rules and king promotions |
| Atomic | `atomic` | 4,672 | Atomic capture and king-safety rules |
| Crazyhouse | `crazyhouse` | 4,992 | Pockets, drops, and promoted-piece provenance |
| Three-Check | `three-check` | 4,672 | Checks remaining for both sides |
| King of the Hill | `king-of-the-hill` | 4,672 | Central-king win condition |
| Racing Kings | `racing-kings` | 4,672 | Racing Kings setup and win condition |

The registry also accepts documented aliases such as `960`, `3check`, `koth`, and `racingkings`. Use canonical names in scripts and configuration.

## Installation

AuroraChess requires Python 3.10 or newer. Its direct runtime dependencies are PyTorch 2.0 or newer and PyYAML 6.0 or newer.

```bash
git clone https://github.com/Aurora-ArtificialIntelligence/AuroraChess.git
cd AuroraChess
python3 -m venv venv
source venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -e .
```

For development:

```bash
python -m pip install -e ".[dev]"
```

### CPU, CUDA, and ROCm

Install the PyTorch build that matches the target system before installing AuroraChess. Use the official PyTorch installation selector for the required CPU, NVIDIA CUDA, or AMD ROCm wheel because supported driver and runtime versions change independently of AuroraChess.

| Requested device | Example | Notes |
| :--- | :--- | :--- |
| Automatic | `--device auto` | Selects an available CUDA or ROCm accelerator, otherwise CPU |
| CPU | `--device cpu` | Portable reference path |
| NVIDIA CUDA | `--device cuda` or `--device cuda:0` | Requires a CUDA-enabled PyTorch build and visible NVIDIA device |
| AMD ROCm | `--device rocm` or `--device rocm:0` | Requires a ROCm-enabled PyTorch build and visible AMD device |

PyTorch exposes ROCm tensors through its `cuda` device namespace internally. AuroraChess still reports the logical backend as `rocm`. An unavailable explicit accelerator request falls back to CPU when the caller permits fallback and records `[ERR-DEV-001]` in the session log, so check the reported backend rather than assuming the requested device was used.

CUDA and ROCm hardware were not available in the environment used for this rewrite. CPU behaviour and portable code paths were exercised, but CUDA kernels, ROCm kernels, mixed precision, memory use, throughput, and playing strength on accelerator hardware remain unvalidated.

## Command-line use

The installed entry points are `aurorachess` and `aurorachess-uci`. Run `aurorachess --help` or `aurorachess <command> --help` for the parser's complete current interface. Global logging flags must precede the subcommand:

```bash
aurorachess --log-level DEBUG --console-log-level WARNING info
```

The current subcommands are `train`, `play`, `uci`, `analyse`, `evaluate`, `info`, and `benchmark`.

### Training and self-play

Self-play is an integrated phase of `train`; there is no separate self-play CLI command. One generation produces games, adds samples to the replay buffer, trains the challenger, performs a promotion match when due, and checkpoints compatible state.

```bash
# Run ten Standard generations on CPU.
aurorachess train --generations 10 --config config.yaml --device cpu

# Train one variant with its isolated model and replay data.
aurorachess train --generations 10 --variant crazyhouse --device auto

# Select among all eight built-in variants using configured weights.
aurorachess train --generations 100 --variant all --device cuda

# Train a named custom Standard-chess model from completed PGNs.
aurorachess train --variant opening-lab --games-folder ./games --generations 5
```

Omitting `--generations` runs until interrupted. `--checkpoint-dir` changes model storage, `--cpu-pin` (also `--pin-cores`) accepts values such as `auto`, `0-3`, or `0,1,2,3`, and `--quiet` replaces the live dashboard with plain output. `--games-folder` is valid only for one custom model, not `--variant all`.

### Terminal play and reasoning

```bash
aurorachess play \
  --variant chess960 \
  --colour black \
  --difficulty 20 \
  --depth 15 \
  --device auto \
  --reasoning final
```

If `--model` is omitted, AuroraChess resolves the selected variant's `best.pt`. Moves may be entered in SAN or UCI co-ordinate notation. The terminal can save the completed game as PGN.

The `--reasoning` modes are available in terminal play and position analysis:

| Mode | Behaviour |
| :--- | :--- |
| `off` | No natural-language search narration |
| `final` | One concise, evidence-backed retrospective after each engine move |
| `live` | Selected non-repetitive search thoughts, followed by the retrospective |

`--verbose` is retained in terminal play as a deprecated alias for `--reasoning live`. Move explanations draw on search comparisons and verified consequences from the lines examined. Detailed visits, priors, values, and provenance stay in DEBUG logs unless terminal play is explicitly started with `--diagnostics`.

Run `aurorachess play --show-pondering` to see up to three likely replies AuroraChess is preparing for during your turn, along with any changes to its planned responses. Pondering output is off by default and can be enabled independently of `--reasoning`.

### Position analysis

```bash
aurorachess analyse \
  "rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq e3 0 1" \
  --model ~/AuroraChess/models/standard/best.pt \
  --variant standard \
  --depth 15 \
  --simulations 400 \
  --reasoning final \
  --device cpu
```

`analyse` reports the board, evaluation, best move, and principal variation. It accepts `--variant` so variant FENs use the matching rules, encoder, and action space. Its `--reasoning` choices are `off`, `final`, and `live`.

### Model evaluation and information

```bash
aurorachess evaluate models/model-a.pt models/model-b.pt --variant standard --games 40 --device cuda
aurorachess info
aurorachess info --model models/model-a.pt
```

`evaluate` alternates colours in a head-to-head checkpoint match. It accepts `--variant`, `--games`, and `--device`; there is no current `--depth` flag. Both checkpoint paths are strict, except for the explicit test-only value `mock`. `info` reports runtime information and optionally inspects checkpoint metadata.

### UCI and time management

Start the protocol server with either entry point:

```bash
aurorachess uci
# or
aurorachess-uci
```

UCI stdout is reserved for protocol traffic. The server advertises these options:

| UCI option | Type and range | Purpose |
| :--- | :--- | :--- |
| `ModelPath` | string | Checkpoint path |
| `Variant` | combo | One of the eight canonical built-in variant names |
| `Depth` | spin, 1 to 100 | Search depth limit |
| `NumSimulations` | spin, 1 to 10,000 | MCTS simulation limit |
| `SkillLevel` | spin, 0 to 20 | Difficulty scaling |
| `Threads` | spin, 1 to 128 | CPU inference threads |
| `Ponder` | check | Advertises support for `go ponder` and `ponderhit` |

The UCI boundary parses `wtime`, `btime`, `winc`, `binc`, `movestogo`, and `movetime`. Non-learned code reserves protocol overhead and enforces a hard deadline and maximum compute ceiling. After each bounded MCTS batch, the Transformer control token decides whether and how to continue. Severe time pressure still selects a legal policy fallback. `go depth`, `go nodes`, `go searchmoves`, `go infinite`, `go ponder`, `ponderhit`, and `stop` are handled. A deferred search emits at most one `bestmove`.

After Aurora plays its primary move, terminal play uses the opponent's turn to prepare an unbounded set of next-reply conditional premoves. Every legal opponent reply remains eligible, completed responses are published progressively, and a response executes only after its exact reply occurs and legality is checked again. UCI remains premove-free because the protocol defines no premove command. UCI has no current `Device` option and uses automatic CUDA/ROCm/CPU selection, so confirm the resolved backend in the persistent log.

## Configuration

`config.yaml` is the annotated starting configuration. `aurorachess train --config PATH` accepts YAML or JSON.

| Section | Important settings |
| :--- | :--- |
| Top level | `device`, `checkpoint_dir`, and runtime data paths |
| `model` | `width`, `num_blocks`, `num_heads`, `ffn_hidden`, `dropout`, and the immutable architecture/schema identifiers |
| `mcts` | `depth`, `num_simulations`, `c_puct`, root noise, `leaf_batch_size`, and `deterministic` |
| `self_play` | maximum game length, random-position range, and concurrent `inference_batch_size` |
| `training` | gradient batch size, optimiser schedule, replay thresholds, games and steps per generation, AMP policy, and per-variant weights |
| `evaluation` | promotion match size, threshold, search budget, batch size, and evaluation interval |
| `mentor` | optional external Stockfish or Fairy-Stockfish executable paths and sampling limits |
| `distributed` | Single-node `torchrun` DDP backend, rank and rendezvous settings |

The default model is width 256 with eight blocks, eight requested heads, FFN width 512, and dropout 0. Smaller widths are supported when they are positive multiples of four; the model resolves a compatible attention-head divisor. The 74-token sequence and schema identifiers are compatibility contracts, not ordinary tuning parameters. Variant policy size is selected from the registry.

Value targets are bounded side-to-move outcomes. Centipawns are a presentation format and must not be written back into current replay data as raw targets.

## Schemas and migration

Current persisted artefacts identify their meaning explicitly:

| Boundary | Current contract |
| :--- | :--- |
| Board state | `aurora.rules.v1` |
| Architecture | `aurora_spatial_transformer.v2.control` |
| Position encoding | `aurora.tokens.v3.control` |
| Legacy position adapter | `aurora.planes.v1` |
| Action codec | `aurora.az73.v1` |
| Value semantics | `side_to_move_outcome.v1` |
| Checkpoint envelope | schema 3 |
| Replay file | schema 4 |
| Controller trace | `aurora.controller-trace.v1` |

Unversioned residual-CNN checkpoints cannot be reinterpreted as Transformer weights. There is no exact or automatic weight conversion. Start a new Transformer run or use an explicit offline teacher-distillation process, and keep old checkpoints outside a new run's checkpoint directory.

Action indices retain their previous meanings, including promotions, Chess960 castling moves, Antichess king promotions, and Crazyhouse drops. This preserves policy-target identity, but it does not make an old board tensor or centipawn value target current. Replay schema 4 stores structured position fields, sparse policy visits, bounded outcomes, and one stable variant identifier for the file. Controller traces remain separate from policy/value replay. Only semantically exact PGN and policy/value inputs may pass explicit converters.

Checkpoint schema 3 is also a lineage contract. Current files require the integrated controller architecture, a `candidate` or `champion` role, parent champion generation, exact model digest, stable variant metadata, and matching position, action, and value identifiers. Candidate and champion snapshots are immutable digest-named files; `best.pt` resolves only to a promoted champion. Compatible schema-3 Transformer checkpoints remain readable when the newer training-boundary metadata is absent. Older incompatible architecture or encoding schemas still fail with migration guidance.

Training now commits a hashed checkpoint/replay manifest at every completed generation, restores per-rank random streams and advances to the next generation on resume. Replay policies remain sparse until sampled. Optional controller training defaults to `"off"`; see [reliability behaviour, configuration and validation](docs/validation/RELIABILITY.md) for teacher/reinforcement modes, compatibility and the remaining acceptance gates.

## Performance tuning

Run a read-only benchmark against the intended model and device:

```bash
aurorachess benchmark --model ~/AuroraChess/models/standard/best.pt --device cpu
aurorachess benchmark --model ~/AuroraChess/models/standard/best.pt --device cuda
aurorachess benchmark --model ~/AuroraChess/models/standard/best.pt --device rocm
```

The benchmark reports encoding, model-forward, MCTS, and short self-play throughput across several batch widths. Results from the explicit `mock` model are useful for plumbing tests, not for model-strength or production-performance claims. Missing or incompatible checkpoints fail rather than falling back to random weights.

For target-hardware batch tuning, first set the top-level `device` in `config.yaml`, then run:

```bash
aurorachess benchmark --optimise
```

`--optimise` ignores its `--model` and `--device` flags. It reads `config.yaml`, profiles Standard self-play concurrency, measures supported gradient batch sizes, and updates `self_play.inference_batch_size` and `training.batch_size` when the run succeeds. It intentionally writes those two settings, so review the configuration diff afterwards. The sweep can take several minutes and waits for a keypress at the end when attached to an interactive terminal.

Tune on the actual machine after changing the model width, PyTorch build, driver, precision, power mode, or cooling. Record the checkpoint, variant, complete configuration, device backend, precision, warm-up, and repeated measurements. Throughput changes still require paired strength tests against the previous champion before replacing it.

No measured RTX, CUDA, or ROCm performance claim is made here. Accelerator validation remains required.

## Single-node distributed training

`aurorachess train` reads `distributed.enabled` and initialises PyTorch DistributedDataParallel under `torchrun`. Each rank receives deterministic rank-specific seeds and self-play slots, writes rank-local replay plus generation shards, participates in synchronised gradients, and reports reduced metrics. Rank zero alone evaluates, promotes, checkpoints, publishes immutable champion state, and merges validated shards at generation boundaries.

Launch one process per local device, for example `venv/bin/torchrun --standalone --nproc-per-node=2 venv/bin/aurorachess train --config config.yaml`. CPU uses Gloo; compatible NVIDIA and AMD PyTorch builds use NCCL/RCCL through the resolved backend. Multi-machine worker protocols remain foundations only and are not an advertised runtime feature.

## Diagnostics and tests

Each CLI or UCI session writes a human-readable log to `~/AuroraChess/logs/<session-id>.log`, with a `/tmp/aurorachess/logs` fallback when the home data directory is unavailable. Use global `--log-dir`, `--log-level`, and `--console-log-level` flags with `DEBUG`, `INFO`, `WARNING`, `ERROR`, or `CRITICAL`. UCI diagnostics remain out of protocol stdout.

```bash
venv/bin/python -m pytest
venv/bin/mypy aurorachess
```

## Licence and release status

AuroraChess is distributed under the source-available Aurora AI Official Licence for personal, non-commercial use. See `LICENSE.md`.

The production rules and notation core is independently authored inside AuroraChess. Release still requires the complete target-hardware and playing-strength evidence below; passing CPU tests alone is not a release claim.

Stockfish and Fairy-Stockfish are optional, user-supplied GPL executables used through separate external processes for mentor or evaluation work. They are not vendored, linked into the model, or required for ordinary self-play. Keep them external and review their distribution obligations before packaging either binary with AuroraChess.
