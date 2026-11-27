# Reliability and training-efficiency validation

This work preserves the existing Transformer architecture, action indices, policy/value target semantics, variants and commands. Existing working-tree changes were retained.

## Implemented behaviour

- Atomic king safety permits all 26 legal moves in the reported position, rejects self-explosions and permits immediate opposing-king explosions. Variant finish rules suppress further legal moves without recursive outcome checks.
- Repetition identity includes en passant only when legally available. Counts are maintained during push/pop. Immutable history snapshots can be shared between isolated board copies, and cached historical move features match reconstructed features across all eight variants.
- PGN imports preserve Unicode and quote/backslash escapes, respect comments and variations, retain subsequent games on the same line, reject unsupported variants, and preserve variant identity on export.
- Replay policies remain sparse in memory and on disk. Sampling densifies only the selected mini-batch. Accelerator transfers reuse mini-batch-sized pinned buffers, with a CUDA event preventing reuse before an asynchronous copy completes.
- Self-play reports completed games immediately while preserving returned record order. Callback signatures are inspected once, and exceptions raised inside callbacks propagate.
- Training checkpoints explicitly record completed and next generations, per-rank RNG streams, optimiser/scheduler state and accepted controller state. Fresh seeding precedes model creation; resumed RNG streams are restored afterwards.
- Each committed generation has an atomically replaced manifest naming immutable, hashed candidate, champion and rank-local replay snapshots. The untrained generation-zero boundary is also protected. A failed publication cannot replace the training state selected by the preceding manifest.
- Both runners share signal handling and resource cleanup. Disabled distributed mode assigns every game locally. Rank zero chooses variants and publishes model artefacts. Scheduler transactions and isolated per-variant RNG streams survive restart. Reinitialised process groups use distinct rendezvous keys.
- External UCI clients bound startup, readiness, search, command writes and shutdown. Stalled or terminated engines produce `ERR-INF-008` and are reaped. Response storage is bounded even for engines emitting endless output.

## Controller training

`training.controller_training_mode`:

- What it does: enables a separate, bounded controller phase after policy/value training.
- Accepted values: `"off"`, `"teacher"`, `"reinforcement"`.
- Default: `"off"`.

Teacher mode copies the candidate and updates only `control_head`. It records separate JSONL traces, optimiser state, RNG state and controller checkpoints. Promotion requires unchanged ordinary policy/value outputs and agreement with a higher-budget search on held-out positions within the deadline. Model modes and gradient flags are restored after updates.

Reinforcement mode requires teacher-validated state in the committed training checkpoint. It stores the categorical decisions actually sampled during search and their contexts. Its initial rewards use teacher agreement, consumed compute and deadline failures; they do not modify policy/value targets. These are bounded search refinements, not evidence of improved game strength. Controller optimiser/RNG state is restored from the main committed checkpoint, so orphan controller files cannot alter restart behaviour.

The remaining controller options bound positions, simulation budgets, optimiser steps, phase duration and per-search duration. Defaults are eight positions, budgets `[4, 16, 64]`, eight supervised updates, 30 seconds per phase and one second per search. Reinforcement uses one update per sampled batch to avoid repeatedly treating stale observations as on-policy decisions. Individual tensor operations remain non-preemptible.

Examples:

```yaml
training:
  controller_training_mode: "teacher"
  controller_positions_per_generation: 8
  controller_teacher_budgets: [4, 16, 64]
  controller_training_steps: 8
  controller_phase_seconds: 30.0
  controller_search_seconds: 1.0
```

## Compatibility and storage

Current schema-3 Transformer checkpoints without the new training metadata remain readable. Completed candidates resume at the following generation; initial untrained champions remain at generation 1. Historical distributed checkpoints cannot recover RNG streams that were never saved; non-primary ranks retain their seeded streams and log that limitation. Incompatible legacy CNN checkpoints still fail closed, and loading remains weights-only with the existing `TorchVersion` allowlist.

Replay files without rules provenance load as `unverified`; they are not relabelled as corrected data. Freshly generated buffers record `aurora.rules.2026-09-09`. Acceptance benchmarks use fresh buffers. Schema validation remains mandatory even when file hashes match.

A resumable boundary is now saved every completed generation. `checkpoint_interval` remains accepted for configuration compatibility. Snapshots are retained rather than deleting existing artefacts automatically, which increases disk use. Keep the manifest and all of its referenced files together when archiving or restoring a run. Resume requires the original distributed rank count. The cosine schedule advances per optimiser update.

## Verification and scope

Final software gates: **331 tests passed** in 87.43 seconds, mypy passed across 70 source files, compilation and `git diff --check` passed, and the built wheel installed into an isolated directory and passed a native UCI handshake/readiness/legal-move smoke test. The unrestricted test run exercised CUDA; sandbox-only runs cannot see that device.

See the accompanying JSON files for all measured trials. Checks include CPU uninterrupted/resumed parameter equivalence, corrupted and interrupted publications, fresh-process and same-process two-rank restart, differing Standard/Atomic schedules, matching rank model digests, rank-zero-only writes, CUDA staging reuse, PGN edge cases, sparse replay persistence and stalled UCI cleanup. The final distributed log session `20260910T223446.575033Z-19634-a13f28a4` finishes with `training.generation_completed` event 115, following evaluation event 114. Both ranks report model digest `37be8361b53e5ddf84745bbd6253573f43bd058d6d6d969f508a9cf42f867b78`; only rank zero records shared writes, and neither rank logs a warning or error. The optional development oracle matched legal move sets over 3,342 positions across eight variants. This is sampled parity, not exhaustive rules certification.

The benchmark uses an intentionally small untrained model: one block, eight channels, four games of at most four plies and four optimiser updates. Each setting receives three warm-ups and five measured trials from the same initial model digest. Concurrent games, leaf batches and gradient batches are varied independently. Generation timing includes persistence and defers promotion matches. CPU trials use one thread. CUDA trials use an NVIDIA GeForce RTX 3050 Laptop GPU with PyTorch 2.13.0+cu130. Tiny CPU-bound workloads do not represent full-model accelerator throughput.

For 100,000 Standard positions, a dense float32 policy cache requires 1,868,800,000 bytes. Sparse policy tensors with exactly 20 non-zero moves per position require 24,000,000 bytes, before Python-container and board-feature costs. This is a storage calculation, not a measured 100,000-position training run.

Host peak memory is a process-wide high-water mark, including PyTorch and all trials. CUDA peak memory covers allocated tensors rather than all driver memory. History microbenchmarks compare retrieving the eight cached move-feature tuples with reconstructing those same tuples; they do not measure complete position encoding or a whole generation.

No batch defaults were changed based on these small-model measurements. ROCm, multi-GPU accelerator training, long-running large-buffer behaviour, and paired colour-swapped strength/clock-forfeit acceptance remain separate hardware and playing-strength gates. Controller mode remains off by default.

## Measured batch sweeps

Medians of five trials after three warm-ups. These measurements compare batch settings on the corrected implementation; they are not a before/after comparison with the previous agent’s working tree.

| Device | Setting | Positions/s | Gradient steps/s | Generation seconds | Peak device MiB |
| :--- | :--- | ---: | ---: | ---: | ---: |
| CPU | baseline | 22.65 | 201.58 | 0.748 | 0.00 |
| CPU | concurrent-2 | 25.23 | 211.66 | 0.674 | 0.00 |
| CPU | concurrent-4 | 26.90 | 204.45 | 0.635 | 0.00 |
| CPU | leaves-2 | 29.40 | 202.50 | 0.586 | 0.00 |
| CPU | leaves-4 | 37.11 | 209.35 | 0.472 | 0.00 |
| CPU | gradients-4 | 22.81 | 191.57 | 0.744 | 0.00 |
| CPU | gradients-8 | 22.57 | 179.48 | 0.751 | 0.00 |
| CUDA | baseline | 19.84 | 140.48 | 0.859 | 16.90 |
| CUDA | concurrent-2 | 23.00 | 137.18 | 0.751 | 16.90 |
| CUDA | concurrent-4 | 25.67 | 141.47 | 0.677 | 16.90 |
| CUDA | leaves-2 | 25.91 | 136.25 | 0.675 | 16.90 |
| CUDA | leaves-4 | 33.20 | 130.69 | 0.537 | 16.90 |
| CUDA | gradients-4 | 19.61 | 128.80 | 0.873 | 17.21 |
| CUDA | gradients-8 | 19.69 | 139.16 | 0.865 | 17.83 |

Full configurations, individual trials, initial model digests and batch-utilisation measurements are retained in [CPU results](reliability-cpu-benchmark.json) and [CUDA results](reliability-cuda-benchmark.json).

## Reproduction

```bash
venv/bin/pytest -q
venv/bin/mypy aurorachess
venv/bin/python scripts/smoke_uci.py
venv/bin/python scripts/check_rules_parity.py
venv/bin/python scripts/benchmark_reliability.py
AURORA_BENCH_DEVICE=cuda venv/bin/python scripts/benchmark_reliability.py
AURORA_LIFECYCLE_ROOT=/tmp/aurora-lifecycle venv/bin/python -m torch.distributed.run --standalone --nproc_per_node=2 tests/ddp_lifecycle_worker.py
AURORA_LIFECYCLE_ROOT=/tmp/aurora-lifecycle AURORA_LIFECYCLE_ITERATION=1 venv/bin/python -m torch.distributed.run --standalone --nproc_per_node=2 tests/ddp_lifecycle_worker.py
```

Use a new lifecycle output directory for an independent run. The rules oracle requires the optional `rules-check` extra and is absent from runtime dependencies. Local sockets are required for distributed tests; this environment also hides CUDA inside its restricted sandbox.

CI runs tests, mypy, a wheel build, an isolated package installation, a native UCI smoke test and the distributed lifecycle checks. Scheduled jobs run rules parity separately. Hardware jobs require matching pre-provisioned CUDA/ROCm Python installations on labelled self-hosted runners and `ENABLE_HARDWARE_GATES=true`; their existence does not establish that those hardware gates have passed.
