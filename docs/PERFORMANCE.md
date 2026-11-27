# AuroraChess Performance and Hardware Validation

Use the production benchmark paths:

```bash
venv/bin/aurorachess benchmark --model /path/to/checkpoint.pt --device cpu
venv/bin/aurorachess benchmark --model /path/to/checkpoint.pt --device cuda
venv/bin/aurorachess benchmark --model /path/to/checkpoint.pt --device rocm
venv/bin/aurorachess benchmark --optimise
```

Record backend, device, driver and runtime, precision, SDPA kernel, AMP policy, batch profile, full configuration and checkpoint SHA-256. Measure forward inference, bounded controller/MCTS loops, self-play, training, peak memory and clocked matches after warm-up with repeated trials.

`benchmark --optimise` writes only the selected self-play and gradient batch settings. Review its configuration diff. A faster profile cannot replace the paired playing-strength, clock-forfeit and compute-efficiency promotion gates.

CPU results do not establish CUDA or ROCm performance. CUDA and ROCm evidence must be collected on actual target machines. Missing accelerator hardware is an expected skip during development, but it remains a release blocker rather than proof of compatibility.

Bounded development smoke reports live under `docs/validation/`. They document implementation checks and their limitations; they are not substitutes for the release benchmark matrix. The first current-schema report is `docs/validation/2026-08-27-rtx3050-smoke.md`.
