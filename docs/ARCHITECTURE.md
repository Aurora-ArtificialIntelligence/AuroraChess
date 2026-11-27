# AuroraChess Architecture

## Runtime flow

AuroraChess separates rules, neural evaluation, search, data production and training.

```text
aurorachess.rules BoardState
          |
PositionEncoder + SearchControlContext
          |
74-token spatial Transformer
          |
policy + value + controller heads
          |
bounded MCTS controller loop
```

`aurorachess.rules.v1` owns legal moves, reversible mutation, attacks, outcomes, repetition, FEN/X-FEN, UCI moves, SAN, PGN mainlines and external UCI-process communication. `aurorachess.variants` is the only registry for the eight supported rulesets and their model shapes.

## Model and search control

`aurora_spatial_transformer.v2.control` consumes `aurora.tokens.v3.control`: one state token, one live control token, 64 square tokens and eight history tokens. Rank/file rotary geometry applies to square tokens. Policy actions remain `aurora.az73.v1`, and values remain bounded side-to-move outcomes.

The control token encodes normalised clocks, increment, moves to go, elapsed search, recent inference and MCTS latency, batch capacity, root visits and entropy, policy/value uncertainty, legal-move count and search progress. Its heads produce:

- continue, stop or direct-policy selection;
- the next bounded MCTS batch bucket;
- an exploration scaling bucket;
- clock fraction and confidence;
- conditional-premove confidence.

After each bounded batch, MCTS refreshes the context and asks the same Transformer how to continue. Protocol reserve, hard deadline, cancellation, legal-move validation and maximum simulations remain non-learned safeguards. UCI does not execute premoves. After Aurora's primary move has been played, terminal play starts a low-priority background session that proposes a response for every legal next opponent reply it can process. Completed alternatives are published atomically without a numeric reply cap, speculative MCTS state remains separate from primary search diagnostics, and an exact response executes only after its named reply occurs and legality is rechecked.

## Persistence and training

Checkpoint schema 3 requires the integrated-controller architecture and strict lineage. Replay schema 4 stores policy/value data only. Controller supervision uses separate `aurora.controller-trace.v1` JSONL files, so control targets cannot alter policy/value target semantics accidentally.

Single-node distributed training is activated by `distributed.enabled` under `torchrun`. Ranks receive deterministic seeds and self-play slots, persist local replay shards, synchronise gradients, and reduce metrics. Rank zero alone merges validated generation shards, evaluates, promotes, checkpoints and publishes immutable champion snapshots. Multi-machine protocols are foundations, not a supported runtime product.

## Release evidence

CPU unit, integration, type and two-process Gloo tests are necessary but insufficient. A release also requires CUDA and ROCm forward, MCTS, self-play, training, memory, SDPA, AMP and clocked-match evidence with complete configuration and checkpoint digest, plus paired playing-strength and time-forfeit gates.
