# AuroraChess Feature Preservation Matrix

| Capability | Current implementation | Release evidence |
| :--- | :--- | :--- |
| Standard and Chess960 | `aurorachess.rules` with exact rook entitlements | unit, perft, notation and paired-match gates |
| Antichess | compulsory captures and king promotions | specification tests and Fairy-Stockfish QA |
| Atomic | explosions and king terminal rules | specification tests and Fairy-Stockfish QA |
| Crazyhouse | pockets, drops and promoted provenance | specification tests and Fairy-Stockfish QA |
| Three-Check | persistent checks-remaining counters | specification tests and Fairy-Stockfish QA |
| King of the Hill | centre-square king victory | specification tests and Fairy-Stockfish QA |
| Racing Kings | fixed array, no-check moves and reply rule | specification tests and Fairy-Stockfish QA |
| Policy/value learning | preserved target semantics and action indices | replay round trips and strength gates |
| Learned computation | integrated controller heads and separate traces | clock, deadline, trace and efficiency tests |
| Terminal premove | unbounded next-reply alternatives planned during the opponent's turn | conditional-premove lifecycle and legality tests |
| UCI | clocks, cancellation, pondering and one bestmove | transcript and deadline tests; no premove |
| Single-node DDP | rank slots, local shards, synced gradients, rank-zero publication | two-process Gloo plus target accelerator smoke |

No public release is complete until the full eight-variant matrix, type and test gates, target CUDA and ROCm evidence, and paired playing-strength, clock-forfeit and compute-efficiency gates all pass.
