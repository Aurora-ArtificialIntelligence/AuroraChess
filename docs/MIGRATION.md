# AuroraChess Migration

## Current strict contracts

| Boundary | Identifier |
| :--- | :--- |
| Board rules | `aurora.rules.v1` |
| Architecture | `aurora_spatial_transformer.v2.control` |
| Position and control tokens | `aurora.tokens.v3.control` |
| Action codec | `aurora.az73.v1` |
| Value semantics | `side_to_move_outcome.v1` |
| Checkpoint | schema 3 |
| Replay | schema 4 |
| Controller trace | `aurora.controller-trace.v1` |

Earlier residual and Transformer checkpoints do not contain the integrated control token and heads. They must not be partially loaded, reshaped or treated as resumable training state. Start a new lineage or use an offline teacher process that writes new-format targets.

Earlier replay lacks the complete current board and control contract and cannot resume training. Where source material is semantically exact, re-import completed PGN mainlines or convert policy/value records through an explicit audited converter. Controller targets always remain in their separate trace store.

Action indices are unchanged where their meanings are exact, including ordinary promotions, Chess960 king-to-rook castling, Antichess king promotions and Crazyhouse drops. Stable indices do not imply that old position tensors, variant state, clock state or value labels are current.

Incompatible artefacts fail closed with structured migration guidance. Keep them outside a new checkpoint or replay directory so restart cannot select them accidentally.
