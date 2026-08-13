# WillowChess Variant Support

WillowChess uses the Lichess rulesets implemented by `python-chess`. The canonical identifiers below are defined once in `willowchess/variants.py`; aliases are accepted at the CLI and resolve to these identifiers. Each built-in model owns its checkpoint, metadata, and replay-buffer state.

| Canonical name | Aliases | Initial position and rules | Win and draw handling | Model adaptation |
| --- | --- | --- | --- | --- |
| `standard` | `chess`, `classical` | Orthodox FIDE chess from the normal initial position. | Checkmate wins; orthodox draws, including claimed draws, are respected. | 20 planes, 4672 actions. |
| `chess960` | `960`, `frc`, `fischer-random` | One of 960 random, symmetric home-rank arrangements: bishops begin on opposite colours and the king begins between the rooks. Standard piece movement applies. Castling finishes with king on c/g and rook on d/f, with Chess960 path restrictions. | Orthodox win and draw conditions. | 20 planes, 4672 actions; a fresh legal Chess960 start is sampled per game. |
| `antichess` | `anti`, `giveaway` | Normal setup; captures are compulsory. Kings are non-royal, cannot castle, and pawns may promote to kings. | A player wins by losing every piece or by having no legal move; standard check/checkmate concepts do not apply. | 20 planes, 4864 actions. The extra 192 actions represent the legal king promotions that the usual AlphaZero mapping does not encode. |
| `atomic` | `atom` | Normal setup and orthodox movement. Every capture removes both involved pieces and non-pawn pieces in adjacent squares; a capture that explodes the moving side's king is illegal. Adjacent kings are permitted because they cannot capture each other. | Exploding the opposing king wins immediately; orthodox checkmate also wins. Variant board logic handles stalemate and draws. | 20 planes, 4672 actions. |
| `crazyhouse` | `zh`, `crazy-house` | Normal setup. Captured pieces change colour and enter the capturer's pocket. A turn may instead drop a pocket piece onto an empty square; pawns cannot drop on ranks 1 or 8, and captured promoted pawns return as pawns. | Orthodox checkmate and draw conditions, with legal drops able to block checks and deliver mate. | 32 planes, 4992 actions: ten pocket-count planes, two promoted-piece provenance planes, and 320 piece-drop actions. |
| `three-check` | `3check`, `3-check`, `threecheck` | Normal setup and FIDE legal moves. A double check counts as one check event. | The third legal check wins; checkmate also wins; normal draws remain available. | 22 planes, 4672 actions; two planes expose checks delivered by each side. |
| `king-of-the-hill` | `koth`, `kingofthehill` | Normal setup and all FIDE movement and legality rules. | A legal king move to d4, d5, e4, or e5 wins immediately; checkmate and normal draws also apply. | 20 planes, 4672 actions. |
| `racing-kings` | `race`, `racing`, `racingkings` | The fixed two-rank, pawnless Racing Kings setup. Pieces otherwise move and capture normally, but giving check or moving into check is forbidden. | First king to rank 8 wins, except Black drawing by reaching rank 8 on its immediate reply to White's arrival. | 20 planes, 4672 actions. |

## Storage and training

The default model root is `~/WillowChess/models/`. Standard resolves to `~/WillowChess/models/standard/`; other built-ins resolve to `~/WillowChess/models/variants/<canonical-name>/`; user models resolve only after built-ins to `~/WillowChess/models/custom/<name>/`. `willowchess train --variant all` schedules only built-ins and uses the central registry weights (or `training.variant_weights` in configuration). The default weights are deliberately descending in priority order and give Standard a majority.

Stockfish mentorship and the challenger evaluation/promotion match are instantiated only for Standard and Chess960. All other variants explicitly bypass them regardless of `config.yaml`; this avoids accidentally treating Stockfish as a fairy-chess engine.

Custom models never self-play. Run `willowchess train --variant my-model --games-folder /path/to/pgns`; completed PGNs are converted to supervised policy/value samples and trained in `~/WillowChess/models/custom/my-model/`.

The rule descriptions above were verified against Lichess: [Chess960](https://lichess.org/variant/chess960), [Antichess](https://lichess.org/variant/antichess), [Atomic](https://lichess.org/variant/atomic), [Crazyhouse](https://lichess.org/variant/crazyhouse), [Three-Check](https://lichess.org/variant/threeCheck), [King of the Hill](https://lichess.org/variant/kingOfTheHill), and [Racing Kings](https://lichess.org/variant/racingKings).
