from __future__ import annotations
"""Minimal standards-based PGN mainline parser and exporter."""

import re
from collections import OrderedDict
from typing import Iterator, Optional, TextIO

from aurorachess.rules.core import BLACK, WHITE, BoardState, Move, STARTING_FEN

_HEADER = re.compile(r'^\[([A-Za-z0-9_]+)\s+"((?:\\.|[^"\\])*)"\]\s*$')
_MOVE_NUMBER = re.compile(r"^\d+\.(?:\.\.)?$")
_NAG = re.compile(r"^\$\d+$")
_RESULTS = {"1-0", "0-1", "1/2-1/2", "*"}

class Headers(OrderedDict[str, str]):
	"""Ordered PGN tag pairs with conventional defaults."""

	def __init__(self) -> None:
		"""Initialise mandatory roster tags."""
		super().__init__((
			("Event", "?"), ("Site", "?"), ("Date", "????.??.??"),
			("Round", "?"), ("White", "?"), ("Black", "?"), ("Result", "*"),
		))

class GameNode:
	"""One node in a PGN mainline."""

	def __init__(self, parent: Optional[GameNode] = None, move: Optional[Move] = None) -> None:
		"""Initialise a mainline node."""
		self.parent = parent
		self.move = move
		self.variations: list[GameNode] = []

	def add_variation(self, move: Move) -> GameNode:
		"""Append and return one child variation."""
		child = GameNode(self, move)
		self.variations.append(child)
		return child

	def mainline(self) -> Iterator[GameNode]:
		"""Yield nodes along the first variation."""
		node: GameNode = self
		while node.variations:
			node = node.variations[0]
			yield node

	def mainline_moves(self) -> Iterator[Move]:
		"""Yield moves along the first variation."""
		for node in self.mainline():
			assert node.move is not None
			yield node.move

class Game(GameNode):
	"""A PGN game with headers and one supported mainline."""

	def __init__(self) -> None:
		"""Initialise an empty game."""
		super().__init__()
		self.headers = Headers()
		self._starting_board = BoardState()

	def setup(self, board: BoardState) -> None:
		"""Set the exact starting position and required PGN tags."""
		self._starting_board = board.copy(stack=False)
		variant_names = {"antichess": "Antichess", "atomic": "Atomic", "crazyhouse": "Crazyhouse", "3check": "Three-Check", "kingofthehill": "King of the Hill", "racingkings": "Racing Kings"}
		if board.uci_variant in variant_names or board.chess960:
			self.headers.setdefault("Variant", variant_names.get(board.uci_variant, "Chess960"))
		fen = board.fen(en_passant="fen", promoted=True)
		if fen != STARTING_FEN:
			self.headers["SetUp"] = "1"
			self.headers["FEN"] = fen
		else:
			self.headers.pop("SetUp", None)
			self.headers.pop("FEN", None)

	def board(self) -> BoardState:
		"""Return a copy of the starting board."""
		return self._starting_board.copy(stack=False)

	@classmethod
	def from_board(cls, board: BoardState) -> Game:
		"""Build a mainline game from retained board history."""
		game = cls()
		root = board.root()
		game.setup(root)
		node: GameNode = game
		for move in board.move_stack:
			node = node.add_variation(move)
		outcome = board.outcome(claim_draw=True)
		game.headers["Result"] = "*" if outcome is None else "1/2-1/2" if outcome.winner is None else "1-0" if outcome.winner == WHITE else "0-1"
		return game

	def accept(self, exporter: StringExporter) -> str:
		"""Export through the supplied string exporter."""
		return exporter.export(self)

	def __str__(self) -> str:
		"""Return a complete PGN string."""
		return StringExporter().export(self)

class StringExporter:
	"""Mainline-only PGN string exporter."""

	def __init__(self, headers: bool = True, variations: bool = False, comments: bool = False) -> None:
		"""Record supported export choices."""
		self.headers = headers
		self.variations = variations
		self.comments = comments

	def export(self, game: Game) -> str:
		"""Serialise headers and a legal SAN mainline."""
		lines: list[str] = []
		if self.headers:
			for key, value in game.headers.items():
				escaped = value.replace("\\", "\\\\").replace('"', '\\"')
				lines.append(f'[{key} "{escaped}"]')
			lines.append("")
		board = game.board()
		moves: list[str] = []
		for move in game.mainline_moves():
			if board.turn == WHITE:
				moves.append(f"{board.fullmove_number}.")
			elif not moves:
				moves.append(f"{board.fullmove_number}...")
			moves.append(board.san(move))
			board.push(move)
		moves.append(game.headers.get("Result", "*"))
		lines.append(" ".join(moves))
		return "\n".join(lines).rstrip() + "\n"

def _board_for_headers(headers: Headers) -> BoardState:
	"""Construct a registered variant board from PGN headers."""
	variant = headers.get("Variant", "Standard").strip().lower().replace(" ", "-")
	from aurorachess.rules import variants
	board_types = {
		"standard": BoardState,
		"chess": BoardState,
		"chess960": BoardState,
		"fischer-random": BoardState,
		"antichess": variants.AntichessBoard,
		"atomic": variants.AtomicBoard,
		"crazyhouse": variants.CrazyhouseBoard,
		"three-check": variants.ThreeCheckBoard,
		"3check": variants.ThreeCheckBoard,
		"king-of-the-hill": variants.KingOfTheHillBoard,
		"racing-kings": variants.RacingKingsBoard,
	}
	if variant not in board_types:
		raise ValueError(f"Unsupported PGN variant: {variant!r}.")
	board_type = board_types[variant]
	fen = headers.get("FEN")
	return board_type(fen, chess960=variant in {"chess960", "fischer-random"}) if fen else board_type(chess960=variant in {"chess960", "fischer-random"})

def _strip_movetext(text: str) -> str:
	"""Remove comments and recursive annotation variations without reading them."""
	output: list[str] = []
	depth = 0
	brace = False
	semicolon = False
	for character in text:
		if semicolon:
			semicolon = character != "\n"
		elif brace:
			brace = character != "}"
		elif character == "{":
			brace = True
			output.append(" ")
		elif character == ";":
			semicolon = True
			output.append(" ")
		elif character == "(":
			depth += 1
			output.append(" ")
		elif character == ")":
			depth = max(0, depth - 1)
		elif depth == 0:
			output.append(character)
	return "".join(output)

class _MovetextState:
	"""Track comments and variations incrementally while locating a game result."""

	def __init__(self) -> None:
		self.brace = False
		self.depth = 0
		self.semicolon = False
		self.token = ""

	def result_end(self, text: str) -> Optional[int]:
		"""Return the end of a mainline result token, retaining lexical state."""
		for index, character in enumerate(text):
			if self.semicolon:
				self.semicolon = character != "\n"
				continue
			if self.brace:
				self.brace = character != "}"
				continue
			if character.isspace() or character in "{}();":
				if self.depth == 0 and self.token in _RESULTS:
					self.token = ""
					return index
				self.token = ""
				if character == "{":
					self.brace = True
				elif character == ";":
					self.semicolon = True
				elif character == "(":
					self.depth += 1
				elif character == ")":
					self.depth = max(0, self.depth - 1)
			elif self.depth == 0:
				self.token += character
		if self.depth == 0 and not self.brace and self.token in _RESULTS:
			self.token = ""
			return len(text)
		return None

def read_game(handle: TextIO) -> Optional[Game]:
	"""Read one PGN game from a text stream, leaving later games unread."""
	headers = Headers()
	seen_header = False
	movetext_lines: list[str] = []
	scanner = _MovetextState()
	while True:
		position = handle.tell() if hasattr(handle, "tell") else None
		line = handle.readline()
		if not line:
			break
		stripped = line.strip()
		match = _HEADER.match(stripped) if not scanner.brace and scanner.depth == 0 else None
		if match and not movetext_lines:
			seen_header = True
			headers[match.group(1)] = re.sub(r'\\(["\\])', r'\1', match.group(2))
			continue
		if not stripped and not seen_header and not movetext_lines:
			continue
		if match and movetext_lines and position is not None and hasattr(handle, "seek"):
			handle.seek(position)
			break
		if stripped:
			end = scanner.result_end(line)
			movetext_lines.append(line if end is None else line[:end])
			if end is not None:
				if position is not None and hasattr(handle, "seek"):
					handle.seek(position)
					handle.read(end)
				break
	if not seen_header and not movetext_lines:
		return None
	game = Game()
	game.headers = headers
	board = _board_for_headers(headers)
	game.setup(board)
	node: GameNode = game
	result = headers.get("Result", "*")
	for token in _strip_movetext("".join(movetext_lines)).split():
		if token in _RESULTS:
			result = token
			break
		if _MOVE_NUMBER.match(token) or _NAG.match(token) or token == "...":
			continue
		if "." in token and token.split(".", 1)[0].isdigit():
			token = token.rsplit(".", 1)[-1]
			if not token:
				continue
		move = board.parse_san(token)
		node = node.add_variation(move)
		board.push(move)
	game.headers["Result"] = result
	return game

__all__ = ["Game", "GameNode", "Headers", "StringExporter", "read_game"]
