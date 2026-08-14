"""Main command-line interface entry point for WillowChess."""

from __future__ import annotations
import sys
import chess
import logging
import argparse
from pathlib import Path
from typing import Optional, Any
from willowchess.cli.gui import TerminalChessGUI
from willowchess.cli.display import BoardDisplay
from willowchess.logging import LoggingSession, configure_logging, log_event

logger = logging.getLogger(__name__)

def setup_logging(
	log_directory: str | Path | None = None,
	*,
	log_level: str = 'INFO',
	console_log_level: str = 'INFO',
	console_enabled: bool = True,
) -> LoggingSession:
	"""Configure persistent diagnostics for the CLI.

	Examples:
		setup_logging('logs', log_level='DEBUG')
	"""
	return configure_logging(
		log_directory,
		file_level=log_level,
		console_level=console_log_level,
		console_enabled=console_enabled,
		force=True,
	)

def load_engine(model_path: str, device: str, difficulty: int = 20, depth: int = 15,
				variant: str = "standard") -> Any:
	"""Lazy load the InferenceEngine to keep CLI startup fast."""
	try:
		from willowchess.inference.engine import InferenceEngine
		if not Path(model_path).exists() and model_path != "mock":
			print(f"[ERR-INF-001] InferenceWarning: Model file not found at {model_path}.")
			print("Running with untrained weights if initialisation continues.")
		return InferenceEngine(model_path=model_path, device=device, skill_level=difficulty, depth=depth, variant=variant)
	except ImportError as e:
		from willowchess.errors import CLIError
		err = CLIError(
			message="Could not import WillowChess InferenceEngine.",
			code="ERR-CLI-001",
			details=f"Import failed with exception: {e}",
			resolution="Ensure willowchess package is installed in your python environment.",
		)
		print(err)
		sys.exit(1)
	except Exception as e:
		from willowchess.errors import InferenceError
		err = InferenceError(
			message=f"Error initialising inference engine from model path '{model_path}'.",
			code="ERR-INF-001",
			details=f"Initialisation encountered exception: {e}",
			context={"model_path": model_path, "device": device, "difficulty": difficulty},
			resolution="Verify model file path and availability of requested compute device.",
		)
		print(err)
		sys.exit(1)

def handle_train(args: argparse.Namespace) -> None:
	"""Handle the 'train' command."""
	print("Starting WillowChess training pipeline...")
	try:
		from willowchess.training.pipeline import TrainingPipeline
		from willowchess.training.pipeline import AllVariantTrainingPipeline
		from willowchess.config import WillowChessConfig
		config = WillowChessConfig.load(args.config)
		verbose = not getattr(args, "quiet", False)
		if args.variant == "all":
			if args.games_folder:
				print("[ERR-CLI-002] --games-folder is only valid for one custom model, not --variant all.")
				return
			pipeline = AllVariantTrainingPipeline(config, args.checkpoint_dir, args.device, args.cpu_pin, verbose)
		else:
			pipeline = TrainingPipeline(
				config=config,
				checkpoint_dir=args.checkpoint_dir,
				device=args.device,
				cpu_pin=args.cpu_pin,
				verbose=verbose,
				variant=args.variant,
				games_folder=args.games_folder,
			)
		pipeline.run(num_generations=args.generations)
	except ImportError as e:
		print(f"Error: Training modules not available ({e}).")
		sys.exit(1)
	except KeyboardInterrupt:
		print("\nTraining interrupted by user.")

def handle_play(args: argparse.Namespace) -> None:
	"""Handle the 'play' command."""
	from willowchess.variants import ModelStore
	model_path = args.model or str(ModelStore().resolve(args.variant).best_checkpoint)
	engine = load_engine(model_path, args.device, args.difficulty, depth=getattr(args, 'depth', 15), variant=args.variant)
	display = BoardDisplay()
	verbose = getattr(args, 'verbose', False)
	gui = TerminalChessGUI(engine, display, verbose=verbose, variant=args.variant)
	player_colour = chess.WHITE if args.colour.lower() == 'white' else chess.BLACK
	try:
		gui.play(player_colour=player_colour, difficulty=args.difficulty, verbose=verbose)
	except KeyboardInterrupt:
		print("\nGame interrupted by user. Goodbye!")

def handle_uci(args: argparse.Namespace) -> None:
	"""Handle the 'uci' command."""
	try:
		from willowchess.inference.uci import UCIEngine
		engine = UCIEngine()
		engine.run()
	except ImportError as e:
		print(f"Error: UCI module not available ({e}).")
		sys.exit(1)

def handle_analyse(args: argparse.Namespace) -> None:
	"""Handle the 'analyse' command."""
	target_depth = getattr(args, 'depth', 15)
	engine = load_engine(args.model, args.device, depth=target_depth)
	if getattr(args, 'simulations', None) is not None:
		engine.mcts.config.num_simulations = args.simulations
	try:
		print(f"Analysing position: {args.fen}")
		board = chess.Board(args.fen)
		eval_result = engine.evaluate_board(board)
		display = BoardDisplay()
		print("\n" + display.render_board(board))
		print("\nAnalysis:")
		print(display.render_search_info(eval_result))
	except ValueError:
		print(f"Error: Invalid FEN string '{args.fen}'")
	except Exception as e:
		print(f"Analysis failed: {e}")

def handle_evaluate(args: argparse.Namespace) -> None:
	"""Handle the 'evaluate' command."""
	print(f"Evaluating {args.model1} vs {args.model2} over {args.games} games...")
	try:
		import torch
		from willowchess.config import EvaluationConfig, ModelConfig
		from willowchess.config.device import get_device_manager
		from willowchess.environment.board import BoardEncoder, MoveEncoder
		from willowchess.evaluation.evaluator import ModelEvaluator
		from willowchess.model.network import ChessNetwork
		device_mgr = get_device_manager(args.device)
		def load_network(path: str) -> ChessNetwork:
			if path == "mock" or not Path(path).exists():
				net = ChessNetwork(ModelConfig())
			else:
				ckpt = torch.load(path, map_location=device_mgr.device, weights_only=False)
				if 'model_config' in ckpt and isinstance(ckpt['model_config'], dict):
					cfg = ModelConfig(**ckpt['model_config'])
				else:
					cfg = ModelConfig()
				net = ChessNetwork(cfg)
				if 'model_state_dict' in ckpt:
					net.load_state_dict(ckpt['model_state_dict'])
			net.to(device_mgr.device)
			net.eval()
			return net
		m1 = load_network(args.model1)
		m2 = load_network(args.model2)
		evaluator = ModelEvaluator(
			config=EvaluationConfig(),
			board_encoder=BoardEncoder(),
			move_encoder=MoveEncoder(),
			device=device_mgr.device,
		)
		results = evaluator.evaluate_against_champion(m1, m2, num_games=args.games)
		print(f"Evaluation complete. Results: {results}")
	except Exception as e:
		print(f"Evaluation failed: {e}")
		sys.exit(1)

def handle_info(args: argparse.Namespace) -> None:
	"""Handle the 'info' command."""
	print("WillowChess Engine Information")
	print("-" * 40)
	try:
		import willowchess
		print(f"Version: {getattr(willowchess, '__version__', '0.1.0')}")
		from willowchess.config.device import get_device_manager
		dm = get_device_manager()
		print(f"Default Device: {dm.info.name} ({dm.info.backend})")
		print(f"PyTorch Version: {sys.modules.get('torch').__version__ if 'torch' in sys.modules else 'Unknown'}")
		if args.model:
			if Path(args.model).exists():
				import torch
				checkpoint = torch.load(args.model, map_location='cpu')
				print(f"\nModel Path: {args.model}")
				print(f"Generation: {checkpoint.get('generation', 'Unknown')}")
				if 'training_stats' in checkpoint:
					print(f"Training Stats: {checkpoint['training_stats']}")
			else:
				print(f"\nModel file '{args.model}' not found.")
	except Exception as e:
		print(f"Could not retrieve full info: {e}")

def handle_benchmark(args: argparse.Namespace) -> None:
	"""Handle the 'benchmark' command."""
	if getattr(args, "optimise", False):
		print("Optimising CUDA self-play batching from config.yaml...")
		try:
			from willowchess.evaluation.training_benchmark import run_training_benchmark
			status = run_training_benchmark(show_banner=False)
			if status != 0:
				sys.exit(status)
			return
		except ImportError as error:
			print(f"Error: Training batch tuner is unavailable ({error}).")
			sys.exit(1)
	print(f"Running benchmarks using model {args.model} on device {args.device}...")
	try:
		from willowchess.evaluation.benchmark import run_benchmarks
		run_benchmarks(model_path=args.model, device=args.device)
	except ImportError as e:
		print(f"Error: Benchmark module not available ({e}).")
		sys.exit(1)
	except Exception as e:
		print(f"Benchmark failed: {e}")
		sys.exit(1)

def print_startup_banner() -> None:
	"""Print the required program startup credit line."""
	print("====================================================================")
	print("WillowChess is an AlphaZero-style Chess Engine in PyTorch by Willow")
	print("====================================================================\n")

def main() -> None:
	"""Main CLI entry point."""
	parser = argparse.ArgumentParser(
		prog='willowchess',
		description=(
			"====================================================================\n"
			"WillowChess is an AlphaZero-style Chess Engine in PyTorch by Willow\n"
			"====================================================================\n"
			"Train models using self-play MCTS, evaluate positions, play games\n"
			"in terminal, or connect to chess GUIs via the UCI protocol."
		),
		formatter_class=argparse.RawTextHelpFormatter,
		epilog=(
			"COMMAND & FLAG SUMMARY:\n"
			"--------------------------------------------------------------------\n"
			"  train:\n"
			"	--generations INT		Number of training generations to run (default: continuous)\n"
			"	--config PATH			JSON/YAML hyperparameter config file (default: built-in defaults)\n"
			"	--checkpoint-dir PATH	Output directory for model checkpoints (default: '~/WillowChess/models')\n"
			"	--device DEVICE		  Compute device: 'cuda', 'cuda:0', 'rocm', 'cpu', 'auto' (default: 'cuda')\n"
			"	--cpu-pin SPEC		   Pin CPU cores: 'auto', '0-3', '0,1,2,3' (default: disabled)\n"
			"	-q, --quiet			  Disable live terminal dashboard; use plain text logs\n"
			"	-v, --verbose			Enable live dashboard output (default: enabled)\n\n"
			"  play:\n"
			"  play:\n"
			"	--model PATH			 Model checkpoint file (default: '~/WillowChess/models/standard/best.pt')\n"
			"	--colour, --color SIDE   Human side: 'white' or 'black' (default: 'white')\n"
			"	--difficulty INT		 Engine strength: integer 0 (weak) to 20 (max) (default: 20)\n"
			"	-d, --depth INT		  Search depth target per move (default: 15)\n"
			"	--device DEVICE		  Compute device: 'cuda', 'cpu', 'auto' (default: 'cuda')\n"
			"	-v, --verbose			Show live engine thinking & PV candidate moves\n\n"
			"  uci:\n"
			"	Starts engine in Universal Chess Interface protocol mode for external GUIs.\n"
			"	GUI options: ModelPath (str), Depth (int 1..100), NumSimulations (int 1..10000), SkillLevel (int 0..20), Threads (int 1..128).\n\n"
			"  analyse:\n"
			"	fen STRING			   [Required] Board position standard FEN string\n"
			"	--model PATH			 Model checkpoint file (default: '~/WillowChess/models/standard/best.pt')\n"
			"	-d, --depth INT		  MCTS search depth target (default: 15)\n"
			"	--device DEVICE		  Compute device: 'cuda', 'cpu', 'auto' (default: 'cuda')\n\n"
			"  evaluate:\n"
			"	model1 PATH			  [Required] Path to first model checkpoint file\n"
			"	model2 PATH			  [Required] Path to second model checkpoint file\n"
			"	--games INT			  Total match games to play (default: 40)\n"
			"	-d, --depth INT		  Search depth per move (default: 15)\n"
			"	--device DEVICE		  Compute device: 'cuda', 'cpu', 'auto' (default: 'cuda')\n\n"
			"  info:\n"
			"	--model PATH			 (Optional) Model checkpoint path to inspect metadata\n\n"
			"  benchmark:\n"
			"	--model PATH			 Model checkpoint file (default: '~/WillowChess/models/standard/best.pt')\n"
			"	--device DEVICE		  Compute device: 'cuda', 'cpu', 'auto' (default: 'cuda')\n\n"
			"Examples:\n"
			"  willowchess train --generations 50 --device cuda --cpu-pin 0-3\n"
			"  willowchess play --difficulty 15 --colour white --depth 15 --verbose\n"
			"  willowchess analyse \"rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq e3 0 1\" --depth 15\n"
			"  willowchess evaluate models/gen_10.pt models/gen_20.pt --games 20 --depth 15\n"
			"  willowchess info --model models/best.pt\n\n"
			"Use \"willowchess <command> --help\" for detailed information on specific flags."
		)
	)
	parser.add_argument(
		'--log-dir',
		type=str,
		default=None,
		metavar='PATH',
		help=(
			"Directory containing session-scoped JSONL diagnostic traces.\n"
			"  - What it does: Persists exhaustive structured events and a session manifest for later analysis.\n"
			"  - Accepted values: Writable directory path, or omitted to use WILLOWCHESS_LOG_DIR or the WillowChess data directory.\n"
			"  - Default: None (WILLOWCHESS_LOG_DIR or ~/WillowChess/logs)."
		)
	)
	parser.add_argument(
		'--log-level',
		type=str,
		default='INFO',
		choices=['DEBUG', 'INFO', 'WARNING', 'ERROR', 'CRITICAL'],
		metavar='LEVEL',
		help=(
			"Minimum severity saved to the JSONL diagnostic trace.\n"
			"  - What it does: Controls persisted diagnostic detail; DEBUG records the fullest trace.\n"
			"  - Accepted values: DEBUG, INFO, WARNING, ERROR, or CRITICAL.\n"
			"  - Default: \"DEBUG\"."
		)
	)
	parser.add_argument(
		'--console-log-level',
		type=str,
		default='INFO',
		choices=['DEBUG', 'INFO', 'WARNING', 'ERROR', 'CRITICAL'],
		metavar='LEVEL',
		help=(
			"Minimum severity displayed in the human-readable console log.\n"
			"  - What it does: Limits terminal diagnostics without reducing the persistent JSONL trace.\n"
			"  - Accepted values: DEBUG, INFO, WARNING, ERROR, or CRITICAL.\n"
			"  - Default: \"INFO\"."
		)
	)
	subparsers = parser.add_subparsers(
		dest='command',
		title='Subcommands',
		help='Command to execute. Use "willowchess <command> --help" for detailed per-command options.'
	)
	# -------------------------------------------------------------------------
	# willowchess train
	# -------------------------------------------------------------------------
	train_parser = subparsers.add_parser(
		'train',
		help='Start or resume self-play neural network training',
		description=(
			"Orchestrate self-play game generation, neural network training,\n"
			"evaluator matches, and model checkpoint promotion.\n"
			"Displays a live, 1-second updating terminal dashboard with Games-per-Minute (GpM)\n"
			"averages over 1m, 5m, and 10m windows."
		),
		formatter_class=argparse.RawTextHelpFormatter,
		epilog=(
			"Examples:\n"
			"  willowchess train --generations 50 --device cuda --cpu-pin 0-3\n"
			"  willowchess train --config my_config.json --checkpoint-dir models/\n"
			"  willowchess train --cpu-pin auto --quiet\n"
		)
	)
	train_parser.add_argument(
		'--generations',
		type=int,
		default=None,
		metavar='INT',
		help=(
			"Number of training generations to run before stopping.\n"
			"  - What it does: Controls how many self-play/train cycles execute.\n"
			"  - Accepted values: Any positive integer (e.g., 10, 50, 100).\n"
			"  - Default: None (runs continuously/infinitely until stopped with Ctrl+C)."
		)
	)
	train_parser.add_argument(
		'--config',
		type=str,
		default=None,
		metavar='PATH',
		help=(
			"Path to custom configuration file overriding default engine settings.\n"
			"  - What it does: Overrides network architecture, MCTS parameters, learning rates.\n"
			"  - Accepted values: Path to a valid JSON or YAML file (e.g., config.yaml).\n"
			"  - Default: None (defaults to config.yaml at project root if present)."
		)
	)
	train_parser.add_argument(
		'--checkpoint-dir',
		type=str,
		default=None,
		metavar='PATH',
		help=(
			"Directory path where model checkpoints and logs are written.\n"
			"  - What it does: Saves gen_X.pt, best.pt, latest.pt and training stats.\n"
			"  - Accepted values: Path to existing or new directory (e.g., ~/WillowChess/models, checkpoints/exp1).\n"
			"  - Default: \"~/WillowChess/models\""
		)
	)
	train_parser.add_argument(
		'--variant',
		type=str,
		default='standard',
		metavar='NAME',
		help=(
			"Built-in fairy variant, registered alias, custom model, or 'all'.\n"
			"  - What it does: Selects the model directory and game rules used for training.\n"
			"  - Accepted values: standard, chess960, antichess, atomic, crazyhouse, three-check, king-of-the-hill, racing-kings, all, or an existing custom model.\n"
			"  - Default: \"standard\""
		)
	)
	train_parser.add_argument(
		'--games-folder',
		type=str,
		default=None,
		metavar='PATH',
		help=(
			"Folder containing completed PGN games for a custom model.\n"
			"  - What it does: Supplies supervised training data instead of self-play for custom models.\n"
			"  - Accepted values: Directory containing one or more .pgn files.\n"
			"  - Default: None (required for custom model training)."
		)
	)
	train_parser.add_argument(
		'--device',
		type=str,
		default='cuda',
		metavar='DEVICE',
		help=(
			"Hardware compute device for training and neural network inference.\n"
			"  - What it does: Dictates hardware execution back-end for PyTorch.\n"
			"  - Accepted values: \"auto\" (auto-detect CUDA/CPU), \"cpu\", \"cuda\", \"cuda:0\", \"rocm\".\n"
			"  - Default: \"cuda\""
		)
	)
	train_parser.add_argument(
		'--cpu-pin', '--pin-cores',
		type=str,
		default=None,
		metavar='SPEC',
		help=(
			"Pin process CPU affinity to specific core IDs.\n"
			"  - What it does: Binds threads to CPU cores, reducing cache thrashing in self-play.\n"
			"  - Accepted values: \"auto\", core range (e.g., \"0-3\"), comma-separated (e.g., \"0,1,2,3\").\n"
			"  - Default: None (CPU pinning disabled)."
		)
	)
	train_parser.add_argument(
		'-q', '--quiet',
		action='store_true',
		help=(
			"Disable the interactive terminal dashboard.\n"
			"  - What it does: Switches live dashboard rendering to plain-text logging.\n"
			"  - Accepted values: Flag presence (no argument required).\n"
			"  - Default: False (live dashboard enabled)."
		)
	)
	train_parser.add_argument(
		'-v', '--verbose',
		action='store_true',
		default=True,
		help=(
			"Enable verbose live dashboard rendering.\n"
			"  - What it does: Displays live training metrics and GpM updates.\n"
			"  - Accepted values: Flag presence (no argument required).\n"
			"  - Default: True (enabled by default)."
		)
	)
	# -------------------------------------------------------------------------
	# willowchess play
	# -------------------------------------------------------------------------
	play_parser = subparsers.add_parser(
		'play',
		help='Play an interactive game of chess against WillowChess in the terminal',
		description=(
			"Start an interactive terminal chess session against the engine.\n"
			"Supports standard move notation (SAN like 'e4', 'Nf3' or UCI like 'e2e4'),\n"
			"ASCII board rendering, and selectable engine difficulty levels."
		),
		formatter_class=argparse.RawTextHelpFormatter,
		epilog=(
			"Examples:\n"
			"  willowchess play --colour black --difficulty 10\n"
			"  willowchess play --model models/best.pt --verbose\n"
		)
	)
	play_parser.add_argument(
		'--model',
		type=str,
		default=None,
		metavar='PATH',
		help=(
			"Path to neural network model checkpoint.\n"
			"  - What it does: Loads trained PyTorch model weights for move selection.\n"
			"  - Accepted values: File path to a valid checkpoint (e.g., models/best.pt) or \"mock\".\n"
			"  - Default: None (uses the selected variant's best.pt)."
		)
	)
	play_parser.add_argument(
		'--variant',
		type=str,
		default='standard',
		metavar='NAME',
		help=(
			"Built-in variant or existing custom model to play.\n"
			"  - What it does: Selects the correct board rules and model directory.\n"
			"  - Accepted values: Any registered variant alias or existing models/custom subdirectory name.\n"
			"  - Default: \"standard\""
		)
	)
	play_parser.add_argument(
		'--colour', '--color',
		type=str,
		default='white',
		choices=['white', 'black'],
		metavar='SIDE',
		help=(
			"Side for the human player.\n"
			"  - What it does: Chooses whether human plays White (moves first) or Black.\n"
			"  - Accepted values: \"white\" or \"black\".\n"
			"  - Default: \"white\""
		)
	)
	play_parser.add_argument(
		'--difficulty',
		type=int,
		default=20,
		choices=range(0, 21),
		metavar='LEVEL',
		help=(
			"Engine difficulty level.\n"
			"  - What it does: Scales MCTS search simulations and noise (0=random, 20=max strength).\n"
			"  - Accepted values: Integer between 0 and 20 inclusive.\n"
			"  - Default: 20"
		)
	)
	play_parser.add_argument(
		'-d', '--depth',
		type=int,
		default=15,
		metavar='INT',
		help=(
			"Target search depth per move.\n"
			"  - What it does: Controls tree ply search depth.\n"
			"  - Accepted values: Any positive integer (e.g., 10, 15, 20).\n"
			"  - Default: 15"
		)
	)
	play_parser.add_argument(
		'--device',
		type=str,
		default='cuda',
		metavar='DEVICE',
		help=(
			"Compute device for MCTS neural network inference.\n"
			"  - What it does: Hardware target for PyTorch model evaluations during gameplay.\n"
			"  - Accepted values: \"cpu\", \"cuda\", \"cuda:0\", \"auto\".\n"
			"  - Default: \"cuda\""
		)
	)
	play_parser.add_argument(
		'-v', '--verbose',
		action='store_true',
		help=(
			"Display MCTS candidate move evaluations and thought process live during engine turns.\n"
			"  - What it does: Shows root Q-values, visit counts, win probabilities, and PV lines.\n"
			"  - Accepted values: Flag presence (no argument required).\n"
			"  - Default: False"
		)
	)
	# -------------------------------------------------------------------------
	# willowchess uci
	# -------------------------------------------------------------------------
	subparsers.add_parser(
		'uci',
		help='Start standard UCI engine mode for chess GUIs',
		description=(
			"Run WillowChess in Universal Chess Interface (UCI) protocol mode.\n"
			"Compatible with GUIs such as Knights, CuteChess, Arena, and BanksiaGUI.\n\n"
			"Supported UCI Options (configurable via GUI settings):\n"
			"  - ModelPath	   (string, default: '~/WillowChess/models/standard/best.pt'): Path to model checkpoint file.\n"
			"  - Depth		   (spin, range: 1-100, default: 15): MCTS search depth per turn.\n"
			"  - NumSimulations  (spin, range: 1-10000, default: 400): Maximum search simulations per turn.\n"
			"  - SkillLevel	  (spin, range: 0-20, default: 20): Engine difficulty scaling.\n"
			"  - Threads		 (spin, range: 1-128, default: 1): Worker search thread count."
		),
		formatter_class=argparse.RawTextHelpFormatter,
		epilog=(
			"Example UCI configuration in CuteChess / Knights:\n"
			"  Command: willowchess uci\n"
			"  Protocol: uci\n"
		)
	)
	# -------------------------------------------------------------------------
	# willowchess analyse
	# -------------------------------------------------------------------------
	analyse_parser = subparsers.add_parser(
		'analyse',
		help='Analyse a chess position given as FEN',
		description=(
			"Evaluate a position using neural network evaluation and MCTS depth search.\n"
			"Outputs Win/Draw/Loss probabilities, move evaluations, and Principal Variation."
		),
		formatter_class=argparse.RawTextHelpFormatter,
		epilog=(
			"Example:\n"
			"  willowchess analyse \"r1bqk2r/pppp1ppp/2n2n2/2b1p3/2B1P3/3P1N2/PPP2PPP/RNBQK2R w KQkq - 1 5\" --depth 15\n"
		)
	)
	analyse_parser.add_argument(
		'fen',
		type=str,
		metavar='FEN',
		help=(
			"Forsyth-Edwards Notation string representing the position to analyze.\n"
			"  - What it does: Specifies board setup, active color, castling, and en passant.\n"
			"  - Accepted values: Valid FEN string enclosed in quotes.\n"
			"  - Default: Required positional argument."
		)
	)
	analyse_parser.add_argument(
		'--model',
		type=str,
		default=str(Path.home() / "WillowChess" / "models" / "standard" / "best.pt"),
		metavar='PATH',
		help=(
			"Path to neural network model checkpoint.\n"
			"  - What it does: Model weights file used to compute policy prior & value eval.\n"
			"  - Accepted values: File path to `.pt` checkpoint file (e.g., models/best.pt).\n"
			"  - Default: \"~/WillowChess/models/standard/best.pt\""
		)
	)
	analyse_parser.add_argument(
		'-d', '--depth',
		type=int,
		default=15,
		metavar='INT',
		help=(
			"Target search depth for evaluation.\n"
			"  - What it does: Controls search depth and precision of position evaluation.\n"
			"  - Accepted values: Any positive integer (e.g., 10, 15, 20).\n"
			"  - Default: 15"
		)
	)
	analyse_parser.add_argument(
		'--simulations',
		type=int,
		default=None,
		metavar='INT',
		help=(
			"Optional maximum simulation limit override.\n"
			"  - What it does: Sets maximum simulations allowed during search.\n"
			"  - Default: None"
		)
	)
	analyse_parser.add_argument(
		'--device',
		type=str,
		default='cuda',
		metavar='DEVICE',
		help=(
			"Compute device for position evaluation.\n"
			"  - What it does: Hardware target for neural network inference.\n"
			"  - Accepted values: \"cpu\", \"cuda\", \"cuda:0\", \"auto\".\n"
			"  - Default: \"cuda\""
		)
	)
	# -------------------------------------------------------------------------
	# willowchess evaluate
	# -------------------------------------------------------------------------
	eval_parser = subparsers.add_parser(
		'evaluate',
		help='Evaluate two models against each other in a head-to-head match',
		description=(
			"Play a head-to-head match of N games between two model checkpoints\n"
			"to compare relative playing strength and measure win rate percentage."
		),
		formatter_class=argparse.RawTextHelpFormatter,
		epilog=(
			"Example:\n"
			"  willowchess evaluate models/gen_10.pt models/gen_20.pt --games 40 --device cuda\n"
		)
	)
	eval_parser.add_argument(
		'model1',
		type=str,
		metavar='MODEL1',
		help=(
			"Path to first model checkpoint file (Model A).\n"
			"  - What it does: Specifies first model in the head-to-head evaluation match.\n"
			"  - Accepted values: File path to `.pt` checkpoint file (e.g., models/gen_10.pt).\n"
			"  - Default: Required positional argument."
		)
	)
	eval_parser.add_argument(
		'model2',
		type=str,
		metavar='MODEL2',
		help=(
			"Path to second model checkpoint file (Model B).\n"
			"  - What it does: Specifies second model in the head-to-head evaluation match.\n"
			"  - Accepted values: File path to `.pt` checkpoint file (e.g., models/gen_20.pt).\n"
			"  - Default: Required positional argument."
		)
	)
	eval_parser.add_argument(
		'--games',
		type=int,
		default=40,
		metavar='INT',
		help=(
			"Total number of match games to play between Model 1 and Model 2.\n"
			"  - What it does: Total game count (White/Black sides are alternated equally).\n"
			"  - Accepted values: Positive even integer (e.g., 10, 40, 100, 400).\n"
			"  - Default: 40"
		)
	)
	eval_parser.add_argument(
		'--device',
		type=str,
		default='cuda',
		metavar='DEVICE',
		help=(
			"Compute device for evaluation match games.\n"
			"  - What it does: Hardware target for neural network inference during match.\n"
			"  - Accepted values: \"auto\", \"cpu\", \"cuda\", \"cuda:0\".\n"
			"  - Default: \"cuda\""
		)
	)
	# -------------------------------------------------------------------------
	# willowchess info
	# -------------------------------------------------------------------------
	info_parser = subparsers.add_parser(
		'info',
		help='Show system, compute device, and model checkpoint information',
		description=(
			"Display system information, PyTorch device capabilities, and optional\n"
			"model checkpoint metadata (generation index, layer architecture, training stats)."
		),
		formatter_class=argparse.RawTextHelpFormatter,
		epilog=(
			"Examples:\n"
			"  willowchess info\n"
			"  willowchess info --model models/best.pt\n"
		)
	)
	info_parser.add_argument(
		'--model',
		type=str,
		default=None,
		metavar='PATH',
		help=(
			"Optional path to a model checkpoint file to inspect metadata and training history.\n"
			"  - What it does: Inspects generation index, stats, and network checkpoint weights.\n"
			"  - Accepted values: File path to `.pt` model checkpoint (e.g., models/best.pt).\n"
			"  - Default: None (displays system/hardware info only)."
		)
	)
	# -------------------------------------------------------------------------
	# willowchess benchmark
	# -------------------------------------------------------------------------
	bench_parser = subparsers.add_parser(
		'benchmark',
		help='Run performance benchmarks or optimise self-play batching',
		description=(
			"Measure position evaluation throughput and MCTS nodes-per-second search speed, or\n"
			"optimise CUDA self-play batching for the configured Standard model."
		),
		formatter_class=argparse.RawTextHelpFormatter,
		epilog=(
			"Examples:\n"
			"  willowchess benchmark --optimise\n"
			"  willowchess benchmark\n"
			"  willowchess benchmark --model models/best.pt --device cuda\n"
		)
	)
	bench_parser.add_argument(
		'--optimise',
		action='store_true',
		help=(
			"Tune self_play.inference_batch_size using real CUDA self-play measurements.\n"
			"  - What it does: Selects and saves the fastest concurrent-game count for config.yaml.\n"
			"  - Accepted values: Flag only; --model and --device are ignored when set.\n"
			"  - Default: False."
		)
	)
	bench_parser.add_argument(
		'--model',
		type=str,
		default=str(Path.home() / "WillowChess" / "models" / "standard" / "best.pt"),
		metavar='PATH',
		help=(
			"Path to model checkpoint to use for benchmarking.\n"
			"  - What it does: Model weights evaluated during speed and throughput tests.\n"
			"  - Accepted values: File path to `.pt` model checkpoint (e.g., models/best.pt).\n"
			"  - Default: \"~/WillowChess/models/standard/best.pt\""
		)
	)
	bench_parser.add_argument(
		'--device',
		type=str,
		default='cuda',
		metavar='DEVICE',
		help=(
			"Compute device to benchmark.\n"
			"  - What it does: Target hardware platform tested for evaluation speed.\n"
			"  - Accepted values: \"auto\", \"cpu\", \"cuda\", \"cuda:0\".\n"
			"  - Default: \"cuda\""
		)
	)
	args = parser.parse_args()
	from willowchess.config import initialise_data_directories
	from willowchess.errors import ConfigError
	try:
		initialise_data_directories()
	except ConfigError as error:
		print(error, file=sys.stderr)
		return
	session = setup_logging(
		args.log_dir,
		log_level=args.log_level,
		console_log_level=args.console_log_level,
		console_enabled=args.command != 'uci',
	)
	log_event(
		logger,
		logging.INFO,
		"cli.command_received",
		"Received WillowChess CLI command.",
		command=args.command,
		arguments=vars(args),
		log_session_id=session.session_id,
		log_path=session.log_path,
	)
	if args.command is None:
		parser.print_help()
		return
	if args.command != 'uci':
		print_startup_banner()
	handlers = {
		'train': handle_train,
		'play': handle_play,
		'uci': handle_uci,
		'analyse': handle_analyse,
		'evaluate': handle_evaluate,
		'info': handle_info,
		'benchmark': handle_benchmark,
	}
	handlers[args.command](args)

def main_uci() -> None:
	"""Direct entry point for UCI mode (useful for chess GUIs like Knights)."""
	from willowchess.config import initialise_data_directories
	from willowchess.errors import ConfigError
	try:
		initialise_data_directories()
	except ConfigError as error:
		print(error, file=sys.stderr)
		return
	session = setup_logging(console_enabled=False)
	log_event(
		logger,
		logging.INFO,
		"uci.server_started",
		"Starting UCI server with stdout reserved for protocol messages.",
		log_session_id=session.session_id,
		log_path=session.log_path,
	)
	handle_uci(argparse.Namespace())

if __name__ == '__main__':
	main()
