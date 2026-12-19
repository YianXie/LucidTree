"""
Play one self-play game and turn it into training positions.

The search is the unmodified :class:`lucidtree.mcts.search.MCTS`, driven through
the GTP :class:`~lucidtree.gtp.engine.NetworkPicker` so that self-play ends
games exactly as matches do (settled-territory passes, positional superko, a
limit on ko captures). Everything self-play adds happens outside the search:

- **Root noise.** Full searches add Dirichlet noise to the root priors
  (``MCTS.run``'s opt-in ``dirichlet_alpha``/``dirichlet_epsilon``).
- **First-play urgency.** Every search passes ``MCTS.run``'s opt-in
  ``fpu_reduction`` (``SelfPlayConfig.fpu_reduction``, None = off): an
  unvisited move scores the node's value minus a reduction instead of 0. With
  0, a side that thinks it is losing prefers moves it has never looked at, so
  the losing colour plays noticeably worse and a value head that leans to one
  colour reinforces itself (gen001 self-play: Black won 15%, by a median 38
  points). GTP, matches and the API keep the unmodified search.
- **Visit sampling.** The first ``sample_moves`` moves are sampled from the root
  visits raised to ``1 / sample_temperature`` (below 1 keeps the variety but
  rarely picks a move the search barely looked at); later moves take the
  most-visited move.
- **Playout cap randomization** (as in KataGo). Each move gets a full search
  (``full_sims``, with noise) with probability ``full_prob``, else a fast one
  (``fast_sims``, no noise). Only full-search positions are meant to train the
  policy (``full_search`` = 1); every position trains the value.
- **Resigning.** From move ``resign_min_moves`` on, a side resigns when the root
  value of its full searches has put its winrate below ``resign_threshold``
  ``resign_consecutive`` times in a row (fast searches are too noisy to count).
  Opening evaluations are too unreliable to end a game on.
  A ``no_resign_prob`` share of games never resigns, to measure how often a
  resignation would have been wrong.

Each position stores the search's visit distribution as a sparse top-``top_k``
soft target (``pi_idx``/``pi_prob``), the most-visited move as ``y_policy`` (so
today's hard-target trainer can read the shards too), the outcome as
``y_value`` and the root value as ``y_search_value``, all from the side to
move's point of view.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from lucidtree.constants import BLACK_COLOR, PASS_INDEX, PASS_MOVE_POSITION
from lucidtree.go.board import Board
from lucidtree.gtp.engine import NetworkPicker, format_vertex, new_board
from lucidtree.nn.datasets.build_v2 import EncodedGame
from lucidtree.nn.features_v2 import encode_board_v2

# ``selfplay`` array value for LucidTree's own RL games. KataGo games are 1 and
# get the trainer's komi mask; these are played at a fixed komi and must not.
SELFPLAY_RL = 2


@dataclass
class SelfPlayConfig:
    """Self-play settings (defaults follow the RL plan)."""

    full_sims: int = 400
    fast_sims: int = 80
    full_prob: float = 0.25
    c_puct: float = 1.5
    dirichlet_alpha: float = 0.03
    dirichlet_epsilon: float = 0.25
    # KataGo's fpuReductionMax 0.2 is on a [0, 1] winrate scale; values here
    # are in [-1, 1]. None = the studied search (unvisited Q = 0).
    fpu_reduction: float | None = 0.4
    sample_moves: int = 30
    sample_temperature: float = 0.8
    komi: float = 7.5
    rules: str = "chinese"
    resign_threshold: float = 0.05
    resign_consecutive: int = 3
    resign_min_moves: int = 60
    no_resign_prob: float = 0.2
    max_moves: int = 450
    top_k: int = 32
    pass_when_settled: bool = True
    avoid_repetition: bool = True
    max_ko_captures: int = 8
    generation: int = 0
    # Network evaluations kept for the whole game (see NetworkPicker); 0 = off.
    nn_cache_size: int = 20_000

    def __post_init__(self) -> None:
        if not 0.0 <= self.full_prob <= 1.0:
            raise ValueError("full_prob must be in [0, 1]")
        if not 0.0 <= self.no_resign_prob <= 1.0:
            raise ValueError("no_resign_prob must be in [0, 1]")
        if self.sample_temperature <= 0.0:
            raise ValueError("sample_temperature must be positive")
        if self.full_sims < 1 or self.fast_sims < 1:
            raise ValueError("simulation counts must be at least 1")
        if self.nn_cache_size < 0:
            raise ValueError("nn_cache_size must be >= 0")
        if self.fpu_reduction is not None and self.fpu_reduction < 0:
            raise ValueError("fpu_reduction must be >= 0 (None = off)")
        if not 1 <= self.top_k <= PASS_INDEX + 1:
            raise ValueError(f"top_k must be in 1..{PASS_INDEX + 1}")


@dataclass
class GameRecord:
    """A finished self-play game: its positions and how it ended."""

    moves: list[str] = field(default_factory=list)  # "B D4", "W pass", ...
    planes: list[np.ndarray] = field(default_factory=list)  # packed uint8
    colors: list[int] = field(default_factory=list)
    best_move: list[int] = field(default_factory=list)
    pi_idx: list[np.ndarray] = field(default_factory=list)
    pi_prob: list[np.ndarray] = field(default_factory=list)
    full_search: list[bool] = field(default_factory=list)
    root_value: list[float] = field(default_factory=list)
    nn_evaluations: int = 0  # network evaluations requested by the searches
    nn_cache_hits: int = 0  # of those, answered from the cache
    winner: int | None = None  # BLACK_COLOR, WHITE_COLOR or None (draw)
    score: str = ""  # "B+R", "W+3.5", "0"
    reason: str = ""  # "resign", "two passes", "move cap"
    resign_enabled: bool = True
    # First (color, move number) that would have resigned, in any game.
    would_resign: tuple[int, int] | None = None
    scored_by: str = ""  # "resign", "referee", "naive", "naive (referee failed)"
    referee_error: str | None = None

    def summary(self) -> dict[str, Any]:
        """One JSON-friendly line for games.jsonl."""
        false_resign = None
        if not self.resign_enabled and self.would_resign is not None:
            false_resign = self.winner == self.would_resign[0]
        return {
            "moves": len(self.moves),
            "positions": len(self.planes),
            "full_search": int(sum(self.full_search)),
            "winner": {BLACK_COLOR: "B", None: None}.get(self.winner, "W"),
            "score": self.score,
            "reason": self.reason,
            "scored_by": self.scored_by,
            "resign_enabled": self.resign_enabled,
            "would_resign_move": (
                None if self.would_resign is None else self.would_resign[1]
            ),
            "false_resign": false_resign,
            "referee_error": self.referee_error,
            "nn_evaluations": self.nn_evaluations,
            "nn_cache_hits": self.nn_cache_hits,
        }


def make_picker(
    model: Any, device: Any, config: SelfPlayConfig, seed: int
) -> NetworkPicker:
    """A picker that ends games like a match and never resigns on its own."""
    return NetworkPicker(
        model,
        device,
        algo="mcts",
        num_simulations=config.full_sims,
        c_puct=config.c_puct,
        randomize_moves=config.sample_moves,
        resign_threshold=0.0,  # self-play resigns from the root value below
        pass_when_settled=config.pass_when_settled,
        avoid_repetition=config.avoid_repetition,
        max_ko_captures=config.max_ko_captures,
        seed=seed,
        nn_cache_size=config.nn_cache_size,
    )


def soft_target(
    visits: np.ndarray, legal: np.ndarray, top_k: int
) -> tuple[np.ndarray, np.ndarray, int]:
    """
    The search's visit distribution as a sparse top-k target.

    Returns:
        (indices int16 (top_k,), probabilities float16 (top_k,), best index).
        Unused slots hold index -1 and probability 0; the kept probabilities
        are renormalized to sum to 1. With no visits at all (a 1-simulation
        search), the best legal move by index gets probability 1.
    """
    counts = np.where(legal, visits, 0).astype(np.float64)
    order = np.argsort(-counts, kind="stable")[:top_k]
    order = order[counts[order] > 0]
    idx = np.full(top_k, -1, dtype=np.int16)
    prob = np.zeros(top_k, dtype=np.float16)
    if order.size == 0:
        best = int(np.flatnonzero(legal)[0]) if legal.any() else PASS_INDEX
        idx[0], prob[0] = best, 1.0
        return idx, prob, best
    kept = counts[order]
    idx[: order.size] = order
    prob[: order.size] = (kept / kept.sum()).astype(np.float16)
    return idx, prob, int(order[0])


def root_value(visits: np.ndarray, values: np.ndarray) -> float:
    """The root's mean value for the side to move (W is from its point of view)."""
    total = float(visits.sum())
    return float(values.sum()) / total if total > 0 else 0.0


def play_game(
    picker: NetworkPicker,
    config: SelfPlayConfig,
    rng: np.random.Generator,
    score_game: Any = None,
) -> GameRecord:
    """
    Play one game against itself.

    Args:
        picker: from :func:`make_picker` (its rng drives visit sampling)
        config: the self-play settings
        rng: drives playout caps and the no-resign draw
        score_game: optional ``callable(board, moves, komi) -> (winner, score)``
            for games that end in two passes or at the move cap (a GnuGo
            referee removes dead stones); None, or a scorer that returns None,
            uses the board's naive count

    Returns:
        GameRecord: the positions and the result
    """
    picker.reset()
    picker.sample_temperature = config.sample_temperature
    board = new_board()
    record = GameRecord(resign_enabled=bool(rng.random() >= config.no_resign_prob))
    low_streak = {BLACK_COLOR: 0, -BLACK_COLOR: 0}

    while not board.is_terminate() and len(record.moves) < config.max_moves:
        color = board.get_current_player().get_color()
        full = bool(rng.random() < config.full_prob)
        picker.num_simulations = config.full_sims if full else config.fast_sims
        picker.search_kwargs = (
            {
                "dirichlet_alpha": config.dirichlet_alpha,
                "dirichlet_epsilon": config.dirichlet_epsilon,
            }
            if full
            else {}
        )
        if config.fpu_reduction is not None:
            picker.search_kwargs["fpu_reduction"] = config.fpu_reduction
        planes = encode_board_v2(board).numpy().astype(np.uint8)
        choice = picker.pick(board, config.komi, config.rules)
        root = picker.last_root
        assert root is not None  # noqa: S101 - set by every MCTS pick
        record.nn_evaluations += picker.last_cache_stats.get("evaluations", 0)
        record.nn_cache_hits += picker.last_cache_stats.get("hits", 0)

        idx, prob, best = soft_target(root.N, root.legal_mask, config.top_k)
        value = root_value(root.N, root.W)
        record.planes.append(np.packbits(planes.reshape(-1)))
        record.colors.append(color)
        record.best_move.append(best)
        record.pi_idx.append(idx)
        record.pi_prob.append(prob)
        record.full_search.append(full)
        record.root_value.append(value)

        winrate = (value + 1.0) / 2.0
        # Only full searches count: an 80-simulation value is too noisy to end
        # a game on. Fast moves neither extend nor break the streak.
        if full and len(record.moves) >= config.resign_min_moves:
            low_streak[color] = (
                low_streak[color] + 1 if winrate < config.resign_threshold else 0
            )
        if (
            config.resign_threshold > 0.0
            and low_streak[color] >= config.resign_consecutive
        ):
            if record.would_resign is None:
                record.would_resign = (color, len(record.moves))
            if record.resign_enabled:
                record.winner = -color
                record.score = f"{'W' if color == BLACK_COLOR else 'B'}+R"
                record.reason = "resign"
                record.scored_by = "resign"
                record.moves.append(f"{_letter(color)} resign")
                return record

        position = PASS_MOVE_POSITION if choice.position is None else choice.position
        if position == PASS_MOVE_POSITION:
            board.pass_move()
        else:
            board.place_move(position, color)
        record.moves.append(f"{_letter(color)} {format_vertex(position)}")

    record.reason = "two passes" if board.is_terminate() else "move cap"
    result = score_game(board, record.moves, config.komi) if score_game else None
    if result is not None:
        record.winner, record.score = result
        record.scored_by = "referee"
    else:
        record.winner, record.score = naive_result(board, config.komi, config.rules)
        record.scored_by = "naive" if score_game is None else "naive (referee failed)"
        record.referee_error = getattr(score_game, "last_error", None)
    return record


def naive_result(board: Board, komi: float, rules: str) -> tuple[int | None, str]:
    """The board's own count (every stone alive)."""
    black, white = board.calculate_score(komi=komi, rules=rules)
    if math.isclose(black, white):
        return None, "0"
    winner = BLACK_COLOR if black > white else -BLACK_COLOR
    return winner, f"{_letter(winner)}+{abs(black - white):g}"


def to_encoded_game(
    record: GameRecord, config: SelfPlayConfig, split: str
) -> EncodedGame:
    """Shard arrays for one game, in the layout ``build_v2.ShardWriter`` writes."""
    n = len(record.planes)
    colors = np.asarray(record.colors, dtype=np.int8)
    if record.winner is None:
        y_value = np.zeros(n, dtype=np.int8)
    else:
        y_value = np.where(colors == record.winner, 1, -1).astype(np.int8)
    game = EncodedGame(split)
    game.x = np.stack(record.planes)
    game.y_policy = np.asarray(record.best_move, dtype=np.int16)
    game.y_value = y_value
    game.extras = {
        "y_search_value": np.asarray(record.root_value, dtype=np.float16),
        "y_score": np.full(n, np.nan, dtype=np.float16),
        "weight": np.ones(n, dtype=np.float16),
        "komi": np.full(n, config.komi, dtype=np.float16),
        "selfplay": np.full(n, SELFPLAY_RL, dtype=np.uint8),
        "pi_idx": np.stack(record.pi_idx),
        "pi_prob": np.stack(record.pi_prob),
        "full_search": np.asarray(record.full_search, dtype=np.uint8),
        "generation": np.full(n, config.generation, dtype=np.int16),
    }
    return game


def _letter(color: int) -> str:
    return "B" if color == BLACK_COLOR else "W"
