"""
A GTP (Go Text Protocol, version 2) front end for LucidTree.

Run it with ``python -m lucidtree.gtp``; any GTP controller (the match runner in
:mod:`lucidtree.gtp.match`, GoGui, Sabaki, gogui-twogtp, ...) can then drive it.

The protocol layer (:class:`GtpEngine`) is separate from move choice: it takes a
:class:`MovePicker`, so it can be tested without a network, and new pickers
(another search, a different checkpoint format) slot in without touching GTP.
"""

from __future__ import annotations

import itertools
import random
import sys
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, Protocol, TextIO

import numpy as np

from lucidtree.constants import (
    BLACK_COLOR,
    BOARD_SIZE,
    EMPTY_COLOR,
    KOMI,
    PASS_MOVE_POSITION,
    SUPPORTED_BOARD_SIZES,
    WHITE_COLOR,
)
from lucidtree.go.board import Board
from lucidtree.go.coordinates import (
    gtp_to_row_col,
    index_to_row_col,
    pass_index,
    row_col_to_gtp,
    row_col_to_index,
)
from lucidtree.go.exceptions import (
    GameOverError,
    IllegalMoveError,
    InvalidCoordinateError,
)
from lucidtree.go.player import Player
from lucidtree.gtp.endgame import (
    classify_points,
    move_outcome,
    previous_positions,
    single_captures,
)

if TYPE_CHECKING:
    import torch

    from lucidtree.mcts.node import EvalCache, Node
    from lucidtree.nn.model import PolicyValueModel

ENGINE_NAME = "LucidTree"
ENGINE_VERSION = "0.1.0"
GTP_RULES = ("chinese", "japanese")


class GtpError(Exception):
    """A command failed; the message is sent back as the GTP error text."""


@dataclass
class MoveChoice:
    """
    The result of a move search.

    Attributes:
        position: the (row, col) to play, `PASS_MOVE_POSITION` to pass, or None to resign
        winrate: the side to move's estimated win probability in [0, 1], if known
    """

    position: tuple[int, int] | None
    winrate: float | None = None


class MovePicker(Protocol):
    """Chooses a move for the side to move on `board`."""

    def pick(self, board: Board, komi: float, rules: str) -> MoveChoice: ...


def new_board(size: int = BOARD_SIZE) -> Board:
    """Return an empty board whose two players know each other as opponents."""
    black = Player.black()
    white = Player.white()
    black.opponent = white
    white.opponent = black
    return Board(size, black, white)


def parse_color(token: str) -> int:
    """
    Parse a GTP color ("b", "black", "w", "white"; any case).

    Raises:
        GtpError: if the token is not a color
    """
    lowered = token.lower()
    if lowered in ("b", "black"):
        return BLACK_COLOR
    if lowered in ("w", "white"):
        return WHITE_COLOR
    raise GtpError("invalid color")


def parse_vertex(token: str, board_size: int = BOARD_SIZE) -> tuple[int, int]:
    """
    Parse a GTP vertex ("D4", "pass"; any case) into (row, col).

    Raises:
        GtpError: if the token is not a vertex on a board of `board_size` (19)
    """
    try:
        position = gtp_to_row_col(token)
    except (InvalidCoordinateError, ValueError):
        raise GtpError("invalid vertex") from None
    if position != PASS_MOVE_POSITION and not all(
        0 <= value < board_size for value in position
    ):
        # gtp_to_row_col accepts any letter/number pair, e.g. "Z99".
        raise GtpError("invalid vertex")
    return position


def format_vertex(position: tuple[int, int]) -> str:
    """Format (row, col) as a GTP vertex; passes become "pass"."""
    if position == PASS_MOVE_POSITION:
        return "pass"
    return row_col_to_gtp(*position)


def _is_own_eye(board: Board, row: int, col: int, color: int) -> bool:
    """True if every on-board orthogonal neighbor of (row, col) is `color`."""
    size = board.size
    for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
        r, c = row + dr, col + dc
        if 0 <= r < size and 0 <= c < size and board.state[r][c].color != color:
            return False
    return True


@dataclass
class _Ranking:
    """How a search ranked the root moves: visits (or policy), prior, legality."""

    weights: np.ndarray
    prior: np.ndarray
    legal: np.ndarray


class RandomPicker:
    """
    Plays a uniformly random legal move that does not fill its own eye, and
    passes when none is left. A cheap, network-free baseline (and test double).
    """

    def __init__(self, seed: int | None = None) -> None:
        self.rng = random.Random(seed)

    def pick(self, board: Board, komi: float, rules: str) -> MoveChoice:
        color = board.get_current_player().get_color()
        candidates = [
            move.get_position()
            for move in board.get_legal_moves(color)
            if not move.is_passed()
            and not _is_own_eye(board, *move.get_position(), color)
        ]
        if not candidates:
            return MoveChoice(PASS_MOVE_POSITION)
        return MoveChoice(self.rng.choice(candidates))


class NetworkPicker:
    """
    Picks moves with a LucidTree checkpoint, either through MCTS or straight
    from the policy head ("nn").

    The search itself is the unmodified :class:`lucidtree.mcts.search.MCTS`;
    this class only decides what to do with its result:

    - for the first `randomize_moves` moves of a game it samples a move in
      proportion to the root visit counts (the policy, for "nn") instead of
      taking the best one, so that two deterministic engines do not replay the
      same game every time;
    - it resigns once the chosen move's winrate has stayed below
      `resign_threshold` for `resign_consecutive` of its own moves in a row;
    - with `pass_when_settled`, it passes instead of playing a pointless move
      (filling its own settled territory, or a hopeless move inside the
      opponent's), unless a meaningful move got at least
      `min_meaningful_share` of the chosen move's visits, in which case it
      plays that. See :mod:`lucidtree.gtp.endgame`;
    - it avoids capture cycles, which otherwise run engine-vs-engine games to
      the match's move cap: with `avoid_repetition` it never recreates an
      earlier whole-board position (positional superko, as in Chinese rules),
      and with `max_ko_captures` > 0 it does not make a one-stone capture on
      a pair of points (a ko) that has already seen that many. Weak networks
      otherwise keep retaking two or three kos in turn, with a new move
      elsewhere in between, so the position never quite repeats. In either
      case it plays the next best move instead, or passes.
    """

    def __init__(
        self,
        model: PolicyValueModel,
        device: torch.device,
        *,
        algo: str = "mcts",
        num_simulations: int = 400,
        c_puct: float = 1.5,
        randomize_moves: int = 0,
        resign_threshold: float = 0.0,
        resign_consecutive: int = 3,
        pass_when_settled: bool = False,
        avoid_repetition: bool = False,
        max_ko_captures: int = 0,
        min_meaningful_share: float = 0.25,
        seed: int | None = None,
        nn_cache_size: int = 0,
    ) -> None:
        if nn_cache_size < 0:
            raise ValueError("nn_cache_size must be >= 0")
        if algo not in ("mcts", "nn"):
            raise ValueError(f"algo must be 'mcts' or 'nn', got {algo!r}")
        self.model = model
        self.device = device
        self.algo = algo
        self.num_simulations = num_simulations
        self.c_puct = c_puct
        self.randomize_moves = randomize_moves
        self.resign_threshold = resign_threshold
        self.resign_consecutive = resign_consecutive
        self.pass_when_settled = pass_when_settled
        self.avoid_repetition = avoid_repetition
        self.max_ko_captures = max_ko_captures
        self.min_meaningful_share = min_meaningful_share
        self.rng = np.random.default_rng(seed)
        self._low_winrate_streak = 0
        # Extra MCTS.run keyword arguments (self-play sets root Dirichlet
        # noise here) and the root of the last search, for callers that need
        # its visit counts. Empty by default, so the search call is unchanged.
        self.search_kwargs: dict[str, Any] = {}
        # Sampling temperature for the first `randomize_moves` moves: weights
        # are raised to 1 / T. 1.0 (the default) samples in proportion to the
        # visits, as before; self-play uses less than 1 to avoid junk moves.
        self.sample_temperature = 1.0
        self.last_root: Node | None = None
        # One network-evaluation cache for the whole game (0 = off, each
        # search gets its own as before). A hit returns exactly what the
        # forward pass would, so moves are unchanged; only time is saved.
        # Bounded between searches by dropping the oldest entries.
        self.nn_cache_size = nn_cache_size
        self.nn_cache: EvalCache = {}
        self.last_cache_stats: dict[str, int] = {}

    def pick(self, board: Board, komi: float, rules: str) -> MoveChoice:
        sample = len(board.get_all_moves()) < self.randomize_moves
        if self.algo == "mcts":
            index, winrate, ranking = self._pick_mcts(board, komi, rules, sample)
        else:
            index, winrate, ranking = self._pick_nn(board, sample)
        passing = pass_index(board.size)
        if self.pass_when_settled and index != passing:
            index = self._avoid_pointless(board, ranking, index)
        if (self.avoid_repetition or self.max_ko_captures > 0) and (index != passing):
            index = self._avoid_cycles(board, ranking, index)

        if winrate < self.resign_threshold:
            self._low_winrate_streak += 1
        else:
            self._low_winrate_streak = 0
        if (
            self.resign_threshold > 0.0
            and self._low_winrate_streak >= self.resign_consecutive
        ):
            return MoveChoice(None, winrate)

        return MoveChoice(index_to_row_col(index, board.size), winrate)

    def supports_board_size(self, size: int) -> bool:
        """Whether the network can play on a board of `size`."""
        return self.model.supports_board_size(size)

    def reset(self) -> None:
        """Forget per-game state (called on clear_board)."""
        self._low_winrate_streak = 0
        self.nn_cache.clear()

    def _avoid_pointless(self, board: Board, ranking: _Ranking, index: int) -> int:
        """
        Keep `index` unless it is pointless (see :mod:`lucidtree.gtp.endgame`).
        Otherwise play, in order of preference: the ordinary move with the most
        weight (visits, then prior); an invasion of a settled opponent region
        that got `min_meaningful_share` of `index`'s weight; else pass.
        """
        color = board.get_current_player().get_color()
        size = board.size
        classes = classify_points(board, color)
        if index_to_row_col(index, size) not in classes.pointless:
            return index

        weights, prior, legal = ranking.weights, ranking.prior, ranking.legal
        excluded = np.zeros(weights.size, dtype=np.bool_)
        excluded[pass_index(size)] = True
        invasion = np.zeros(weights.size, dtype=np.bool_)
        for point in classes.pointless:
            excluded[row_col_to_index(*point, size)] = True
        for point in classes.invasion:
            invasion[row_col_to_index(*point, size)] = True

        ordinary = legal & ~excluded & ~invasion
        if ordinary.any():
            # Lexicographic (visits, prior): the prior only breaks ties, which
            # matters when the search put no visits on any ordinary move.
            score = np.where(ordinary, weights * 2.0 + prior, -1.0)
            return int(np.argmax(score))

        invading = np.where(legal & invasion, weights, 0.0)
        best = int(np.argmax(invading))
        if (
            invading[best] > 0.0
            and invading[best] >= self.min_meaningful_share * weights[index]
        ):
            return best
        return pass_index(size)

    def _avoid_cycles(self, board: Board, ranking: _Ranking, index: int) -> int:
        """
        Keep `index` unless it repeats a position or overruns
        `max_ko_captures` (see the class doc). Otherwise play the best (visits,
        then prior) legal move that does neither, skipping moves
        `pass_when_settled` calls pointless and invasions; else pass.
        """
        color = board.get_current_player().get_color()
        size = board.size
        seen = previous_positions(board) if self.avoid_repetition else set()
        captured = single_captures(board) if self.max_ko_captures > 0 else None

        def allowed(candidate: int) -> bool:
            outcome = move_outcome(board, index_to_row_col(candidate, size), color)
            if outcome.key in seen:
                return False
            return not (
                captured is not None
                and outcome.single_capture is not None
                and captured[outcome.single_capture] >= self.max_ko_captures
            )

        if allowed(index):
            return index
        candidates = ranking.legal.copy()
        candidates[pass_index(size)] = False
        candidates[index] = False
        if self.pass_when_settled:
            classes = classify_points(board, color)
            for point in classes.pointless | classes.invasion:
                candidates[row_col_to_index(*point, size)] = False
        score = ranking.weights * 2.0 + ranking.prior
        for candidate in np.argsort(-score, kind="stable"):
            candidate = int(candidate)
            if candidates[candidate] and allowed(candidate):
                return candidate
        return pass_index(size)

    def _choose(self, weights: np.ndarray, sample: bool) -> int:
        if sample and weights.sum() > 0:
            if self.sample_temperature != 1.0:
                # weights ** (1 / T), scaled first so large counts cannot overflow.
                weights = (weights / weights.max()) ** (1.0 / self.sample_temperature)
            return int(self.rng.choice(weights.size, p=weights / weights.sum()))
        return int(np.argmax(weights))

    def _pick_mcts(
        self, board: Board, komi: float, rules: str, sample: bool
    ) -> tuple[int, float, _Ranking]:
        from lucidtree.mcts.search import MCTS

        mcts = MCTS(model=self.model, device=self.device)
        cache_kwargs: dict[str, Any] = {}
        if self.nn_cache_size > 0:
            cache_kwargs["nn_cache"] = self.nn_cache
        root = mcts.run(
            board=board.copy(),
            to_play=board.get_current_player(),
            num_simulations=self.num_simulations,
            c_puct=self.c_puct,
            komi=komi,
            rules=rules,
            **cache_kwargs,
            **self.search_kwargs,
        )
        self.last_root = root
        self.last_cache_stats = dict(mcts.cache_stats)
        trim_cache(self.nn_cache, self.nn_cache_size)
        visits = np.where(root.legal_mask, root.N, 0).astype(np.float64)
        if visits.sum() == 0:
            # Too few simulations to visit anything: fall back to the prior.
            visits = np.where(root.legal_mask, root.P, 0).astype(np.float64)
        index = self._choose(visits, sample)
        # root.W is from the root player's point of view (see MCTS._backup).
        q = root.Q(index) if root.N[index] > 0 else 0.0
        return index, (q + 1.0) / 2.0, _Ranking(visits, root.P, root.legal_mask)

    def _pick_nn(self, board: Board, sample: bool) -> tuple[int, float, _Ranking]:
        import torch

        from lucidtree.nn.agent import get_policy_value

        with torch.no_grad():
            probs_t, value = get_policy_value(self.model, board, device=self.device)
        probs = probs_t.detach().cpu().numpy().astype(np.float64)
        legal = np.zeros(probs.size, dtype=np.bool_)
        color = board.get_current_player().get_color()
        for move in board.get_legal_moves(color):
            legal[row_col_to_index(*move.get_position(), board.size)] = True
        probs = np.where(legal, probs, 0.0)
        if probs.sum() == 0:
            probs = legal.astype(np.float64)
        index = self._choose(probs, sample)
        return index, (value + 1.0) / 2.0, _Ranking(probs, probs, legal)


class GtpEngine:
    """
    The GTP command loop. It keeps the game record as a :class:`Board` and asks
    its :class:`MovePicker` for a move on ``genmove``.

    `boardsize` accepts 9 and 19, unless the picker says its network cannot play
    that size (v1 networks are 19x19 only). Time-control commands are accepted and ignored: strength is set by the simulation count.
    """

    def __init__(
        self,
        picker: MovePicker,
        *,
        komi: float = KOMI,
        rules: str = "chinese",
    ) -> None:
        if rules not in GTP_RULES:
            raise ValueError(f"rules must be one of {GTP_RULES}, got {rules!r}")
        self.picker = picker
        self.komi = komi
        self.rules = rules
        self.board = new_board()
        self.last_winrate: float | None = None
        self._commands: dict[str, Callable[[list[str]], str]] = {
            "protocol_version": lambda args: "2",
            "name": lambda args: ENGINE_NAME,
            "version": lambda args: ENGINE_VERSION,
            "known_command": self._known_command,
            "list_commands": lambda args: "\n".join(sorted(self._commands)),
            "quit": lambda args: "",
            "boardsize": self._boardsize,
            "clear_board": self._clear_board,
            "komi": self._komi,
            "play": self._play,
            "genmove": self._genmove,
            "undo": self._undo,
            "showboard": self._showboard,
            "final_score": self._final_score,
            "time_settings": lambda args: "",
            "time_left": lambda args: "",
            "lucidtree-winrate": self._winrate,
        }

    # -- protocol loop -------------------------------------------------------

    def handle(self, line: str) -> tuple[str, bool]:
        """
        Handle one line of input.

        Returns:
            tuple[str, bool]: the full response text (including the trailing
                blank line; empty for blank/comment lines) and whether the
                engine should exit
        """
        line = line.split("#", 1)[0].replace("\t", " ").strip()
        if not line:
            return "", False
        tokens = line.split()
        command_id = ""
        if tokens[0].isdigit():
            command_id = tokens.pop(0)
            if not tokens:
                return f"?{command_id} missing command\n\n", False
        name, args = tokens[0].lower(), tokens[1:]

        handler = self._commands.get(name)
        if handler is None:
            return f"?{command_id} unknown command\n\n", False
        try:
            result = handler(args)
        except GtpError as exc:
            return f"?{command_id} {exc}\n\n", False
        text = f"={command_id} {result}" if result else f"={command_id}"
        return text + "\n\n", name == "quit"

    def run(self, stdin: TextIO = sys.stdin, stdout: TextIO = sys.stdout) -> None:
        """Read commands until ``quit`` or end of input."""
        for line in stdin:
            response, done = self.handle(line)
            if response:
                stdout.write(response)
                stdout.flush()
            if done:
                break

    # -- commands ------------------------------------------------------------

    def _known_command(self, args: list[str]) -> str:
        return "true" if args and args[0].lower() in self._commands else "false"

    def _boardsize(self, args: list[str]) -> str:
        if len(args) != 1 or not args[0].isdigit():
            raise GtpError("syntax error")
        size = int(args[0])
        supports = getattr(self.picker, "supports_board_size", None)
        if size not in SUPPORTED_BOARD_SIZES or (
            callable(supports) and not supports(size)
        ):
            raise GtpError("unacceptable size")
        self.board = new_board(size)
        self._clear_board([])
        return ""

    def _clear_board(self, args: list[str]) -> str:
        self.board = new_board(self.board.size)
        self.last_winrate = None
        reset = getattr(self.picker, "reset", None)
        if callable(reset):
            reset()
        return ""

    def _komi(self, args: list[str]) -> str:
        try:
            self.komi = float(args[0])
        except IndexError, ValueError:
            raise GtpError("syntax error") from None
        return ""

    def _play(self, args: list[str]) -> str:
        if len(args) != 2:
            raise GtpError("syntax error")
        color = parse_color(args[0])
        position = parse_vertex(args[1], self.board.size)
        try:
            self.board.place_move(position, color)
        except IllegalMoveError, GameOverError:
            raise GtpError("illegal move") from None
        return ""

    def _genmove(self, args: list[str]) -> str:
        if len(args) != 1:
            raise GtpError("syntax error")
        color = parse_color(args[0])
        if self.board.is_terminate():
            # Both sides have passed; keep passing rather than error out.
            return "pass"
        self.board.set_current_player(color)
        choice = self.picker.pick(self.board, self.komi, self.rules)
        self.last_winrate = choice.winrate
        if choice.position is None:
            return "resign"
        try:
            self.board.place_move(choice.position, color)
        except (IllegalMoveError, GameOverError) as exc:
            raise GtpError(f"engine chose an illegal move: {exc}") from None
        return format_vertex(choice.position)

    def _undo(self, args: list[str]) -> str:
        if not self.board.get_all_moves():
            raise GtpError("cannot undo")
        self.board.undo()
        return ""

    def _showboard(self, args: list[str]) -> str:
        symbols = {BLACK_COLOR: "X", WHITE_COLOR: "O", EMPTY_COLOR: "."}
        size = self.board.size
        letters = "ABCDEFGHJKLMNOPQRST"[:size]
        lines = ["   " + " ".join(letters)]
        for row in range(size - 1, -1, -1):
            cells = " ".join(
                symbols[self.board.state[row][col].color] for col in range(size)
            )
            lines.append(f"{row + 1:2d} {cells}")
        return "\n" + "\n".join(lines)

    def _final_score(self, args: list[str]) -> str:
        """
        Score with the board's naive count (every stone alive). Use a stronger
        referee such as GnuGo when the game did not end with dead stones
        captured.
        """
        black, white = self.board.calculate_score(komi=self.komi, rules=self.rules)
        if black == white:
            return "0"
        winner = "B" if black > white else "W"
        return f"{winner}+{abs(black - white):g}"

    def _winrate(self, args: list[str]) -> str:
        """The last genmove's winrate for the side that moved, or "unknown"."""
        return "unknown" if self.last_winrate is None else f"{self.last_winrate:.4f}"


def trim_cache(cache: EvalCache, max_entries: int) -> None:
    """Drop the oldest entries (dicts keep insertion order) beyond `max_entries`."""
    excess = len(cache) - max_entries
    if excess <= 0:
        return
    for key in list(itertools.islice(cache, excess)):
        del cache[key]


def build_picker(
    *,
    algo: str,
    model: str | None,
    device: str,
    num_simulations: int,
    c_puct: float,
    randomize_moves: int,
    resign_threshold: float,
    resign_consecutive: int,
    seed: int | None,
    pass_when_settled: bool = False,
    avoid_repetition: bool = False,
    max_ko_captures: int = 0,
    nn_cache_size: int = 0,
) -> MovePicker:
    """
    Build the picker for the command-line options. `model` is a path to a
    checkpoint file, a name under models/ (e.g. "v1"), or None for v1.pt.
    """
    if algo == "random":
        return RandomPicker(seed)

    import torch

    from lucidtree.nn.agent import load_model

    if seed is not None:
        torch.manual_seed(seed)
    torch_device = torch.device(device)
    model_arg: Path | str | None = None
    if model is not None:
        model_arg = Path(model) if Path(model).suffix == ".pt" else model
    network = load_model(model=model_arg, device=torch_device)
    return NetworkPicker(
        network,
        torch_device,
        algo=algo,
        num_simulations=num_simulations,
        c_puct=c_puct,
        randomize_moves=randomize_moves,
        resign_threshold=resign_threshold,
        resign_consecutive=resign_consecutive,
        pass_when_settled=pass_when_settled,
        avoid_repetition=avoid_repetition,
        max_ko_captures=max_ko_captures,
        seed=seed,
        nn_cache_size=nn_cache_size,
    )
