"""
Build the v2 training shards from raw SGF games.

    uv run python -m lucidtree.nn.datasets.build_v2 \\
        --input data/raw/sgf/19x19 --output data/processed_v2 --workers 12

What it does differently from the v1 pipeline (`sgf_dataset.py`):

- **Filters games** that would teach the wrong thing: not ``--board-size`` (19), handicap or
  other setup stones (kata1: real handicap only), komi missing or outside ``--min-komi``..``--max-komi`` after
  :func:`normalize_komi` (Chinese stone komi, scaled values)
  (old no-komi games bias the value head), no recorded winner, shorter than
  ``--min-moves``, or unparseable/illegal records. Counts per reason are logged.
- **Encodes v2 planes** (:mod:`lucidtree.nn.features_v2`) and stores them
  bit-packed, one orientation per position: about 0.8 KB per position before
  compression versus about 4.3 KB per position per orientation for v1.
  The training dataset (``PackedPolicyValueDataset(augment=True)``) applies a
  random one of the 8 symmetries on every read instead.
- **Splits by game** (train/val/test = 80/10/10 by default) so no game leaks
  across splits, and shuffles positions within each shard.
- Runs on ``--workers`` processes.

Output: ``<output>/{train,val,test}/NNNN.npz`` with arrays ``X`` (uint8,
packed), ``y_policy`` (int16), ``y_value`` (int8: +1 if the side to move won,
-1 if it lost, 0 for a draw), the per-position float16 arrays below, and scalars
``planes``, ``board_size``:

- ``y_search_value``: KataGo's search ``win - loss`` for the side to move, in
  [-1, 1] (pro games: the outcome, i.e. ``y_value``)
- ``y_score``: the search's expected final score for the side to move (pro: NaN)
- ``weight``: KataGo's training weight for that turn (pro: 1)
- ``komi``: the game's komi in points (pro: after :func:`normalize_komi`)
- ``selfplay`` (uint8): 1 for a KataGo self-play game, 0 for a pro record

``--input`` takes several directories, so pro records and kata1 games can go
into one shard set; each game's source is detected from its root comment
(``--source auto``; force one with ``--source pro|kata1``).

**KataGo self-play games** (the daily archives at
katagoarchive.org/kata1/traininggames, one game per ``.sgf`` file; ``.sgfs``
files with one game per line are read too): every move after the root carries a
comment written by KataGo's ``WriteSgf::writeSgf``::

    <white win> <white loss> <no result> <white score> v=<visits> [rv=<visits>] weight=<w>

i.e. the search's evaluation of the position *before* that move, from White's
point of view. For these games:

- only positions KataGo itself trains on are kept: those with an evaluation and
  a weight > 0 (fast, low-visit moves under playout-cap randomization have weight
  0, and moves replayed from a start position before ``startTurnIdx`` have none);
- komi is taken as written (KataGo writes points; :func:`normalize_komi` would
  misread komi 3-4 as Chinese stones) and must be within ``--kata1-min-komi`` ..
  ``--kata1-max-komi`` (5.5-8.5). The trainer's ``--value-komi-range`` decides
  which of these positions train the value head (pro positions always do);
- AB/AW start positions (gtype=sgfpos/fork) are kept when there is no real
  handicap (``HA`` <= 1): the board starts from those stones. ``HA`` >= 2 is
  still skipped;
- on 9x9 (``--board-size 9``) the stored ``komi`` is :func:`equivalent_komi`, so
  games under area, button and territory scoring share one scale;
- draws (integer komi) are kept with ``y_value`` 0;
- games that began in the encore (``gtype=cleanuptraining``) are dropped, and a
  game is cut at its first two consecutive passes (later moves are
  Japanese-rules encore play).
"""

from __future__ import annotations

import argparse
import logging
import math
import multiprocessing as mp
import random
import re
import time
from collections import Counter
from collections.abc import Iterable
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from sgfmill import sgf

from lucidtree.constants import (
    BLACK_COLOR,
    BOARD_SIZE,
    PASS_MOVE_POSITION,
    SHARD_SIZE,
    SUPPORTED_BOARD_SIZES,
    WHITE_COLOR,
)
from lucidtree.go.board import Board
from lucidtree.go.coordinates import row_col_to_index
from lucidtree.go.player import Player
from lucidtree.nn.features_v2 import V2_PLANES, encode_board_v2

logger = logging.getLogger("dataset")

SPLITS = ("train", "val", "test")
SOURCES = ("auto", "pro", "kata1")
# Per-position arrays written next to X / y_policy / y_value: float16 except
# selfplay (uint8, 1 for a KataGo self-play game). For pro games
# y_search_value is the outcome, y_score is NaN and weight is 1.
EXTRA_TARGETS = ("y_search_value", "y_score", "weight", "komi", "selfplay")

# The numbers KataGo writes on each move: see the module docstring.
_KATA1_STATS = re.compile(
    r"(?:^|\s)(-?\d+(?:\.\d+)?) (-?\d+(?:\.\d+)?) (-?\d+(?:\.\d+)?) "
    r"(-?\d+(?:\.\d+)?) v=(\d+)(?: rv=(\d+))?(?: weight=(\d+(?:\.\d+)?))?"
)


# The board size, when it is one plain number (KataGo writes 19x13 as "19:13").
_SIZE = re.compile(rb"SZ\[(\d+)\]")


@dataclass(frozen=True)
class Kata1Stats:
    """One move's annotation in a KataGo self-play SGF (White's point of view)."""

    white_win: float
    white_loss: float
    no_result: float
    white_score: float
    visits: int
    weight: float


def parse_kata1_comment(comment: str) -> Kata1Stats | None:
    """
    Parse the evaluation KataGo writes on a self-play move.

    Args:
        comment (str): the node's ``C`` text, e.g. ``"0.43 0.57 0.00 -1.2 v=600
            weight=1.00"`` (possibly after ``"Pass for ko"``, possibly followed
            by ``"result=..."``)

    Returns:
        Kata1Stats | None: the numbers, or None if the comment has none. A
            missing ``weight=`` counts as 1; with ``rv=`` (a reanalyzed move)
            the reanalysis visits are reported.
    """
    match = _KATA1_STATS.search(comment)
    if match is None:
        return None
    win, loss, no_result, score, visits, rvisits, weight = match.groups()
    return Kata1Stats(
        white_win=float(win),
        white_loss=float(loss),
        no_result=float(no_result),
        white_score=float(score),
        visits=int(rvisits if rvisits is not None else visits),
        weight=1.0 if weight is None else float(weight),
    )


def _root_info(comment: str) -> dict[str, str]:
    """Parse KataGo's root comment ``startTurnIdx=0,initTurnNum=0,gtype=normal,...``."""
    info = {}
    for part in comment.split(" ")[0].split(","):
        key, sep, value = part.partition("=")
        if sep:
            info[key.strip()] = value.strip()
    return info


def split_games(data: bytes, suffix: str) -> list[bytes]:
    """Split a file into games: one per line for ``.sgfs``, else the whole file."""
    if suffix.lower() != ".sgfs":
        return [data]
    return [line.strip() for line in data.splitlines() if line.strip().startswith(b"(")]


def normalize_komi(komi: float) -> float:
    """
    Convert the komi notations seen in pro records to points.

    - Scaled integers: ``KM[375]`` / ``KM[650]`` mean 3.75 / 6.5.
    - Chinese stone komi (2.5-4 stones, often rounded to one decimal):
      ``KM[3.75]`` or ``KM[3.8]`` = 7.5 points, 3.25/3.3 = 6.5, 2.75/2.8 = 5.5.
      A stone is worth two points; the result is snapped to the x.5 below.
    """
    if komi >= 50:
        komi /= 100
    if 2.5 <= komi <= 4.0:
        komi = math.floor(komi * 2) + 0.5
    return komi


def equivalent_komi(komi: float, rules: str) -> float:
    """
    A 9x9 KataGo game's komi converted to its area-scoring equivalent.

    Self-play games mix scoring rules, and the fair komi depends on them: on 9x9
    it is 7 under area scoring, 6.5 with a button and 6 under territory scoring
    (the kata1 games are drawn most often at exactly those values). The
    network sees neither the rules nor the komi, so its value head needs games
    that ask the same question: "does Black win by at least 7 on the board?" is
    komi 5.5-6.5 on this scale, whichever rules the game used.

    Args:
        komi (float): the game's komi
        rules (str): the SGF's ``RU``, e.g. ``koSIMPLEscoreAREAtaxNONEsui0button1``

    Returns:
        float: the area-scoring komi, or NaN when groups are taxed (``taxALL``)
            or the rules are not in KataGo's format, which no shift accounts for
            (the trainer then leaves the position out of the value loss)
    """
    if "taxALL" in rules:
        return math.nan
    if "scoreTERRITORY" in rules:
        return komi + 1.0
    if "scoreAREA" in rules:
        return komi + (0.5 if "button1" in rules else 0.0)
    return math.nan


@dataclass
class GameFilter:
    min_komi: float = 5.5  # pro games (after normalize_komi)
    max_komi: float = 7.5
    min_moves: int = 30
    max_moves: int = 400
    # "auto" (detect KataGo self-play per game), "pro" or "kata1"
    source: str = "auto"
    kata1_min_komi: float = 5.5
    kata1_max_komi: float = 8.5
    board_size: int = BOARD_SIZE


def is_kata1_game(root: sgf.Tree_node) -> bool:
    """Whether a game is KataGo self-play: its root comment has ``startTurnIdx=``."""
    return "startTurnIdx=" in _comment(root)


@dataclass
class EncodedGame:
    """A game's positions, or the reason it was skipped."""

    split: str
    x: np.ndarray | None = None  # (n, packed bytes) uint8
    y_policy: np.ndarray | None = None  # (n,) int16
    y_value: np.ndarray | None = None  # (n,) int8
    # EXTRA_TARGETS, each (n,) float16
    extras: dict[str, np.ndarray] = field(default_factory=dict)
    skipped: str | None = None


def encode_game(
    data: bytes, split: str, game_filter: GameFilter | None = None
) -> EncodedGame:
    """
    Filter and encode one SGF game.

    Args:
        data (bytes): the SGF file contents
        split (str): which split the game belongs to (passed through)
        game_filter (GameFilter | None): the filter settings

    Returns:
        EncodedGame: the positions, or `skipped` set to the reason
    """
    f = game_filter or GameFilter()
    result = EncodedGame(split)
    size = f.board_size
    # Most games in the kata1 archives are another size; skip those before the
    # (much slower) full parse. sgfmill checks the size again below.
    declared = _SIZE.search(data)
    if declared is not None and int(declared[1]) != size:
        result.skipped = f"not {size}x{size}"
        return result
    try:
        game = sgf.Sgf_game.from_bytes(data)
    except ValueError:
        result.skipped = "unparseable"
        return result
    root = game.get_root()
    kata1 = f.source == "kata1" or (f.source == "auto" and is_kata1_game(root))
    if game.get_size() != size:
        result.skipped = f"not {size}x{size}"
        return result
    if root.has_property("HA") and _int_or_zero(root, "HA") > 1:
        result.skipped = "handicap/setup stones"
        return result
    has_setup = any(root.has_property(p) for p in ("AB", "AW"))
    if root.has_property("AE") or (has_setup and not kata1):
        result.skipped = "handicap/setup stones"
        return result
    if not root.has_property("KM"):
        result.skipped = "komi missing"
        return result
    try:
        komi = float(game.get_komi())
    except ValueError:
        result.skipped = "komi missing"
        return result
    if not kata1:
        komi = normalize_komi(komi)
    low, high = (
        (f.kata1_min_komi, f.kata1_max_komi) if kata1 else (f.min_komi, f.max_komi)
    )
    if not low <= komi <= high:
        result.skipped = "komi out of range"
        return result
    if kata1:
        info = _root_info(_comment(root))
        if info.get("gtype") == "cleanuptraining" or "beganInEncorePhase" in info:
            result.skipped = "began in encore"
            return result
    winner = game.get_winner()
    winner_color: int | None
    if winner is not None:
        winner_color = BLACK_COLOR if winner == "b" else WHITE_COLOR
    elif kata1 and _is_draw(root):
        winner_color = None
    else:
        result.skipped = "no winner"
        return result

    moves: list[tuple[int, tuple[int, int] | None]] = []
    stats: list[Kata1Stats | None] = []
    try:
        for node in game.get_main_sequence():
            if node is not root and node.has_setup_stones():
                result.skipped = "handicap/setup stones"
                return result
            color, point = node.get_move()
            if color is None:
                continue
            if kata1 and point is None and moves and moves[-1][1] is None:
                break  # two passes: the game is over (anything after is encore)
            moves.append((BLACK_COLOR if color == "b" else WHITE_COLOR, point))
            stats.append(parse_kata1_comment(_comment(node)) if kata1 else None)
    except ValueError:
        result.skipped = "unparseable"
        return result
    if len(moves) < f.min_moves:
        result.skipped = "too short"
        return result

    board = Board(size, Player("Black", BLACK_COLOR), Player("White", WHITE_COLOR))
    if has_setup:
        # Self-play from a given start position (gtype=sgfpos/fork, HA <= 1). The
        # side to move is set from each move below, so PL needs no handling.
        try:
            black, white, _ = root.get_setup_stones()
            for stones, color in ((black, BLACK_COLOR), (white, WHITE_COLOR)):
                for point in sorted(stones):
                    board.place_setup_stone(point, color)
        except Exception:  # noqa: BLE001 - overlapping or invalid setup stones
            result.skipped = "illegal move"
            return result
    xs: list[np.ndarray] = []
    policies: list[int] = []
    values: list[int] = []
    search_values: list[float] = []
    scores: list[float] = []
    weights: list[float] = []
    try:
        for (color, point), stat in zip(moves[: f.max_moves], stats, strict=False):
            position = PASS_MOVE_POSITION if point is None else point
            keep = not kata1 or (stat is not None and stat.weight > 0)
            if keep:
                board.set_current_player(color)
                planes = encode_board_v2(board).numpy().astype(np.uint8)
                xs.append(np.packbits(planes.reshape(-1)))
                policies.append(row_col_to_index(*position, size))
                values.append(
                    0 if winner_color is None else 1 if color == winner_color else -1
                )
                if stat is not None:
                    sign = 1.0 if color == WHITE_COLOR else -1.0
                    search_values.append(sign * (stat.white_win - stat.white_loss))
                    scores.append(sign * stat.white_score)
                    weights.append(stat.weight)
                else:
                    search_values.append(float(values[-1]))
                    scores.append(math.nan)
                    weights.append(1.0)
            board.place_move(position, color)
    except Exception:  # noqa: BLE001 - any illegal or corrupt record is skipped
        result.skipped = "illegal move"
        return result
    if not xs:
        result.skipped = "no annotated positions"
        return result

    if kata1 and size == 9:
        komi = equivalent_komi(komi, _text(root, "RU"))

    result.x = np.stack(xs)
    result.y_policy = np.asarray(policies, dtype=np.int16)
    result.y_value = np.asarray(values, dtype=np.int8)
    result.extras = {
        "y_search_value": np.asarray(search_values, dtype=np.float16),
        "y_score": np.asarray(scores, dtype=np.float16),
        "weight": np.asarray(weights, dtype=np.float16),
        "komi": np.full(len(xs), komi, dtype=np.float16),
        "selfplay": np.full(len(xs), int(kata1), dtype=np.uint8),
    }
    return result


def _comment(node: sgf.Tree_node) -> str:
    return _text(node, "C")


def _text(node: sgf.Tree_node, prop: str) -> str:
    try:
        return node.get(prop) if node.has_property(prop) else ""
    except ValueError:
        return ""


def _is_draw(root: sgf.Tree_node) -> bool:
    try:
        result = root.get("RE").strip().lower()
    except (KeyError, ValueError):
        return False
    return result in ("0", "draw", "jigo") or result.startswith("draw")


def _int_or_zero(node: sgf.Tree_node, prop: str) -> int:
    try:
        return int(node.get(prop))
    except (ValueError, TypeError):
        return 0


def _encode_file(task: tuple[str, str, GameFilter]) -> list[EncodedGame]:
    """Encode every game in one file (all of a file's games share its split)."""
    path, split, game_filter = task
    try:
        data = Path(path).read_bytes()
    except OSError:
        return [EncodedGame(split, skipped="unreadable")]
    return [
        encode_game(game, split, game_filter)
        for game in split_games(data, Path(path).suffix)
    ]


def assign_splits(
    files: list[Path], fractions: tuple[float, float, float], seed: int
) -> list[tuple[Path, str]]:
    """Shuffle `files` with `seed` and split them train/val/test by `fractions`."""
    if abs(sum(fractions) - 1.0) > 1e-6:
        raise ValueError(f"split fractions must sum to 1, got {fractions}")
    shuffled = sorted(files)
    random.Random(seed).shuffle(shuffled)
    n = len(shuffled)
    n_train = int(n * fractions[0])
    n_val = int(n * fractions[1])
    return [
        (path, "train" if i < n_train else "val" if i < n_train + n_val else "test")
        for i, path in enumerate(shuffled)
    ]


@dataclass
class ShardWriter:
    """Buffers one split's positions and writes shuffled shards."""

    directory: Path
    shard_size: int = SHARD_SIZE
    seed: int = 0
    board_size: int = BOARD_SIZE
    xs: list[np.ndarray] = field(default_factory=list)
    policies: list[np.ndarray] = field(default_factory=list)
    values: list[np.ndarray] = field(default_factory=list)
    extras: dict[str, list[np.ndarray]] = field(default_factory=dict)
    buffered: int = 0
    written_shards: int = 0
    written_positions: int = 0

    def add(self, game: EncodedGame) -> None:
        assert game.x is not None and game.y_policy is not None  # noqa: S101
        assert game.y_value is not None  # noqa: S101
        self.xs.append(game.x)
        self.policies.append(game.y_policy)
        self.values.append(game.y_value)
        if self.buffered == 0 and not self.extras:
            self.extras = {key: [] for key in game.extras}
        if set(game.extras) != set(self.extras):
            raise ValueError("games with different target arrays in one split")
        for key, array in game.extras.items():
            self.extras[key].append(array)
        self.buffered += len(game.x)
        while self.buffered >= self.shard_size:
            self._flush(self.shard_size)

    def close(self) -> None:
        if self.buffered:
            self._flush(self.buffered)

    def _flush(self, count: int) -> None:
        x = np.concatenate(self.xs)
        y_policy = np.concatenate(self.policies)
        y_value = np.concatenate(self.values)
        extras = {key: np.concatenate(arrays) for key, arrays in self.extras.items()}
        rng = np.random.default_rng((self.seed, self.written_shards))
        order = rng.permutation(count)
        self.directory.mkdir(parents=True, exist_ok=True)
        arrays: dict[str, np.ndarray] = {
            "X": x[:count][order],
            "y_policy": y_policy[:count][order],
            "y_value": y_value[:count][order],
            **{key: array[:count][order] for key, array in extras.items()},
            "planes": np.asarray(V2_PLANES, dtype=np.int32),
            "board_size": np.asarray(self.board_size, dtype=np.int32),
        }
        np.savez_compressed(
            self.directory / f"{self.written_shards:04d}.npz",
            allow_pickle=False,
            **arrays,
        )
        self.written_shards += 1
        self.written_positions += count
        self.xs = [x[count:]]
        self.policies = [y_policy[count:]]
        self.values = [y_value[count:]]
        self.extras = {key: [array[count:]] for key, array in extras.items()}
        self.buffered -= count


def build(
    input_dir: Path | list[Path],
    output_dir: Path,
    *,
    workers: int = 1,
    game_filter: GameFilter | None = None,
    fractions: tuple[float, float, float] = (0.8, 0.1, 0.1),
    shard_size: int = SHARD_SIZE,
    max_games: int | None = None,
    seed: int = 0,
) -> dict[str, int]:
    """
    Encode every SGF under `input_dir` into shards under `output_dir`.

    Returns:
        dict[str, int]: counts: games used, positions per split, and one
            entry per skip reason ("skipped: <reason>")
    """
    input_dirs = [input_dir] if isinstance(input_dir, Path) else list(input_dir)
    files = sorted(
        {
            path
            for directory in input_dirs
            for pattern in ("*.sgf", "*.sgfs")
            for path in directory.rglob(pattern)
        }
    )
    if not files:
        raise FileNotFoundError(f"No .sgf/.sgfs files under {input_dirs}")
    for split in SPLITS:
        existing = output_dir / split
        if existing.exists() and any(existing.glob("*.npz")):
            raise FileExistsError(f"{existing} already has shards; use a new --output")
    assignments = assign_splits(files, fractions, seed)
    if max_games is not None:
        assignments = assignments[:max_games]
    game_filter = game_filter or GameFilter()
    writers = {
        split: ShardWriter(
            output_dir / split,
            shard_size,
            seed=seed,
            board_size=game_filter.board_size,
        )
        for split in SPLITS
    }
    stats: Counter[str] = Counter()
    tasks = [(str(path), split, game_filter) for path, split in assignments]

    def consume(results: Iterable[list[EncodedGame]]) -> None:
        for done, games in enumerate(results, start=1):
            for game in games:
                if game.skipped:
                    stats[f"skipped: {game.skipped}"] += 1
                else:
                    stats["games"] += 1
                    writers[game.split].add(game)
            if done % 1000 == 0:
                logger.info("%d/%d files processed", done, len(tasks))

    if workers > 1:
        with mp.get_context("spawn").Pool(workers) as pool:
            consume(pool.imap(_encode_file, tasks, chunksize=16))
    else:
        consume(map(_encode_file, tasks))

    for split, writer in writers.items():
        writer.close()
        stats[f"{split} positions"] = writer.written_positions
        stats[f"{split} shards"] = writer.written_shards
    return dict(stats)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        prog="python -m lucidtree.nn.datasets.build_v2",
        description="Build v2 training shards from SGF games.",
    )
    parser.add_argument(
        "--input",
        type=Path,
        nargs="+",
        default=[Path("data/raw/sgf/19x19")],
        help="one or more directories searched for .sgf/.sgfs files",
    )
    parser.add_argument("--output", type=Path, default=Path("data/processed_v2"))
    parser.add_argument(
        "--workers", type=int, default=max(1, (mp.cpu_count() or 2) - 2)
    )
    parser.add_argument(
        "--source",
        choices=SOURCES,
        default="auto",
        help="auto: detect KataGo self-play per game (root comment has "
        "startTurnIdx=); pro / kata1: treat every game as that",
    )
    parser.add_argument(
        "--board-size",
        type=int,
        choices=SUPPORTED_BOARD_SIZES,
        default=BOARD_SIZE,
        help="keep only games of this size (default: 19)",
    )
    parser.add_argument("--min-komi", type=float, default=5.5, help="pro games")
    parser.add_argument("--max-komi", type=float, default=7.5, help="pro games")
    parser.add_argument("--kata1-min-komi", type=float, default=5.5)
    parser.add_argument("--kata1-max-komi", type=float, default=8.5)
    parser.add_argument("--min-moves", type=int, default=30)
    parser.add_argument("--max-moves", type=int, default=400)
    parser.add_argument("--shard-size", type=int, default=SHARD_SIZE)
    parser.add_argument("--max-games", type=int, default=None)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args(argv)

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    start = time.perf_counter()
    stats = build(
        args.input,
        args.output,
        workers=args.workers,
        game_filter=GameFilter(
            min_komi=args.min_komi,
            max_komi=args.max_komi,
            min_moves=args.min_moves,
            max_moves=args.max_moves,
            source=args.source,
            kata1_min_komi=args.kata1_min_komi,
            kata1_max_komi=args.kata1_max_komi,
            board_size=args.board_size,
        ),
        shard_size=args.shard_size,
        max_games=args.max_games,
        seed=args.seed,
    )
    for key in sorted(stats):
        logger.info("%s: %d", key, stats[key])
    logger.info("Done in %.0f s", time.perf_counter() - start)


if __name__ == "__main__":
    main()
