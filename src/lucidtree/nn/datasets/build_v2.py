"""
Build the v2 training shards from raw SGF games.

    uv run python -m lucidtree.nn.datasets.build_v2 \\
        --input data/raw/sgf/19x19 --output data/processed_v2 --workers 12

What it does differently from the v1 pipeline (`sgf_dataset.py`):

- **Filters games** that would teach the wrong thing: not 19x19, handicap or
  other setup stones, komi missing or outside ``--min-komi``..``--max-komi`` after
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
packed), ``y_policy`` (int16), ``y_value`` (int8, +1 if the side to move won)
and scalars ``planes``, ``board_size``.
"""

from __future__ import annotations

import argparse
import logging
import math
import multiprocessing as mp
import random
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
    WHITE_COLOR,
)
from lucidtree.go.board import Board
from lucidtree.go.coordinates import row_col_to_index
from lucidtree.go.player import Player
from lucidtree.nn.features_v2 import V2_PLANES, encode_board_v2

logger = logging.getLogger("dataset")

SPLITS = ("train", "val", "test")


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


@dataclass
class GameFilter:
    min_komi: float = 5.5
    max_komi: float = 7.5
    min_moves: int = 30
    max_moves: int = 400


@dataclass
class EncodedGame:
    """A game's positions, or the reason it was skipped."""

    split: str
    x: np.ndarray | None = None  # (n, packed bytes) uint8
    y_policy: np.ndarray | None = None  # (n,) int16
    y_value: np.ndarray | None = None  # (n,) int8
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
    try:
        game = sgf.Sgf_game.from_bytes(data)
    except ValueError:
        result.skipped = "unparseable"
        return result
    root = game.get_root()
    if game.get_size() != BOARD_SIZE:
        result.skipped = "not 19x19"
        return result
    if any(root.has_property(p) for p in ("AB", "AW", "AE")) or (
        root.has_property("HA") and _int_or_zero(root, "HA") > 1
    ):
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
    komi = normalize_komi(komi)
    if not f.min_komi <= komi <= f.max_komi:
        result.skipped = "komi out of range"
        return result
    winner = game.get_winner()
    if winner is None:
        result.skipped = "no winner"
        return result
    winner_color = BLACK_COLOR if winner == "b" else WHITE_COLOR

    moves: list[tuple[int, tuple[int, int] | None]] = []
    try:
        for node in game.get_main_sequence():
            if node is not root and node.has_setup_stones():
                result.skipped = "handicap/setup stones"
                return result
            color, point = node.get_move()
            if color is not None:
                moves.append((BLACK_COLOR if color == "b" else WHITE_COLOR, point))
    except ValueError:
        result.skipped = "unparseable"
        return result
    if len(moves) < f.min_moves:
        result.skipped = "too short"
        return result

    board = Board(
        BOARD_SIZE, Player("Black", BLACK_COLOR), Player("White", WHITE_COLOR)
    )
    xs: list[np.ndarray] = []
    policies: list[int] = []
    values: list[int] = []
    try:
        for color, point in moves[: f.max_moves]:
            board.set_current_player(color)
            planes = encode_board_v2(board).numpy().astype(np.uint8)
            xs.append(np.packbits(planes.reshape(-1)))
            position = PASS_MOVE_POSITION if point is None else point
            policies.append(row_col_to_index(*position))
            values.append(1 if color == winner_color else -1)
            board.place_move(position, color)
    except Exception:  # noqa: BLE001 - any illegal or corrupt record is skipped
        result.skipped = "illegal move"
        return result

    result.x = np.stack(xs)
    result.y_policy = np.asarray(policies, dtype=np.int16)
    result.y_value = np.asarray(values, dtype=np.int8)
    return result


def _int_or_zero(node: sgf.Tree_node, prop: str) -> int:
    try:
        return int(node.get(prop))
    except (ValueError, TypeError):
        return 0


def _encode_file(task: tuple[str, str, GameFilter]) -> EncodedGame:
    path, split, game_filter = task
    try:
        data = Path(path).read_bytes()
    except OSError:
        return EncodedGame(split, skipped="unreadable")
    return encode_game(data, split, game_filter)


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
    xs: list[np.ndarray] = field(default_factory=list)
    policies: list[np.ndarray] = field(default_factory=list)
    values: list[np.ndarray] = field(default_factory=list)
    buffered: int = 0
    written_shards: int = 0
    written_positions: int = 0

    def add(self, game: EncodedGame) -> None:
        assert game.x is not None and game.y_policy is not None  # noqa: S101
        assert game.y_value is not None  # noqa: S101
        self.xs.append(game.x)
        self.policies.append(game.y_policy)
        self.values.append(game.y_value)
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
        rng = np.random.default_rng((self.seed, self.written_shards))
        order = rng.permutation(count)
        self.directory.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            self.directory / f"{self.written_shards:04d}.npz",
            X=x[:count][order],
            y_policy=y_policy[:count][order],
            y_value=y_value[:count][order],
            planes=np.int32(V2_PLANES),
            board_size=np.int32(BOARD_SIZE),
        )
        self.written_shards += 1
        self.written_positions += count
        self.xs = [x[count:]]
        self.policies = [y_policy[count:]]
        self.values = [y_value[count:]]
        self.buffered -= count


def build(
    input_dir: Path,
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
    files = sorted(input_dir.rglob("*.sgf"))
    if not files:
        raise FileNotFoundError(f"No .sgf files under {input_dir}")
    for split in SPLITS:
        existing = output_dir / split
        if existing.exists() and any(existing.glob("*.npz")):
            raise FileExistsError(f"{existing} already has shards; use a new --output")
    assignments = assign_splits(files, fractions, seed)
    if max_games is not None:
        assignments = assignments[:max_games]
    game_filter = game_filter or GameFilter()
    writers = {
        split: ShardWriter(output_dir / split, shard_size, seed=seed)
        for split in SPLITS
    }
    stats: Counter[str] = Counter()
    tasks = [(str(path), split, game_filter) for path, split in assignments]

    def consume(results: Iterable[EncodedGame]) -> None:
        for done, game in enumerate(results, start=1):
            if game.skipped:
                stats[f"skipped: {game.skipped}"] += 1
            else:
                stats["games"] += 1
                writers[game.split].add(game)
            if done % 1000 == 0:
                logger.info("%d/%d games processed", done, len(tasks))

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
    parser.add_argument("--input", type=Path, default=Path("data/raw/sgf/19x19"))
    parser.add_argument("--output", type=Path, default=Path("data/processed_v2"))
    parser.add_argument(
        "--workers", type=int, default=max(1, (mp.cpu_count() or 2) - 2)
    )
    parser.add_argument("--min-komi", type=float, default=5.5)
    parser.add_argument("--max-komi", type=float, default=7.5)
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
