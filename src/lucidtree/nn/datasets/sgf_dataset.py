import datetime
import logging
import random
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import Dataset

from lucidtree.common.logging import setup_logger
from lucidtree.common.paths import get_project_root
from lucidtree.constants import BLACK_COLOR, PASS_MOVE_POSITION, SHARD_SIZE, WHITE_COLOR
from lucidtree.go.board import Board
from lucidtree.go.coordinates import row_col_to_index
from lucidtree.go.game import Game
from lucidtree.go.move import Move
from lucidtree.go.player import Player
from lucidtree.nn.datasets.sgf_parser import parse_sgf_files
from lucidtree.nn.features import encode_board
from lucidtree.nn.split import split_game

# Handlers (console + logs/dataset.log) are attached in __main__, so merely
# importing this module doesn't create log files.
logger = logging.getLogger("dataset")
AMOUNT_TO_PARSE = None
START_GAME = 0


# The 8 symmetries of the square board, as maps (row, col, n) -> (row, col).
# Index 0 is the identity.
SYMMETRIES: list[Callable[[int, int, int], tuple[int, int]]] = [
    lambda r, c, n: (r, c),  # identity
    lambda r, c, n: (c, n - r - 1),  # rotate 90 clockwise
    lambda r, c, n: (n - c - 1, r),  # rotate 90 counterclockwise
    lambda r, c, n: (n - r - 1, n - c - 1),  # rotate 180
    lambda r, c, n: (n - r - 1, c),  # reflect across the horizontal axis
    lambda r, c, n: (r, n - c - 1),  # reflect across the vertical axis
    lambda r, c, n: (c, r),  # transpose (main diagonal)
    lambda r, c, n: (n - c - 1, n - r - 1),  # anti-transpose (anti-diagonal)
]

Setup = list[tuple[tuple[int, int], int]]


def _replay(
    size: int,
    setup: Setup,
    moves: list[Move],
    symmetry: int,
    black_name: str = "Black",
    white_name: str = "White",
) -> Board:
    """Rebuild a game on a fresh board under one of the 8 symmetries."""
    transform = SYMMETRIES[symmetry]
    board = Board(
        size, Player(black_name, BLACK_COLOR), Player(white_name, WHITE_COLOR)
    )
    for (row, col), color in setup:
        board.place_setup_stone(transform(row, col, size), color)
    for move in moves:
        if move.is_passed():
            board.place_move(PASS_MOVE_POSITION, move.get_color())
        else:
            row, col = move.get_position()
            board.place_move(transform(row, col, size), move.get_color())
    return board


def transform_board(
    board: Board,
    amount: int = 2,
    *,
    setup: Setup | None = None,
    rng: random.Random | None = None,
) -> list[Board]:
    """
    Replay the board's game under randomly chosen symmetries

    Args:
        board (Board): the board whose move history to transform
        amount (int, optional): how many of the 7 non-identity symmetries to
            return. Defaults to 2.
        setup (Setup | None, optional): setup stones the game started from.
        rng (random.Random | None, optional): source of randomness, for
            reproducible datasets. Defaults to the global `random` module.

    Returns:
        list[Board]: the transformed boards
    """
    chooser = rng if rng is not None else random
    picks = chooser.sample(range(1, len(SYMMETRIES)), min(amount, len(SYMMETRIES) - 1))
    moves = board.get_all_moves()
    return [
        _replay(
            board.get_size(),
            setup or [],
            moves,
            k,
            board.get_black_player().get_name(),
            board.get_white_player().get_name(),
        )
        for k in picks
    ]


class SgfPolicyValueDataset(Dataset[Any]):
    """
    A dataset class representing a sgf policy-value network
    """

    MAX_MOVES = 300

    def __init__(
        self, games: list[Game], /, *, augmentations: int = 2, seed: int = 0
    ) -> None:
        """
        Initialize a dataset from the given games

        Each game yields one sample per move (up to MAX_MOVES) for the
        original orientation plus `augmentations` randomly chosen symmetries.
        The side to move in each sample is the color of the move that was
        actually played, and the value label is +1 if that color won.

        Args:
            games (list[Game]): a list of games
            augmentations (int, optional): extra symmetric copies per game. Defaults to 2.
            seed (int, optional): seed for choosing the symmetries. Defaults to 0.
        """
        xs: list[torch.Tensor] = []
        ys_policy: list[int] = []
        ys_value: list[float] = []
        rng = random.Random(seed)

        logger.info("SgfPolicyValueDataset received %d games", len(games))
        for idx, game in enumerate(games):
            winner = game.winner
            size = game.board.get_size()
            moves = game.board.get_all_moves()[: self.MAX_MOVES]
            picks = rng.sample(
                range(1, len(SYMMETRIES)), min(augmentations, len(SYMMETRIES) - 1)
            )

            for symmetry in (0, *picks):
                transform = SYMMETRIES[symmetry]
                board = _replay(size, game.setup, [], symmetry)
                for move in moves:
                    color = move.get_color()
                    # Encode from the point of view of the player who moved,
                    # even if the record has two moves in a row by one color
                    # (e.g. after handicap stones White moves first).
                    board.set_current_player(color)
                    xs.append(encode_board(board))

                    if move.is_passed():
                        position = PASS_MOVE_POSITION
                    else:
                        row, col = move.get_position()
                        position = transform(row, col, size)
                    ys_policy.append(row_col_to_index(*position))

                    if winner is None:
                        ys_value.append(0.0)
                    else:
                        ys_value.append(1.0 if winner.get_color() == color else -1.0)

                    board.place_move(position, color)

            if idx % 500 == 0:
                logger.info("%d games parsed", idx)

        self.X: torch.Tensor = torch.stack(xs, dim=0)
        self.y_policy: torch.Tensor = torch.tensor(ys_policy, dtype=torch.int16)
        self.y_value: torch.Tensor = torch.tensor(ys_value, dtype=torch.int8)

    def __len__(self) -> int:
        """
        Get the length of the samples

        Returns:
            int: the length of the samples
        """
        return self.X.size(0)

    def __getitem__(
        self, index: int
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Retrieve the sample at a specific index

        Args:
            index (int): the index of the sample

        Returns:
            tuple[torch.Tensor, torch.Tensor, torch.Tensor]: the sample at that specific index
        """
        return (self.X[index], self.y_policy[index], self.y_value[index])


def _save_dataset_as_shards(
    dataset: SgfPolicyValueDataset,
    output_dir: Path,
) -> int:
    """
    Save the dataset into multiple different shards

    Args:
        dataset (SgfPolicyValueDataset): the dataset
        output_dir (Path): the directory to save the data

    Returns:
        int: the total shards saved
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    n_positions = len(dataset)
    logger.info("n_positions: %d", n_positions)

    saved_shard_count = 0
    shard_idx = 0
    for start in range(0, n_positions, SHARD_SIZE):
        end = min(start + SHARD_SIZE, n_positions)
        x_np = dataset.X[start:end].cpu().numpy()
        y_policy_np = dataset.y_policy[start:end].cpu().numpy()
        y_value_np = dataset.y_value[start:end].cpu().numpy()

        shard_path = output_dir / f"{shard_idx:03d}.npz"
        while shard_path.exists():
            shard_idx += 1
            shard_path = output_dir / f"{shard_idx:03d}.npz"

        np.savez_compressed(
            shard_path, X=x_np, y_policy=y_policy_np, y_value=y_value_np
        )
        saved_shard_count += 1
        shard_idx += 1
        logger.info("Saved shard %d successfully.", saved_shard_count)

    return saved_shard_count


if __name__ == "__main__":
    logger = setup_logger(name="dataset", log_file="dataset.log", level=logging.INFO)
    root = get_project_root()
    path = root / "data/raw/sgf/19x19"

    if AMOUNT_TO_PARSE is None:
        logger.info("Start parsing all games.")
    else:
        logger.info("Start parsing %d games.", AMOUNT_TO_PARSE)
    logger.info("Starting from game %d", START_GAME)
    start_time = time.perf_counter()

    games = parse_sgf_files(
        path,
        start=START_GAME,
        amount=AMOUNT_TO_PARSE,
        log=True,
        logger=logger,
        gap=1000,
    )
    train_games, val_games, test_games = split_game(games, seed=0)
    train_dataset = SgfPolicyValueDataset(train_games)
    val_dataset = SgfPolicyValueDataset(val_games)
    test_dataset = SgfPolicyValueDataset(test_games)

    train_saved = _save_dataset_as_shards(
        train_dataset, root / "data/processed_v1/train/19x19"
    )
    val_saved = _save_dataset_as_shards(
        val_dataset, root / "data/processed_v1/val/19x19"
    )
    test_saved = _save_dataset_as_shards(
        test_dataset, root / "data/processed_v1/test/19x19"
    )

    total_train = (len(train_dataset) + SHARD_SIZE - 1) // SHARD_SIZE
    total_val = (len(val_dataset) + SHARD_SIZE - 1) // SHARD_SIZE
    total_test = (len(test_dataset) + SHARD_SIZE - 1) // SHARD_SIZE

    logger.info(
        "Saved shards: train %d/%d, val %d/%d, test %d/%d",
        train_saved,
        total_train,
        val_saved,
        total_val,
        test_saved,
        total_test,
    )
    if train_saved < total_train or val_saved < total_val or test_saved < total_test:
        logger.warning("Some shards failed to save.")

    end_time = time.perf_counter()
    duration = end_time - start_time
    logger.info(
        "Total training time: %d seconds, or %s",
        duration,
        datetime.timedelta(seconds=duration),
    )
